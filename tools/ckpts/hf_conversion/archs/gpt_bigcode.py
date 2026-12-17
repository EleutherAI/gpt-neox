# Copyright (c) 2026, EleutherAI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GPTBigCodeForCausalLM <-> NeoX: Granite Code 20B/34B, StarCoder and the like.

Unlike the Llama-style classes:
- learned absolute position embeddings (NeoX's pos_emb "learned"), no RoPE;
- LayerNorm, always with a bias (exported as zeros when NeoX has none);
- an ungated MLP, and every linear layer has a bias (zeros when NeoX has none);
- attention is multi-query (one KV head) or multi-head; nothing in between;
- Q, K and V live in one fused c_attn tensor laid out as NeoX's own:
  [Q; K; V] with multi-query, interleaved per head without it.

HF's config fields are n_embd, n_layer, n_head, n_positions and n_inner
(hidden_size and friends are aliases).
"""

from transformers import GPTBigCodeConfig

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import (
    ArchSpec,
    Head,
    ParamMap,
    column,
    register,
    replicated,
    row,
    row_bias,
    zeros,
)
from . import _layout as layout
from ._common import (
    plain_mlp_activation_from_hf,
    plain_mlp_activation_to_hf,
    reject_decoupled_head_dim,
)

# NeoX activation -> HF activation_function, for the ungated MLP. NeoX's gelu
# is exact (Granite Code 20B's "gelu"), or with bias_gelu_fusion the tanh
# approximation (Granite Code 34B's and HF's default, "gelu_pytorch_tanh").
ACTIVATIONS = {"gelu": "gelu", "relu": "relu", "silu": "silu"}
TANH_GELU = "gelu_pytorch_tanh"


@register
class GPTBigCodeSpec(ArchSpec):
    name = "gpt_bigcode"
    hf_model_type = "gpt_bigcode"
    hf_config_class = GPTBigCodeConfig
    causal_lm_class = "GPTBigCodeForCausalLM"
    seq_cls_class = "GPTBigCodeForSequenceClassification"

    handled_args = frozenset(
        {
            "norm",
            "use_bias_in_norms",
            "pos_emb",
            # no RoPE with learned positions, so these change nothing here
            "rotary_pct",
            "rotary_emb_base",
            "rope_scaling",
            "rotary_proportional",
            "activation",
            "bias_gelu_fusion",  # picks the GELU variant
            "use_bias_in_attn_linear",
            "use_bias_in_mlp",
            "attention_softmax_scale",  # 1 / sqrt(head_dim), or 1.0 (scale_attn_weights)
        }
    )

    hf_mapped_fields = frozenset(
        {
            "vocab_size",  # checked against the embedding on import
            "n_embd",
            "n_layer",
            "n_head",
            "n_positions",
            "n_inner",
            "initializer_range",
            "activation_function",
            "layer_norm_epsilon",
            "multi_query",
            "scale_attn_weights",
            "attn_pdrop",
            "resid_pdrop",
            "embd_pdrop",
        }
    )
    hf_inert_fields = {
        "use_cache": "a generation switch",
        "attention_softmax_in_fp32": "softmax precision only",
        "scale_attention_softmax_in_fp32": "scales scores by the layer index and back; same result",
    }

    def validate(self, cfg: NeoXConfig) -> None:
        target = self.causal_lm_class
        require(cfg, "norm", ["layernorm", "te_layernorm"], target)
        require(cfg, "pos_emb", ["learned"], target)
        require(cfg, "activation", list(ACTIVATIONS), target)
        if cfg.num_kv_heads not in (1, cfg.num_heads):
            raise UnsupportedConfigError(
                f"num_kv_heads={cfg.num_kv_heads}: {target} has multi-query (1 KV head) "
                "or multi-head attention only."
            )
        scale = cfg.get("attention_softmax_scale")
        if (
            scale is not None
            and scale != 1.0
            and abs(scale - cfg.head_dim**-0.5) > 1e-12 * scale
        ):
            raise UnsupportedConfigError(
                f"attention_softmax_scale={scale}: {target} scales by 1 / sqrt(head_dim) "
                "or not at all (scale_attn_weights)."
            )
        reject_decoupled_head_dim(cfg, target)
        linear1_out, linear2_in = cfg.mlp_sizes(gated=False)
        if linear1_out != linear2_in:
            raise UnsupportedConfigError(
                f"This config builds an MLP of mismatched widths ({linear1_out} vs {linear2_in})."
            )

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        hf_config = GPTBigCodeConfig(
            vocab_size=vocab_size,
            n_embd=cfg.hidden_size,
            n_layer=cfg.num_layers,
            n_head=cfg.num_heads,
            n_positions=cfg.get("max_position_embeddings") or cfg.get("seq_length"),
            n_inner=cfg.mlp_sizes(gated=False)[0],
            initializer_range=cfg.get("init_method_std"),
            activation_function=plain_mlp_activation_to_hf(cfg, ACTIVATIONS, TANH_GELU),
            layer_norm_epsilon=cfg.get("layernorm_epsilon"),
            multi_query=cfg.num_kv_heads == 1,
            scale_attn_weights=cfg.get("attention_softmax_scale") != 1.0,
            attn_pdrop=cfg.get("attention_dropout"),
            resid_pdrop=cfg.get("hidden_dropout"),
            embd_pdrop=(
                cfg.get("embedding_dropout")
                if cfg.get("embedding_dropout") is not None
                else cfg.get("hidden_dropout")
            ),
            tie_word_embeddings=not cfg.get("no_weight_tying"),
            use_cache=True,
        )
        if head == Head.SEQ_CLS:
            hf_config.num_labels = 1
        return hf_config

    def from_hf_config(self, hf_config) -> dict:
        heads = hf_config.n_head
        args = {
            "num_layers": hf_config.n_layer,
            "hidden_size": hf_config.n_embd,
            "num_attention_heads": heads,
            "num_kv_heads": 1 if hf_config.multi_query else heads,
            "seq_length": hf_config.n_positions,
            "max_position_embeddings": hf_config.n_positions,
            "no_weight_tying": not hf_config.tie_word_embeddings,
            "init_method_std": hf_config.initializer_range,
            "intermediate_size": hf_config.n_inner or 4 * hf_config.n_embd,
            "mlp_multiple_of": 1,
            "norm": "layernorm",
            "layernorm_epsilon": hf_config.layer_norm_epsilon,
            "use_bias_in_norms": True,
            "pos_emb": "learned",
            **plain_mlp_activation_from_hf(
                hf_config.activation_function, ACTIVATIONS, "activation_function"
            ),
            "use_bias_in_attn_linear": "all",
            "use_bias_in_mlp": True,
            "attention_dropout": hf_config.attn_pdrop,
            "hidden_dropout": hf_config.resid_pdrop,
            "embedding_dropout": hf_config.embd_pdrop,
        }
        if not hf_config.scale_attn_weights:
            args["attention_softmax_scale"] = 1.0  # EleutherAI/gpt-neox#1535
        return args

    def param_map(self, cfg: NeoXConfig, head: Head) -> ParamMap:
        hidden = cfg.hidden_size
        ffn = cfg.mlp_sizes(gated=False)[0]
        kv = cfg.num_kv_heads * cfg.head_dim
        # c_attn is NeoX's fused QKV as is: with multi-query each rank holds
        # [Q_r; K; V] (one KV head can't split, so TP is 1); otherwise per-head
        # interleaving, which splits by rows like any column-parallel weight.
        parts = (cfg.query_size, kv, kv) if cfg.uses_gqa else None

        def layernorm(neox, hf):
            params = [replicated(f"{neox}.weight", f"{hf}.weight")]
            if cfg.get("use_bias_in_norms"):
                params.append(replicated(f"{neox}.bias", f"{hf}.bias"))
            else:  # HF's LayerNorm always has a bias
                params.append(
                    zeros(f"{hf}.bias", [hidden], "use_bias_in_norms is false")
                )
            return params

        layer = [
            *layernorm("input_layernorm", "ln_1"),
            *layernorm("post_attention_layernorm", "ln_2"),
            column(
                "attention.query_key_value.weight", "attn.c_attn.weight", parts=parts
            ),
            row("attention.dense.weight", "attn.c_proj.weight"),
            column("mlp.linear1.weight", "mlp.c_fc.weight"),
            row("mlp.linear2.weight", "mlp.c_proj.weight"),
        ]
        bias = cfg.attention_bias
        if bias in ("all", "qkv"):
            layer.append(
                column(
                    "attention.query_key_value.bias", "attn.c_attn.bias", parts=parts
                )
            )
        else:
            layer.append(
                zeros("attn.c_attn.bias", [cfg.query_size + 2 * kv], "no QKV bias")
            )
        if bias == "all":
            layer.append(row_bias("attention.dense.bias", "attn.c_proj.bias"))
        else:
            layer.append(
                zeros("attn.c_proj.bias", [hidden], "no attention output bias")
            )
        if cfg.get("use_bias_in_mlp"):
            layer += [
                column("mlp.linear1.bias", "mlp.c_fc.bias"),
                row_bias("mlp.linear2.bias", "mlp.c_proj.bias"),
            ]
        else:
            layer += [
                zeros("mlp.c_fc.bias", [ffn], "use_bias_in_mlp is false"),
                zeros("mlp.c_proj.bias", [hidden], "use_bias_in_mlp is false"),
            ]
        return ParamMap(
            hf_layer_prefix="transformer.h.{i}.",
            embedding=[
                layout.embedding(
                    "transformer.wte.weight"
                ),  # first: the vocab-sized one
                replicated("position_embeddings.weight", "transformer.wpe.weight"),
            ],
            layer=layer,
            final_norm=layernorm("norm", "transformer.ln_f"),
            head=layout.lm_head(cfg, head, "lm_head.weight"),
        )
