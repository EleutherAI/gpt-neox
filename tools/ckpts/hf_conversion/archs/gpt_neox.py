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

"""GPTNeoXForCausalLM (Pythia, GPT-NeoX-20B) <-> NeoX.

Unlike the Llama-style classes, HF's GPT-NeoX keeps NeoX's own fused,
per-head-interleaved query_key_value and an ungated MLP, uses LayerNorm
(always with a bias, exported as zeros when NeoX has none), and can apply
RoPE to part of each head (rotary_pct).
"""

from transformers import GPTNeoXConfig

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
    rope_scaling_from_hf,
)

# NeoX activation -> HF hidden_act, for the plain (ungated) MLP. With
# bias_gelu_fusion, NeoX's gelu is the tanh approximation: HF's gelu_fast.
ACTIVATIONS = {"gelu": "gelu", "relu": "relu", "silu": "silu"}
TANH_GELU = "gelu_fast"


@register
class GPTNeoXSpec(ArchSpec):
    name = "neox"
    hf_model_type = "gpt_neox"
    hf_config_class = GPTNeoXConfig
    causal_lm_class = "GPTNeoXForCausalLM"
    seq_cls_class = "GPTNeoXForSequenceClassification"
    hf_mapped_fields = ArchSpec.COMMON_HF_MAPPED | {
        "intermediate_size",
        "hidden_act",
        "hidden_dropout",
        "rotary_pct",
        "rotary_emb_base",
        "rope_scaling",
        "use_parallel_residual",
        "layer_norm_eps",
        "attention_bias",
    }
    hf_inert_fields = {
        "use_cache": "a generation switch",
        "classifier_dropout": "dropout in the token-classification head only",
    }
    # GPTNeoXConfig sets these from rotary_pct / rotary_emb_base and the model
    # computes with them; a config.json must not disagree.
    hf_aliases = {
        "partial_rotary_factor": "rotary_pct",
        "rope_theta": "rotary_emb_base",
    }
    handled_args = frozenset(
        {
            "norm",
            "use_bias_in_norms",
            "pos_emb",
            "rotary_pct",
            "rotary_emb_base",
            "rope_scaling",
            "activation",
            "bias_gelu_fusion",  # picks the GELU variant
            "gpt_j_residual",
            "use_bias_in_attn_linear",
            "use_bias_in_mlp",
        }
    )

    def validate(self, cfg: NeoXConfig) -> None:
        target = self.causal_lm_class
        require(cfg, "norm", ["layernorm", "te_layernorm"], target)
        require(cfg, "pos_emb", ["rotary"], target)
        require(cfg, "activation", list(ACTIVATIONS), target)
        reject_decoupled_head_dim(cfg, target)
        if cfg.uses_gqa:
            raise UnsupportedConfigError(
                f"num_kv_heads={cfg.num_kv_heads} (grouped-query attention) can't be "
                f"exported to {target}; try the llama export."
            )
        linear1_out, linear2_in = cfg.mlp_sizes(gated=False)
        if linear1_out != linear2_in:
            raise UnsupportedConfigError(
                f"This config builds an MLP of mismatched widths ({linear1_out} vs {linear2_in})."
            )

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        hf_config = GPTNeoXConfig(
            **self.common_hf_config_args(cfg, vocab_size),
            intermediate_size=cfg.mlp_sizes(gated=False)[0],
            hidden_act=plain_mlp_activation_to_hf(cfg, ACTIVATIONS, TANH_GELU),
            rotary_pct=cfg.get("rotary_pct"),
            rotary_emb_base=cfg.get("rotary_emb_base"),
            rope_scaling=cfg.get("rope_scaling"),
            use_parallel_residual=bool(cfg.get("gpt_j_residual")),
            layer_norm_eps=cfg.get("layernorm_epsilon"),
            attention_bias=cfg.attention_bias != "none",
            hidden_dropout=cfg.get("hidden_dropout"),
        )
        if head == Head.SEQ_CLS:
            hf_config.num_labels = 1
        return hf_config

    def from_hf_config(self, hf_config):
        return {
            **self.common_neox_args(hf_config),
            "intermediate_size": hf_config.intermediate_size,
            "mlp_multiple_of": 1,
            "norm": "layernorm",
            "layernorm_epsilon": hf_config.layer_norm_eps,
            "use_bias_in_norms": True,
            "pos_emb": "rotary",
            "rotary_pct": hf_config.rotary_pct,
            "rotary_emb_base": hf_config.rotary_emb_base,
            "rope_scaling": rope_scaling_from_hf(hf_config.rope_scaling),
            **plain_mlp_activation_from_hf(
                hf_config.hidden_act, ACTIVATIONS, "hidden_act"
            ),
            "gpt_j_residual": hf_config.use_parallel_residual,
            "use_bias_in_attn_linear": "all" if hf_config.attention_bias else "none",
            "use_bias_in_mlp": True,
            "hidden_dropout": hf_config.hidden_dropout,
        }

    def param_map(self, cfg: NeoXConfig, head: Head) -> ParamMap:
        hidden = cfg.hidden_size
        ffn = cfg.mlp_sizes(gated=False)[0]
        norm_bias = bool(cfg.get("use_bias_in_norms"))
        attn_bias = cfg.attention_bias
        mlp_bias = bool(cfg.get("use_bias_in_mlp"))

        def norm(neox, hf):
            # HF's LayerNorm always has a bias; NeoX's can be turned off.
            params = [replicated(f"{neox}.weight", f"{hf}.weight")]
            if norm_bias:
                params.append(replicated(f"{neox}.bias", f"{hf}.bias"))
            else:
                params.append(
                    zeros(f"{hf}.bias", [hidden], "use_bias_in_norms is false")
                )
            return params

        # NeoX and HF GPT-NeoX share the per-head interleaved QKV layout.
        layer = [
            *norm("input_layernorm", "input_layernorm"),
            *norm("post_attention_layernorm", "post_attention_layernorm"),
            column(
                "attention.query_key_value.weight", "attention.query_key_value.weight"
            ),
            row("attention.dense.weight", "attention.dense.weight"),
            column("mlp.linear1.weight", "mlp.dense_h_to_4h.weight"),
            row("mlp.linear2.weight", "mlp.dense_4h_to_h.weight"),
        ]
        if attn_bias != "none":
            layer.append(
                column(
                    "attention.query_key_value.bias", "attention.query_key_value.bias"
                )
            )
            if attn_bias == "all":
                layer.append(row_bias("attention.dense.bias", "attention.dense.bias"))
            else:  # "qkv": HF's attention_bias also adds an output bias, kept at zero
                layer.append(
                    zeros(
                        "attention.dense.bias",
                        [hidden],
                        "use_bias_in_attn_linear is 'qkv'",
                    )
                )
        if mlp_bias:
            layer += [
                column("mlp.linear1.bias", "mlp.dense_h_to_4h.bias"),
                row_bias("mlp.linear2.bias", "mlp.dense_4h_to_h.bias"),
            ]
        else:
            layer += [
                zeros("mlp.dense_h_to_4h.bias", [ffn], "use_bias_in_mlp is false"),
                zeros("mlp.dense_4h_to_h.bias", [hidden], "use_bias_in_mlp is false"),
            ]

        return ParamMap(
            hf_layer_prefix="gpt_neox.layers.{i}.",
            embedding=[layout.embedding("gpt_neox.embed_in.weight")],
            layer=layer,
            final_norm=norm("norm", "gpt_neox.final_layer_norm"),
            head=layout.lm_head(cfg, head, "embed_out.weight"),
        )
