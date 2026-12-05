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

"""LlamaForCausalLM <-> NeoX.

Many HF classes share Llama's layout (Mistral, Qwen2, ...). Subclass
LlamaSpec and override only what differs; see mistral.py.
"""

from typing import Any, Dict

from transformers import LlamaConfig

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import (
    ArchSpec,
    Head,
    InterleavedQKV,
    ParamMap,
    column,
    register,
    replicated,
    row,
    row_bias,
    zeros,
)
from ._common import invert, rope_scaling_from_hf

# NeoX gated activation -> HF hidden_act (HF applies it to gate_proj)
GATED_ACTIVATIONS = {"swiglu": "silu", "geglu": "gelu", "reglu": "relu"}


@register
class LlamaSpec(ArchSpec):
    name = "llama"
    hf_model_type = "llama"
    hf_config_class = LlamaConfig
    causal_lm_class = "LlamaForCausalLM"
    seq_cls_class = "LlamaForSequenceClassification"
    handled_args = frozenset(
        {
            "norm",
            "use_bias_in_norms",  # RMSNorm has no bias either way
            "pos_emb",
            "rotary_pct",
            "rotary_emb_base",
            "rope_scaling",
            "activation",
            "use_bias_in_attn_linear",
            "use_bias_in_mlp",
        }
    )

    def validate(self, cfg: NeoXConfig) -> None:
        target = self.causal_lm_class
        require(cfg, "norm", ["rmsnorm", "te_rmsnorm"], target)
        require(cfg, "pos_emb", ["rotary"], target)
        require(cfg, "rotary_pct", [1.0], target)
        require(cfg, "activation", list(GATED_ACTIVATIONS), target)
        linear1_out, linear2_in = cfg.mlp_sizes(gated=True)
        if linear1_out != 2 * linear2_in:
            raise UnsupportedConfigError(
                f"This config builds a gated MLP of mismatched widths "
                f"({linear1_out} vs 2 x {linear2_in})."
            )

    def hf_config_args(self, cfg: NeoXConfig, vocab_size: int) -> Dict[str, Any]:
        return {
            **self.common_hf_config_args(cfg, vocab_size),
            "intermediate_size": cfg.mlp_sizes(gated=True)[1],
            "num_key_value_heads": cfg.num_kv_heads,
            "head_dim": cfg.head_dim,
            "hidden_act": GATED_ACTIVATIONS[cfg.get("activation")],
            "rms_norm_eps": cfg.get("rms_norm_epsilon"),
            "rope_theta": cfg.get("rotary_emb_base"),
            "rope_scaling": cfg.get("rope_scaling"),
            "attention_bias": cfg.attention_bias != "none",
            "mlp_bias": bool(cfg.get("use_bias_in_mlp")),
        }

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        hf_config = self.hf_config_class(**self.hf_config_args(cfg, vocab_size))
        if head == Head.SEQ_CLS:
            hf_config.num_labels = 1
        return hf_config

    def from_hf_config(self, hf_config) -> Dict[str, Any]:
        return {
            **self.common_neox_args(hf_config),
            # NeoX shrinks a gated MLP's intermediate_size by 2/3; 3x gives back F exactly.
            "intermediate_size": 3 * hf_config.intermediate_size,
            "mlp_multiple_of": 1,
            "num_kv_heads": hf_config.num_key_value_heads,
            "norm": "rmsnorm",
            "rms_norm_epsilon": hf_config.rms_norm_eps,
            "use_bias_in_norms": False,
            "pos_emb": "rotary",
            "rotary_pct": 1.0,
            "rotary_emb_base": hf_config.rope_theta,
            "rope_scaling": rope_scaling_from_hf(
                getattr(hf_config, "rope_scaling", None)
            ),
            "activation": invert(GATED_ACTIVATIONS, hf_config.hidden_act, "hidden_act"),
            "use_bias_in_attn_linear": "all"
            if getattr(hf_config, "attention_bias", False)
            else "none",
            "use_bias_in_mlp": bool(getattr(hf_config, "mlp_bias", False)),
        }

    def param_map(self, cfg: NeoXConfig, head: Head) -> ParamMap:
        hidden = cfg.hidden_size
        kv = cfg.num_kv_heads * cfg.head_dim
        ffn = cfg.mlp_sizes(gated=True)[1]
        attn_bias = cfg.attention_bias

        def qkv(suffix):
            hf = tuple(f"self_attn.{p}_proj.{suffix}" for p in "qkv")
            neox = f"attention.query_key_value.{suffix}"
            if cfg.uses_gqa:  # each rank holds [Q_r; K_r; V_r]
                return column(neox, hf, parts=(hidden, kv, kv))
            return column(neox, hf, codec=InterleavedQKV(cfg.head_dim))

        layer = [
            replicated("input_layernorm.scale", "input_layernorm.weight"),
            replicated(
                "post_attention_layernorm.scale", "post_attention_layernorm.weight"
            ),
            qkv("weight"),
            row("attention.dense.weight", "self_attn.o_proj.weight"),
            # NeoX's linear1 holds [up; gate] on each rank.
            column(
                "mlp.linear1.weight",
                ("mlp.up_proj.weight", "mlp.gate_proj.weight"),
                parts=(ffn, ffn),
            ),
            row("mlp.linear2.weight", "mlp.down_proj.weight"),
        ]
        if attn_bias != "none":
            layer.append(qkv("bias"))
            if attn_bias == "all":
                layer.append(row_bias("attention.dense.bias", "self_attn.o_proj.bias"))
            else:  # "qkv": HF's attention_bias also adds an o_proj bias, kept at zero
                layer.append(
                    zeros(
                        "self_attn.o_proj.bias",
                        [hidden],
                        "use_bias_in_attn_linear is 'qkv'",
                    )
                )
        if cfg.get("use_bias_in_mlp"):
            layer += [
                column(
                    "mlp.linear1.bias",
                    ("mlp.up_proj.bias", "mlp.gate_proj.bias"),
                    parts=(ffn, ffn),
                ),
                row_bias("mlp.linear2.bias", "mlp.down_proj.bias"),
            ]

        return ParamMap(
            hf_layer_prefix="model.layers.{i}.",
            embedding=[column("word_embeddings.weight", "model.embed_tokens.weight")],
            layer=layer,
            final_norm=[replicated("norm.scale", "model.norm.weight")],
            head=self._head(cfg, head),
        )

    @staticmethod
    def _head(cfg: NeoXConfig, head: Head):
        if head == Head.SEQ_CLS:
            return [row("rm_linear.weight", "score.weight")]
        if cfg.get("no_weight_tying"):
            return [column("final_linear.weight", "lm_head.weight")]
        return []
