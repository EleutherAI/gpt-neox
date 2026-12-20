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

"""Config and weight mappings shared by decoders with Llama-style projections."""

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import ArchSpec, Head, ParamMap, column, row, row_bias, zeros
from . import _layout as layout
from ._common import invert

GATED_ACTIVATIONS = {"swiglu": "silu", "geglu": "gelu", "reglu": "relu"}

QKV_BIAS = ("self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias")


class RotaryDecoderSpec(ArchSpec):
    """A decoder with full-head RoPE, separate HF Q/K/V projections and a gated MLP."""

    norm_types = ("rmsnorm", "te_rmsnorm")
    handled_args = frozenset(
        {
            "norm",
            "use_bias_in_norms",
            "pos_emb",
            "rotary_pct",
            "rotary_emb_base",
            "activation",
            "use_bias_in_attn_linear",
            "use_bias_in_mlp",
        }
    )
    hf_mapped_fields = ArchSpec.COMMON_HF_MAPPED | {
        "intermediate_size",
        "num_key_value_heads",
        "hidden_act",
        "rope_theta",
    }

    def validate(self, cfg: NeoXConfig) -> None:
        target = self.causal_lm_class
        require(cfg, "norm", self.norm_types, target)
        require(cfg, "pos_emb", ["rotary"], target)
        require(cfg, "rotary_pct", [1.0], target)
        require(cfg, "activation", GATED_ACTIVATIONS, target)
        linear1_out, linear2_in = cfg.mlp_sizes(gated=True)
        if linear1_out != 2 * linear2_in:
            raise UnsupportedConfigError(
                f"This config builds a gated MLP of mismatched widths "
                f"({linear1_out} vs 2 x {linear2_in}), which {target} can't hold."
            )

    def decoder_config(self, cfg: NeoXConfig, vocab_size: int, head: Head, **fields):
        """Build the HF config from the shared decoder settings and this family's fields."""
        hf_config = self.hf_config_class(
            **self.common_hf_config_args(cfg, vocab_size),
            intermediate_size=cfg.mlp_sizes(gated=True)[1],
            num_key_value_heads=cfg.num_kv_heads,
            hidden_act=GATED_ACTIVATIONS[cfg.get("activation")],
            rope_theta=cfg.get("rotary_emb_base"),
            **fields,
        )
        if head == Head.SEQ_CLS and self.seq_cls_class:
            hf_config.num_labels = 1
        return hf_config

    def from_hf_config(self, hf_config) -> dict:
        return {
            **self.common_neox_args(hf_config),
            # NeoX makes each gated branch one third of its intermediate_size.
            "intermediate_size": 3 * hf_config.intermediate_size,
            "mlp_multiple_of": 1,
            "num_kv_heads": hf_config.num_key_value_heads,
            "activation": invert(GATED_ACTIVATIONS, hf_config.hidden_act, "hidden_act"),
            "use_bias_in_norms": False,
            "pos_emb": "rotary",
            "rotary_pct": 1.0,
            "rotary_emb_base": hf_config.rope_theta,
        }

    def attention_bias_params(self, cfg: NeoXConfig):
        """HF's attention_bias switch enables all four projection biases together."""
        if cfg.attention_bias == "none":
            return []
        out_key = "self_attn.o_proj.bias"
        if cfg.attention_bias == "all":
            out_bias = row_bias("attention.dense.bias", out_key)
        else:
            out_bias = zeros(
                out_key, [cfg.hidden_size], "use_bias_in_attn_linear is 'qkv'"
            )
        return [layout.qkv(cfg, *QKV_BIAS), out_bias]

    def param_map(self, cfg: NeoXConfig, head: Head) -> ParamMap:
        layer = []
        final_norm = []
        if cfg.get("norm") != "non_parametric_layernorm":
            layer += [
                layout.rmsnorm("input_layernorm", "input_layernorm.weight"),
                layout.rmsnorm(
                    "post_attention_layernorm", "post_attention_layernorm.weight"
                ),
            ]
            final_norm = [layout.rmsnorm("norm", "model.norm.weight")]

        # Each rank stores its up-projection slice followed by its gate slice.
        width = cfg.mlp_sizes(gated=True)[1]
        layer += [
            layout.qkv(
                cfg,
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
            ),
            row("attention.dense.weight", "self_attn.o_proj.weight"),
            column(
                "mlp.linear1.weight",
                ("mlp.up_proj.weight", "mlp.gate_proj.weight"),
                parts=(width, width),
            ),
            row("mlp.linear2.weight", "mlp.down_proj.weight"),
        ]
        if cfg.get("use_qk_norm"):
            layer += [
                layout.rmsnorm("attention.q_layernorm", "self_attn.q_norm.weight"),
                layout.rmsnorm("attention.k_layernorm", "self_attn.k_norm.weight"),
            ]
        layer += self.attention_bias_params(cfg)
        if cfg.get("use_bias_in_mlp"):
            layer += [
                column(
                    "mlp.linear1.bias",
                    ("mlp.up_proj.bias", "mlp.gate_proj.bias"),
                    parts=(width, width),
                ),
                row_bias("mlp.linear2.bias", "mlp.down_proj.bias"),
            ]

        return ParamMap(
            hf_layer_prefix="model.layers.{i}.",
            embedding=[layout.embedding("model.embed_tokens.weight")],
            layer=layer,
            final_norm=final_norm,
            head=layout.lm_head(cfg, head, "lm_head.weight"),
        )
