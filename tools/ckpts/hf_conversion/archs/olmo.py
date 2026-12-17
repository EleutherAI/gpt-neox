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

"""OlmoForCausalLM (OLMo 1) <-> NeoX.

Differs from LlamaForCausalLM (llama.py) in:
- weightless LayerNorms: HF's OlmoLayerNorm has no weight or bias and a
  fixed eps of 1e-5 (NeoX's non_parametric_layernorm, layernorm_epsilon 1e-5),
  so there are no norm weights to map;
- no MLP biases, and no mlp_bias / head_dim / rms_norm_eps fields;
- rope_scaling in the older {"type", "factor"} format, linear only;
- clip_qkv, which NeoX doesn't implement, so it must be unset.
"""

from transformers import OlmoConfig

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import ArchSpec, Head, ParamMap, register, zeros
from . import _layout as layout
from ._common import (
    GATED_ACTIVATIONS,
    gated_mlp_neox_args,
    invert,
    reject_decoupled_head_dim,
    require_gated_mlp,
    rope_scaling_from_hf,
)

OLMO_LAYERNORM_EPS = 1e-5  # hard-coded in HF's OlmoLayerNorm


@register
class OlmoSpec(ArchSpec):
    name = "olmo"
    hf_model_type = "olmo"
    hf_config_class = OlmoConfig
    causal_lm_class = "OlmoForCausalLM"
    seq_cls_class = None  # transformers has no OlmoForSequenceClassification

    handled_args = frozenset(
        {
            "norm",
            "use_bias_in_norms",  # a non-parametric norm has no bias either way
            "pos_emb",
            "rotary_pct",
            "rotary_emb_base",
            "rope_scaling",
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
        "rope_scaling",
        "attention_bias",
        "clip_qkv",
    }
    hf_inert_fields = {"use_cache": "a generation switch"}

    def validate(self, cfg: NeoXConfig) -> None:
        target = self.causal_lm_class
        require(cfg, "norm", ["non_parametric_layernorm"], target)
        require(cfg, "layernorm_epsilon", [OLMO_LAYERNORM_EPS], target)
        require(cfg, "pos_emb", ["rotary"], target)
        require(cfg, "rotary_pct", [1.0], target)
        require(cfg, "activation", list(GATED_ACTIVATIONS), target)
        # attention_bias turns on q, k, v and o_proj biases together, as in Llama
        require(cfg, "use_bias_in_attn_linear", ["all", "none", "qkv"], target)
        require(cfg, "use_bias_in_mlp", [False], target)
        scaling = cfg.get("rope_scaling")
        if scaling and scaling.get("rope_type", scaling.get("type")) != "linear":
            raise UnsupportedConfigError(
                f"rope_scaling={scaling!r}: OlmoConfig only takes linear scaling "
                "(and dynamic, which NeoX doesn't implement)."
            )
        reject_decoupled_head_dim(cfg, target)
        require_gated_mlp(cfg, target)

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        scaling = cfg.get("rope_scaling")
        return OlmoConfig(
            **self.common_hf_config_args(cfg, vocab_size),
            intermediate_size=cfg.mlp_sizes(gated=True)[1],
            num_key_value_heads=cfg.num_kv_heads,
            hidden_act=GATED_ACTIVATIONS[cfg.get("activation")],
            rope_theta=cfg.get("rotary_emb_base"),
            # OlmoConfig in transformers 4.51 wants exactly {"type", "factor"}
            rope_scaling=(
                {"type": "linear", "factor": float(scaling["factor"])}
                if scaling
                else None
            ),
            attention_bias=cfg.attention_bias != "none",
            clip_qkv=None,
        )

    def from_hf_config(self, hf_config) -> dict:
        if hf_config.clip_qkv is not None:
            raise UnsupportedConfigError(
                f"clip_qkv={hf_config.clip_qkv}: NeoX doesn't clip Q/K/V activations."
            )
        return {
            **self.common_neox_args(hf_config),
            **gated_mlp_neox_args(hf_config.intermediate_size),
            "num_kv_heads": hf_config.num_key_value_heads,
            "activation": invert(GATED_ACTIVATIONS, hf_config.hidden_act, "hidden_act"),
            "norm": "non_parametric_layernorm",
            "layernorm_epsilon": OLMO_LAYERNORM_EPS,
            "use_bias_in_norms": False,
            "pos_emb": "rotary",
            "rotary_pct": 1.0,
            "rotary_emb_base": hf_config.rope_theta,
            "rope_scaling": rope_scaling_from_hf(hf_config.rope_scaling),
            "use_bias_in_attn_linear": "all" if hf_config.attention_bias else "none",
            "use_bias_in_mlp": False,
        }

    def param_map(self, cfg: NeoXConfig, head: Head) -> ParamMap:
        # No norm weights anywhere: the norms are weightless on both sides.
        layer = [
            layout.qkv(
                cfg,
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
            ),
            layout.attention_out("self_attn.o_proj.weight"),
            *layout.gated_mlp(
                cfg,
                up="mlp.up_proj.weight",
                gate="mlp.gate_proj.weight",
                down="mlp.down_proj.weight",
            ),
        ]
        if cfg.attention_bias != "none":
            layer.append(
                layout.qkv(
                    cfg,
                    "self_attn.q_proj.bias",
                    "self_attn.k_proj.bias",
                    "self_attn.v_proj.bias",
                )
            )
            if cfg.attention_bias == "all":
                layer.append(layout.attention_out_bias("self_attn.o_proj.bias"))
            else:  # "qkv": HF has an o_proj bias too, so export it as zeros
                layer.append(
                    zeros(
                        "self_attn.o_proj.bias",
                        [cfg.hidden_size],
                        "use_bias_in_attn_linear is 'qkv'",
                    )
                )
        return ParamMap(
            hf_layer_prefix="model.layers.{i}.",
            embedding=[layout.embedding("model.embed_tokens.weight")],
            layer=layer,
            final_norm=[],
            head=layout.lm_head(cfg, head, "lm_head.weight"),
        )
