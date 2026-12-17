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

"""GraniteForCausalLM <-> NeoX: Granite 3.x, and dense Granite 4.x.

Differs from LlamaForCausalLM (llama.py) in four multipliers:

  HF GraniteConfig        NeoX
  embedding_multiplier    embedding_multiplier (aflah02/gpt-neox:embedding_multiplier)
  attention_multiplier    attention_softmax_scale (EleutherAI/gpt-neox#1535)
  residual_multiplier     residual_branch_multiplier
  logits_scaling          1 / output_logit_scale (EleutherAI/gpt-neox#1542)

GraniteConfig also has no head_dim field. The configs in configs/granite3*
and configs/granite4* use these args; the ones from open PRs only run with
those PRs applied (see config.py's PENDING_ARGS).

Dense Granite 4.x checkpoints on the Hub use GraniteMoeHybridForCausalLM,
which transformers 4.51 doesn't have. With every layer an attention layer
and no experts, that class computes exactly what GraniteForCausalLM does, so
NeoX models of that shape export here. Granite 3.x MoE (GraniteMoe*) isn't
supported: its router renormalizes the chosen experts' weights, NeoX's doesn't.

logits_scaling round-trips exactly when it's a power of two (Granite uses 4,
8 and 16). For other values, 1 / (1 / x) can differ from x in the last bit,
and HF's division differs from NeoX's multiplication in the last bit too.
"""

from transformers import GraniteConfig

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


@register
class GraniteSpec(ArchSpec):
    name = "granite"
    hf_model_type = "granite"
    hf_config_class = GraniteConfig
    causal_lm_class = "GraniteForCausalLM"
    seq_cls_class = None  # transformers has no GraniteForSequenceClassification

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
            "embedding_multiplier",  # and embedding_multiplier_dtype_rounding
            "attention_softmax_scale",
            "residual_branch_multiplier",
            "output_logit_scale",
        }
    )

    hf_mapped_fields = ArchSpec.COMMON_HF_MAPPED | {
        "intermediate_size",
        "num_key_value_heads",
        "hidden_act",
        "rms_norm_eps",
        "rope_theta",
        "rope_scaling",
        "attention_bias",
        "mlp_bias",
        "embedding_multiplier",
        "attention_multiplier",
        "residual_multiplier",
        "logits_scaling",
    }
    hf_inert_fields = {"use_cache": "a generation switch"}

    def validate(self, cfg: NeoXConfig) -> None:
        target = self.causal_lm_class
        require(cfg, "norm", ["rmsnorm", "te_rmsnorm"], target)
        require(cfg, "pos_emb", ["rotary"], target)
        require(cfg, "rotary_pct", [1.0], target)
        require(cfg, "activation", list(GATED_ACTIVATIONS), target)
        # attention_bias turns on q, k, v and o_proj biases together, as in Llama
        require(cfg, "use_bias_in_attn_linear", ["all", "none", "qkv"], target)
        # HF Granite multiplies by the Python float, without rounding it first
        require(cfg, "embedding_multiplier_dtype_rounding", [False], target)
        if float(cfg.get("output_logit_scale")) <= 0:
            raise UnsupportedConfigError("output_logit_scale must be positive.")
        reject_decoupled_head_dim(cfg, target)
        require_gated_mlp(cfg, target)

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        scale = cfg.get("attention_softmax_scale")
        return GraniteConfig(
            **self.common_hf_config_args(cfg, vocab_size),
            intermediate_size=cfg.mlp_sizes(gated=True)[1],
            num_key_value_heads=cfg.num_kv_heads,
            hidden_act=GATED_ACTIVATIONS[cfg.get("activation")],
            rms_norm_eps=cfg.get("rms_norm_epsilon"),
            rope_theta=cfg.get("rotary_emb_base"),
            rope_scaling=cfg.get("rope_scaling"),
            attention_bias=cfg.attention_bias != "none",
            mlp_bias=bool(cfg.get("use_bias_in_mlp")),
            embedding_multiplier=float(cfg.get("embedding_multiplier")),
            # NeoX's default scale is 1 / sqrt(head_dim); HF Granite's is 1.0
            attention_multiplier=(
                float(scale) if scale is not None else cfg.head_dim ** -0.5
            ),
            residual_multiplier=float(cfg.get("residual_branch_multiplier")),
            logits_scaling=1.0 / float(cfg.get("output_logit_scale")),
        )

    def from_hf_config(self, hf_config) -> dict:
        args = {
            **self.common_neox_args(hf_config),
            **gated_mlp_neox_args(hf_config.intermediate_size),
            "num_kv_heads": hf_config.num_key_value_heads,
            "activation": invert(GATED_ACTIVATIONS, hf_config.hidden_act, "hidden_act"),
            "norm": "rmsnorm",
            "rms_norm_epsilon": hf_config.rms_norm_eps,
            "use_bias_in_norms": False,
            "pos_emb": "rotary",
            "rotary_pct": 1.0,
            "rotary_emb_base": hf_config.rope_theta,
            "rope_scaling": rope_scaling_from_hf(hf_config.rope_scaling),
            "use_bias_in_attn_linear": "all" if hf_config.attention_bias else "none",
            "use_bias_in_mlp": bool(hf_config.mlp_bias),
            "residual_branch_multiplier": float(hf_config.residual_multiplier),
        }
        # Args from open PRs are written only when they differ from NeoX's
        # defaults, so configs that don't need them stay valid without the PRs.
        head_dim = hf_config.hidden_size // hf_config.num_attention_heads
        pending = {
            "embedding_multiplier": (float(hf_config.embedding_multiplier), 1.0),
            "attention_softmax_scale": (
                float(hf_config.attention_multiplier),
                head_dim**-0.5,
            ),
            "output_logit_scale": (1.0 / float(hf_config.logits_scaling), 1.0),
        }
        for key, (value, default) in pending.items():
            if value != default:
                args[key] = value
        return args

    def param_map(self, cfg: NeoXConfig, head: Head) -> ParamMap:
        # The weights are named and laid out exactly as in Llama.
        layer = [
            layout.rmsnorm("input_layernorm", "input_layernorm.weight"),
            layout.rmsnorm(
                "post_attention_layernorm", "post_attention_layernorm.weight"
            ),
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
        if cfg.get("use_bias_in_mlp"):
            layer += layout.gated_mlp_bias(
                cfg,
                up="mlp.up_proj.bias",
                gate="mlp.gate_proj.bias",
                down="mlp.down_proj.bias",
            )
        return ParamMap(
            hf_layer_prefix="model.layers.{i}.",
            embedding=[layout.embedding("model.embed_tokens.weight")],
            layer=layer,
            final_norm=[layout.rmsnorm("norm", "model.norm.weight")],
            head=layout.lm_head(cfg, head, "lm_head.weight"),
        )
