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

"""Qwen3ForCausalLM <-> NeoX.

Differs from LlamaForCausalLM (llama.py) in:
- per-head QK RMSNorm before RoPE: each query and key head is normalized over
  head_dim, with one weight vector for Q and one for K shared by all heads
  (NeoX's use_qk_norm with qk_norm_type "per_head" and an RMSNorm);
- no MLP biases and no mlp_bias field;
- an optional sliding window on the layers from max_window_layers on, which
  NeoX can't express, so use_sliding_window must be false.

Qwen3 0.6B, 4B and 32B have head_dim * heads != hidden_size; their NeoX
configs get an explicit head_dim, which needs EleutherAI/gpt-neox#1436.
"""

from transformers import Qwen3Config

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import ArchSpec, Head, ParamMap, register, zeros
from . import _layout as layout
from ._common import (
    GATED_ACTIVATIONS,
    gated_mlp_neox_args,
    head_dim_neox_args,
    invert,
    require_gated_mlp,
    rope_scaling_from_hf,
)


@register
class Qwen3Spec(ArchSpec):
    name = "qwen3"
    hf_model_type = "qwen3"
    hf_config_class = Qwen3Config
    causal_lm_class = "Qwen3ForCausalLM"
    seq_cls_class = "Qwen3ForSequenceClassification"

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
            "use_qk_norm",  # and its options qk_norm, qk_norm_type, qk_norm_separate
        }
    )

    hf_mapped_fields = ArchSpec.COMMON_HF_MAPPED | {
        "intermediate_size",
        "num_key_value_heads",
        "head_dim",
        "hidden_act",
        "rms_norm_eps",
        "rope_theta",
        "rope_scaling",
        "attention_bias",
        "use_sliding_window",
    }
    hf_inert_fields = {
        "use_cache": "a generation switch",
        "sliding_window": "only read when use_sliding_window is true",
        "max_window_layers": "only read when use_sliding_window is true",
    }

    def validate(self, cfg: NeoXConfig) -> None:
        target = self.causal_lm_class
        require(cfg, "norm", ["rmsnorm", "te_rmsnorm"], target)
        require(cfg, "pos_emb", ["rotary"], target)
        require(cfg, "rotary_pct", [1.0], target)
        require(cfg, "activation", list(GATED_ACTIVATIONS), target)
        # attention_bias turns on q, k, v and o_proj biases together, as in Llama
        require(cfg, "use_bias_in_attn_linear", ["all", "none", "qkv"], target)
        require(cfg, "use_bias_in_mlp", [False], target)
        require(cfg, "use_qk_norm", [True], target)
        require(cfg, "qk_norm_type", ["per_head"], target)
        qk_norm = cfg.get("qk_norm") or cfg.get("norm")
        if qk_norm not in ("rmsnorm", "te_rmsnorm"):
            raise UnsupportedConfigError(
                f"Qwen3's QK-norm is an RMSNorm with weights; qk_norm={qk_norm!r} isn't."
            )
        require_gated_mlp(cfg, target)

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        hf_config = Qwen3Config(
            **self.common_hf_config_args(cfg, vocab_size),
            intermediate_size=cfg.mlp_sizes(gated=True)[1],
            num_key_value_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            hidden_act=GATED_ACTIVATIONS[cfg.get("activation")],
            rms_norm_eps=cfg.get("rms_norm_epsilon"),
            rope_theta=cfg.get("rotary_emb_base"),
            rope_scaling=cfg.get("rope_scaling"),
            attention_bias=cfg.attention_bias != "none",
            use_sliding_window=False,
        )
        if head == Head.SEQ_CLS:
            hf_config.num_labels = 1
        return hf_config

    def from_hf_config(self, hf_config) -> dict:
        if hf_config.use_sliding_window:
            raise UnsupportedConfigError(
                "use_sliding_window=True: Qwen3 windows only the layers from "
                "max_window_layers on, which NeoX's sliding_window_width can't express."
            )
        return {
            **self.common_neox_args(hf_config),
            **gated_mlp_neox_args(hf_config.intermediate_size),
            **head_dim_neox_args(hf_config),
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
            "use_bias_in_mlp": False,
            "use_qk_norm": True,
            "qk_norm": "rmsnorm",
            "qk_norm_type": "per_head",
            # HF keeps separate Q and K weights; NeoX's shared norm would tie them
            "qk_norm_separate": True,
        }

    def param_map(self, cfg: NeoXConfig, head: Head) -> ParamMap:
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
            # With qk_norm_separate false NeoX stores one shared norm under
            # both names, so this mapping holds either way.
            layout.rmsnorm("attention.q_layernorm", "self_attn.q_norm.weight"),
            layout.rmsnorm("attention.k_layernorm", "self_attn.k_norm.weight"),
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
            final_norm=[layout.rmsnorm("norm", "model.norm.weight")],
            head=layout.lm_head(cfg, head, "lm_head.weight"),
        )
