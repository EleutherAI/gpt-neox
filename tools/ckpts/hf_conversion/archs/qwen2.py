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

"""Qwen2ForCausalLM <-> NeoX: the HF class of Qwen1.5, Qwen2 and Qwen2.5.

Differs from LlamaForCausalLM (llama.py) in:
- q, k and v always have biases and o_proj never does (NeoX's
  use_bias_in_attn_linear "qkv"; "none" exports zero q/k/v biases);
- no MLP biases, and no attention_bias / mlp_bias / head_dim fields;
- an optional sliding window on the layers from max_window_layers on, which
  NeoX can't express, so use_sliding_window must be false.

Qwen1 has the same architecture (configs/qwen1), so Qwen1-shaped NeoX models
export here too. Qwen1's own HF checkpoints use remote code and aren't
importable.
"""

from transformers import Qwen2Config

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import ArchSpec, Head, ParamMap, register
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
class Qwen2Spec(ArchSpec):
    name = "qwen2"
    hf_model_type = "qwen2"
    hf_config_class = Qwen2Config
    causal_lm_class = "Qwen2ForCausalLM"
    seq_cls_class = "Qwen2ForSequenceClassification"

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

    hf_mapped_fields = ArchSpec.COMMON_HF_MAPPED | {
        "intermediate_size",
        "num_key_value_heads",
        "hidden_act",
        "rms_norm_eps",
        "rope_theta",
        "rope_scaling",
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
        require(cfg, "use_bias_in_attn_linear", ["qkv", "none"], target)
        require(cfg, "use_bias_in_mlp", [False], target)
        reject_decoupled_head_dim(cfg, target)
        require_gated_mlp(cfg, target)

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        hf_config = Qwen2Config(
            **self.common_hf_config_args(cfg, vocab_size),
            intermediate_size=cfg.mlp_sizes(gated=True)[1],
            num_key_value_heads=cfg.num_kv_heads,
            hidden_act=GATED_ACTIVATIONS[cfg.get("activation")],
            rms_norm_eps=cfg.get("rms_norm_epsilon"),
            rope_theta=cfg.get("rotary_emb_base"),
            rope_scaling=cfg.get("rope_scaling"),
            use_sliding_window=False,
        )
        if head == Head.SEQ_CLS:
            hf_config.num_labels = 1
        return hf_config

    def from_hf_config(self, hf_config) -> dict:
        if hf_config.use_sliding_window:
            raise UnsupportedConfigError(
                "use_sliding_window=True: Qwen2 windows only the layers from "
                "max_window_layers on, which NeoX's sliding_window_width can't express."
            )
        return {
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
            "use_bias_in_attn_linear": "qkv",
            "use_bias_in_mlp": False,
        }

    def param_map(self, cfg: NeoXConfig, head: Head) -> ParamMap:
        qkv_bias = (
            "self_attn.q_proj.bias",
            "self_attn.k_proj.bias",
            "self_attn.v_proj.bias",
        )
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
        if cfg.attention_bias == "qkv":
            layer.append(layout.qkv(cfg, *qkv_bias))
        else:  # "none": Qwen2 has the biases anyway, so export them as zeros
            layer += layout.qkv_bias_zeros(
                cfg, *qkv_bias, "use_bias_in_attn_linear is 'none'"
            )
        return ParamMap(
            hf_layer_prefix="model.layers.{i}.",
            embedding=[layout.embedding("model.embed_tokens.weight")],
            layer=layer,
            final_norm=[layout.rmsnorm("norm", "model.norm.weight")],
            head=layout.lm_head(cfg, head, "lm_head.weight"),
        )
