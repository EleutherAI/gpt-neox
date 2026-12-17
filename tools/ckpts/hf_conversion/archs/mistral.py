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

"""MistralForCausalLM <-> NeoX.

Differs from LlamaForCausalLM (llama.py) in:
- a sliding window on every layer (config.sliding_window = NeoX's
  sliding_window_width + 1, since HF counts the current token);
- no biases, and no attention_bias / mlp_bias fields;
- no rope_scaling field in transformers 4.51.
"""

from transformers import MistralConfig

from ..config import NeoXConfig, require
from ..spec import ArchSpec, Head, ParamMap, register
from . import _layout as layout
from ._common import (
    GATED_ACTIVATIONS,
    gated_mlp_neox_args,
    head_dim_neox_args,
    invert,
    require_gated_mlp,
)


@register
class MistralSpec(ArchSpec):
    name = "mistral"
    hf_model_type = "mistral"
    hf_config_class = MistralConfig
    causal_lm_class = "MistralForCausalLM"
    seq_cls_class = "MistralForSequenceClassification"

    handled_args = frozenset(
        {
            "norm",
            "use_bias_in_norms",  # RMSNorm has no bias either way
            "pos_emb",
            "rotary_pct",
            "rotary_emb_base",
            "activation",
            "use_bias_in_attn_linear",
            "use_bias_in_mlp",
            "sliding_window_width",
        }
    )

    hf_mapped_fields = ArchSpec.COMMON_HF_MAPPED | {
        "intermediate_size",
        "num_key_value_heads",
        "head_dim",
        "hidden_act",
        "rms_norm_eps",
        "rope_theta",
        "sliding_window",
    }
    hf_inert_fields = {"use_cache": "a generation switch"}

    def validate(self, cfg: NeoXConfig) -> None:
        target = self.causal_lm_class
        require(cfg, "norm", ["rmsnorm", "te_rmsnorm"], target)
        require(cfg, "pos_emb", ["rotary"], target)
        require(cfg, "rotary_pct", [1.0], target)
        require(cfg, "activation", list(GATED_ACTIVATIONS), target)
        require(cfg, "use_bias_in_attn_linear", ["none"], target)
        require(cfg, "use_bias_in_mlp", [False], target)
        require_gated_mlp(cfg, target)

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        width = cfg.get("sliding_window_width")
        hf_config = MistralConfig(
            **self.common_hf_config_args(cfg, vocab_size),
            intermediate_size=cfg.mlp_sizes(gated=True)[1],
            num_key_value_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            hidden_act=GATED_ACTIVATIONS[cfg.get("activation")],
            rms_norm_eps=cfg.get("rms_norm_epsilon"),
            rope_theta=cfg.get("rotary_emb_base"),
            sliding_window=width + 1 if width is not None else None,
        )
        if head == Head.SEQ_CLS:
            hf_config.num_labels = 1
        return hf_config

    def from_hf_config(self, hf_config) -> dict:
        window = hf_config.sliding_window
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
            "use_bias_in_attn_linear": "none",
            "use_bias_in_mlp": False,
            "sliding_window_width": window - 1 if window is not None else None,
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
        ]
        return ParamMap(
            hf_layer_prefix="model.layers.{i}.",
            embedding=[layout.embedding("model.embed_tokens.weight")],
            layer=layer,
            final_norm=[layout.rmsnorm("norm", "model.norm.weight")],
            head=layout.lm_head(cfg, head, "lm_head.weight"),
        )
