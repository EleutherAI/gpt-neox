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

"""Llama supports configurable head width, RoPE scaling and projection biases."""

from transformers import LlamaConfig

from ..config import NeoXConfig, require
from ..spec import Head, register
from ._common import head_dim_neox_args, rope_scaling_from_hf
from ._rotary import RotaryDecoderSpec


@register
class LlamaSpec(RotaryDecoderSpec):
    name = "llama"
    hf_model_type = "llama"
    hf_config_class = LlamaConfig
    causal_lm_class = "LlamaForCausalLM"
    seq_cls_class = "LlamaForSequenceClassification"

    handled_args = RotaryDecoderSpec.handled_args | {"rope_scaling"}
    hf_mapped_fields = RotaryDecoderSpec.hf_mapped_fields | {
        "head_dim",
        "rms_norm_eps",
        "rope_scaling",
        "attention_bias",
        "mlp_bias",
    }
    hf_inert_fields = {
        **RotaryDecoderSpec.hf_inert_fields,
        "pretraining_tp": "splits the same matmuls into slices; same result",
    }

    def validate(self, cfg: NeoXConfig) -> None:
        super().validate(cfg)
        require(
            cfg, "use_bias_in_attn_linear", ["all", "none", "qkv"], self.causal_lm_class
        )

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        return self.decoder_config(
            cfg,
            vocab_size,
            head,
            head_dim=cfg.head_dim,
            rms_norm_eps=cfg.get("rms_norm_epsilon"),
            rope_scaling=cfg.get("rope_scaling"),
            attention_bias=cfg.attention_bias != "none",
            mlp_bias=bool(cfg.get("use_bias_in_mlp")),
        )

    def from_hf_config(self, hf_config) -> dict:
        return {
            **super().from_hf_config(hf_config),
            **head_dim_neox_args(hf_config),
            "norm": "rmsnorm",
            "rms_norm_epsilon": hf_config.rms_norm_eps,
            "rope_scaling": rope_scaling_from_hf(hf_config.rope_scaling),
            "use_bias_in_attn_linear": "all" if hf_config.attention_bias else "none",
            "use_bias_in_mlp": bool(hf_config.mlp_bias),
        }
