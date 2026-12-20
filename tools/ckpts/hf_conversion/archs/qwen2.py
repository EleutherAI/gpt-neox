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

"""Qwen2 and Qwen2.5 use bias only on their query, key and value projections."""

from transformers import Qwen2Config

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import Head, register
from . import _layout as layout
from ._common import reject_decoupled_head_dim, rope_scaling_from_hf
from ._rotary import QKV_BIAS, RotaryDecoderSpec


@register
class Qwen2Spec(RotaryDecoderSpec):
    name = "qwen2"
    hf_model_type = "qwen2"
    hf_config_class = Qwen2Config
    causal_lm_class = "Qwen2ForCausalLM"
    seq_cls_class = "Qwen2ForSequenceClassification"

    handled_args = RotaryDecoderSpec.handled_args | {"rope_scaling"}
    hf_mapped_fields = RotaryDecoderSpec.hf_mapped_fields | {
        "rms_norm_eps",
        "rope_scaling",
        "use_sliding_window",
    }
    hf_inert_fields = {
        **RotaryDecoderSpec.hf_inert_fields,
        "sliding_window": "only read when use_sliding_window is true",
        "max_window_layers": "only read when use_sliding_window is true",
    }
    hf_legacy_defaults = {"use_mrope": False}

    def validate(self, cfg: NeoXConfig) -> None:
        super().validate(cfg)
        target = self.causal_lm_class
        require(cfg, "use_bias_in_attn_linear", ["qkv", "none"], target)
        require(cfg, "use_bias_in_mlp", [False], target)
        reject_decoupled_head_dim(cfg, target)

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        return self.decoder_config(
            cfg,
            vocab_size,
            head,
            rms_norm_eps=cfg.get("rms_norm_epsilon"),
            rope_scaling=cfg.get("rope_scaling"),
            use_sliding_window=False,
        )

    def from_hf_config(self, hf_config) -> dict:
        if hf_config.use_sliding_window:
            raise UnsupportedConfigError(
                "use_sliding_window=True: Qwen2 windows only the layers from "
                "max_window_layers on, which NeoX's sliding_window_width can't express."
            )
        return {
            **super().from_hf_config(hf_config),
            "norm": "rmsnorm",
            "rms_norm_epsilon": hf_config.rms_norm_eps,
            "rope_scaling": rope_scaling_from_hf(hf_config.rope_scaling),
            "use_bias_in_attn_linear": "qkv",
            "use_bias_in_mlp": False,
        }

    def attention_bias_params(self, cfg: NeoXConfig):
        if cfg.attention_bias == "qkv":
            return [layout.qkv(cfg, *QKV_BIAS)]
        return layout.qkv_bias_zeros(
            cfg, *QKV_BIAS, "use_bias_in_attn_linear is 'none'"
        )
