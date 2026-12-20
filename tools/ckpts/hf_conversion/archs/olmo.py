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

"""OLMo 1 uses weightless LayerNorm with a fixed epsilon."""

from transformers import OlmoConfig

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import Head, register
from ._common import reject_decoupled_head_dim, rope_scaling_from_hf
from ._rotary import RotaryDecoderSpec

OLMO_LAYERNORM_EPS = 1e-5


@register
class OlmoSpec(RotaryDecoderSpec):
    name = "olmo"
    hf_model_type = "olmo"
    hf_config_class = OlmoConfig
    causal_lm_class = "OlmoForCausalLM"
    norm_types = ("non_parametric_layernorm",)

    handled_args = RotaryDecoderSpec.handled_args | {"rope_scaling"}
    hf_mapped_fields = RotaryDecoderSpec.hf_mapped_fields | {
        "rope_scaling",
        "attention_bias",
        "clip_qkv",
    }
    hf_legacy_defaults = {"pretraining_tp": 1}

    def validate(self, cfg: NeoXConfig) -> None:
        super().validate(cfg)
        target = self.causal_lm_class
        require(cfg, "layernorm_epsilon", [OLMO_LAYERNORM_EPS], target)
        require(cfg, "use_bias_in_attn_linear", ["all", "none", "qkv"], target)
        require(cfg, "use_bias_in_mlp", [False], target)
        scaling = cfg.get("rope_scaling")
        if scaling and scaling.get("rope_type", scaling.get("type")) != "linear":
            raise UnsupportedConfigError(
                f"rope_scaling={scaling!r}: OlmoConfig only takes linear scaling "
                "(and dynamic, which NeoX doesn't implement)."
            )
        reject_decoupled_head_dim(cfg, target)

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        scaling = cfg.get("rope_scaling")
        return self.decoder_config(
            cfg,
            vocab_size,
            head,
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
            **super().from_hf_config(hf_config),
            "norm": "non_parametric_layernorm",
            "layernorm_epsilon": OLMO_LAYERNORM_EPS,
            "rope_scaling": rope_scaling_from_hf(hf_config.rope_scaling),
            "use_bias_in_attn_linear": "all" if hf_config.attention_bias else "none",
            "use_bias_in_mlp": False,
        }
