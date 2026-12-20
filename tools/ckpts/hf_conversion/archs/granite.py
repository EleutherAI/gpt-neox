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

"""Dense Granite models scale embeddings, attention, residuals and logits."""

from transformers import GraniteConfig

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import Head, register
from ._common import reject_decoupled_head_dim, rope_scaling_from_hf
from ._rotary import RotaryDecoderSpec


@register
class GraniteSpec(RotaryDecoderSpec):
    name = "granite"
    hf_model_type = "granite"
    hf_config_class = GraniteConfig
    causal_lm_class = "GraniteForCausalLM"

    handled_args = RotaryDecoderSpec.handled_args | {
        "rope_scaling",
        "embedding_multiplier",
        "attention_softmax_scale",
        "residual_branch_multiplier",
        "output_logit_scale",
    }
    hf_mapped_fields = RotaryDecoderSpec.hf_mapped_fields | {
        "rms_norm_eps",
        "rope_scaling",
        "attention_bias",
        "mlp_bias",
        "embedding_multiplier",
        "attention_multiplier",
        "residual_multiplier",
        "logits_scaling",
    }

    def validate(self, cfg: NeoXConfig) -> None:
        super().validate(cfg)
        target = self.causal_lm_class
        require(cfg, "use_bias_in_attn_linear", ["all", "none", "qkv"], target)
        # HF Granite multiplies by the Python float, without rounding it first
        require(cfg, "embedding_multiplier_dtype_rounding", [False], target)
        if float(cfg.get("output_logit_scale")) <= 0:
            raise UnsupportedConfigError("output_logit_scale must be positive.")
        reject_decoupled_head_dim(cfg, target)

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        scale = cfg.get("attention_softmax_scale")
        return self.decoder_config(
            cfg,
            vocab_size,
            head,
            rms_norm_eps=cfg.get("rms_norm_epsilon"),
            rope_scaling=cfg.get("rope_scaling"),
            attention_bias=cfg.attention_bias != "none",
            mlp_bias=bool(cfg.get("use_bias_in_mlp")),
            embedding_multiplier=float(cfg.get("embedding_multiplier")),
            # NeoX's default scale is 1 / sqrt(head_dim); HF Granite's is 1.0
            attention_multiplier=(
                float(scale) if scale is not None else cfg.head_dim**-0.5
            ),
            residual_multiplier=float(cfg.get("residual_branch_multiplier")),
            logits_scaling=1.0 / float(cfg.get("output_logit_scale")),
        )

    def from_hf_config(self, hf_config) -> dict:
        args = {
            **super().from_hf_config(hf_config),
            "norm": "rmsnorm",
            "rms_norm_epsilon": hf_config.rms_norm_eps,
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
