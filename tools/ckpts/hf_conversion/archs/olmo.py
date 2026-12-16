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

"""OlmoForCausalLM (OLMo 1) <-> NeoX: Llama's layout with weightless LayerNorms.

HF's OlmoLayerNorm has no weight or bias and a fixed eps of 1e-5, which is
NeoX's non_parametric_layernorm with layernorm_epsilon 1e-5.
"""

from transformers import OlmoConfig

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import Head, register
from .llama import GATED_ACTIVATIONS, LlamaSpec

OLMO_LAYERNORM_EPS = 1e-5  # hard-coded in HF's OlmoLayerNorm


@register
class OlmoSpec(LlamaSpec):
    name = "olmo"
    hf_model_type = "olmo"
    hf_config_class = OlmoConfig
    causal_lm_class = "OlmoForCausalLM"
    seq_cls_class = None  # transformers has no OlmoForSequenceClassification

    def validate(self, cfg: NeoXConfig) -> None:
        target = self.causal_lm_class
        require(cfg, "norm", ["non_parametric_layernorm"], target)
        require(cfg, "layernorm_epsilon", [OLMO_LAYERNORM_EPS], target)
        require(cfg, "use_bias_in_mlp", [False], target)  # OlmoMLP has no biases
        self._validate_llama_like(cfg)

    def _validate_llama_like(self, cfg: NeoXConfig) -> None:
        # LlamaSpec.validate minus its RMSNorm requirement
        target = self.causal_lm_class
        require(cfg, "pos_emb", ["rotary"], target)
        require(cfg, "rotary_pct", [1.0], target)
        require(cfg, "activation", list(GATED_ACTIVATIONS), target)
        linear1_out, linear2_in = cfg.mlp_sizes(gated=True)
        if linear1_out != 2 * linear2_in:
            raise UnsupportedConfigError(
                f"This config builds a gated MLP of mismatched widths "
                f"({linear1_out} vs 2 x {linear2_in})."
            )

    def hf_config_args(self, cfg, vocab_size):
        args = super().hf_config_args(cfg, vocab_size)
        for key in ("rms_norm_eps", "mlp_bias", "head_dim"):
            del args[key]
        args["clip_qkv"] = None
        return args

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        return self.hf_config_class(**self.hf_config_args(cfg, vocab_size))

    def from_hf_config(self, hf_config):
        if getattr(hf_config, "clip_qkv", None) is not None:
            raise UnsupportedConfigError(
                f"clip_qkv={hf_config.clip_qkv}: NeoX doesn't clip Q/K/V activations."
            )
        args = super().from_hf_config(hf_config)
        del args["rms_norm_epsilon"]
        args.update(
            norm="non_parametric_layernorm",
            layernorm_epsilon=OLMO_LAYERNORM_EPS,
            use_bias_in_mlp=False,
        )
        return args

    def layer_norm_params(self, cfg: NeoXConfig):
        return []  # weightless on both sides

    def final_norm_params(self, cfg: NeoXConfig):
        return []
