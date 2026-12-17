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

"""OlmoForCausalLM (OLMo 1) <-> NeoX: a dense decoder with weightless LayerNorms.

HF's OlmoLayerNorm has no weight or bias and a fixed eps of 1e-5, which is
NeoX's non_parametric_layernorm with layernorm_epsilon 1e-5.
"""

from transformers import OlmoConfig

from ..config import UnsupportedConfigError
from ..spec import register
from ._dense_decoder import NON_PARAMETRIC_LAYERNORM, DenseDecoderSpec


@register
class OlmoSpec(DenseDecoderSpec):
    name = "olmo"
    hf_model_type = "olmo"
    hf_config_class = OlmoConfig
    causal_lm_class = "OlmoForCausalLM"
    seq_cls_class = None  # transformers has no OlmoForSequenceClassification
    norm = NON_PARAMETRIC_LAYERNORM
    norm_eps = 1e-5  # hard-coded in HF's OlmoLayerNorm
    mlp_bias = "none"
    has_head_dim = False  # OlmoConfig has no head_dim field in transformers 4.51
    extra_hf_mapped = frozenset({"clip_qkv"})

    def validate(self, cfg):
        super().validate(cfg)
        scaling = cfg.get("rope_scaling")
        if scaling and scaling.get("rope_type", scaling.get("type")) != "linear":
            raise UnsupportedConfigError(
                f"rope_scaling={scaling!r}: OlmoConfig only takes linear scaling "
                "(and dynamic, which NeoX doesn't implement)."
            )

    def hf_rope_scaling(self, cfg):
        # OlmoConfig in transformers 4.51 wants exactly {"type", "factor"}
        scaling = cfg.get("rope_scaling")
        if not scaling:
            return None
        return {"type": "linear", "factor": float(scaling["factor"])}

    def extra_hf_config_args(self, cfg):
        return {"clip_qkv": None}

    def check_hf_values(self, hf_config):
        if hf_config.clip_qkv is not None:
            raise UnsupportedConfigError(
                f"clip_qkv={hf_config.clip_qkv}: NeoX doesn't clip Q/K/V activations."
            )
