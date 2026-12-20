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
from ..weights import Head
from . import _rotary as rotary
from ._common import reject_decoupled_head_dim, rope_scaling_from_hf

OLMO_LAYERNORM_EPS = 1e-5

HF_CONFIG = OlmoConfig
CAUSAL_LM = "OlmoForCausalLM"
SEQ_CLS = None

HANDLED_ARGS = rotary.HANDLED_ARGS | {"layernorm_epsilon", "rope_scaling"}
HF_MAPPED_FIELDS = rotary.HF_MAPPED_FIELDS | {
    "rope_scaling",
    "attention_bias",
    "clip_qkv",
}
HF_LEGACY_DEFAULTS = {"pretraining_tp": 1}
HF_INERT_FIELDS = {"use_cache": "a generation switch"}


def validate_config(cfg: NeoXConfig) -> None:
    rotary.check_config(
        cfg, HANDLED_ARGS, CAUSAL_LM, norms=("non_parametric_layernorm",)
    )
    require(cfg, "layernorm_epsilon", [OLMO_LAYERNORM_EPS], CAUSAL_LM)
    require(cfg, "use_bias_in_attn_linear", ["all", "none", "qkv"], CAUSAL_LM)
    require(cfg, "use_bias_in_mlp", [False], CAUSAL_LM)
    scaling = cfg.get("rope_scaling")
    if scaling and scaling.get("rope_type", scaling.get("type")) != "linear":
        raise UnsupportedConfigError(
            f"rope_scaling={scaling!r}: OlmoConfig only takes linear scaling "
            "(and dynamic, which NeoX doesn't implement)."
        )
    reject_decoupled_head_dim(cfg, CAUSAL_LM)


def to_hf_config(cfg: NeoXConfig, vocab_size: int, head: Head):
    scaling = cfg.get("rope_scaling")
    return OlmoConfig(
        **rotary.hf_args(cfg, vocab_size),
        # OlmoConfig in transformers 4.51 wants exactly {"type", "factor"}
        rope_scaling=(
            {"type": "linear", "factor": float(scaling["factor"])} if scaling else None
        ),
        attention_bias=cfg.attention_bias != "none",
        clip_qkv=None,
    )


def from_hf_config(hf_config) -> dict:
    if hf_config.clip_qkv is not None:
        raise UnsupportedConfigError(
            f"clip_qkv={hf_config.clip_qkv}: NeoX doesn't clip Q/K/V activations."
        )
    return {
        **rotary.neox_args(hf_config),
        "norm": "non_parametric_layernorm",
        "layernorm_epsilon": OLMO_LAYERNORM_EPS,
        "rope_scaling": rope_scaling_from_hf(hf_config.rope_scaling),
        "use_bias_in_attn_linear": "all" if hf_config.attention_bias else "none",
        "use_bias_in_mlp": False,
    }


weight_map = rotary.llama_weights
