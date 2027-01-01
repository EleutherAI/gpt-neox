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

"""Mistral uses bias-free projections and an optional sliding attention window."""

from transformers import MistralConfig

from ..config import NeoXConfig, require
from ..weights import Head
from . import _rotary as rotary
from ._common import head_dim_neox_args

HF_CONFIG = MistralConfig
CAUSAL_LM = "MistralForCausalLM"
SEQ_CLS = "MistralForSequenceClassification"

HANDLED_ARGS = rotary.HANDLED_ARGS | {"rms_norm_epsilon", "sliding_window_width"}
HF_MAPPED_FIELDS = rotary.HF_MAPPED_FIELDS | {
    "head_dim",
    "rms_norm_eps",
    "sliding_window",
}
HF_INERT_FIELDS = {"use_cache": "a generation switch"}


def validate_config(cfg: NeoXConfig) -> None:
    rotary.check_config(cfg, HANDLED_ARGS, CAUSAL_LM)
    require(cfg, "use_bias_in_attn_linear", ["none"], CAUSAL_LM)
    require(cfg, "use_bias_in_mlp", [False], CAUSAL_LM)


def to_hf_config(cfg: NeoXConfig, vocab_size: int, head: Head):
    # HF includes the current token in the window size.
    width = cfg.get("sliding_window_width")
    return MistralConfig(
        **rotary.hf_args(cfg, vocab_size, head),
        head_dim=cfg.head_dim,
        rms_norm_eps=cfg.get("rms_norm_epsilon"),
        sliding_window=width + 1 if width is not None else None,
    )


def from_hf_config(hf_config) -> dict:
    window = hf_config.sliding_window
    return {
        **rotary.neox_args(hf_config),
        **head_dim_neox_args(hf_config),
        "norm": "rmsnorm",
        "rms_norm_epsilon": hf_config.rms_norm_eps,
        "use_bias_in_attn_linear": "none",
        "use_bias_in_mlp": False,
        "sliding_window_width": window - 1 if window is not None else None,
    }


weight_map = rotary.llama_weights
