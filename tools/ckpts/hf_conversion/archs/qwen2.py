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
from ..weights import Head
from . import _layout as layout
from . import _rotary as rotary
from ._common import reject_decoupled_head_dim, rope_scaling_from_hf

HF_CONFIG = Qwen2Config
CAUSAL_LM = "Qwen2ForCausalLM"
SEQ_CLS = "Qwen2ForSequenceClassification"

HANDLED_ARGS = rotary.HANDLED_ARGS | {"rms_norm_epsilon", "rope_scaling"}
HF_MAPPED_FIELDS = rotary.HF_MAPPED_FIELDS | {
    "rms_norm_eps",
    "rope_scaling",
    "use_sliding_window",
}
HF_INERT_FIELDS = {
    "use_cache": "a generation switch",
    "sliding_window": "only read when use_sliding_window is true",
    "max_window_layers": "only read when use_sliding_window is true",
}
HF_LEGACY_DEFAULTS = {"use_mrope": False}


def validate_config(cfg: NeoXConfig) -> None:
    rotary.check_config(cfg, HANDLED_ARGS, CAUSAL_LM)
    require(cfg, "use_bias_in_attn_linear", ["qkv", "none"], CAUSAL_LM)
    require(cfg, "use_bias_in_mlp", [False], CAUSAL_LM)
    reject_decoupled_head_dim(cfg, CAUSAL_LM)


def to_hf_config(cfg: NeoXConfig, vocab_size: int, head: Head):
    return Qwen2Config(
        **rotary.hf_args(cfg, vocab_size, head),
        rms_norm_eps=cfg.get("rms_norm_epsilon"),
        rope_scaling=cfg.get("rope_scaling"),
        use_sliding_window=False,
    )


def from_hf_config(hf_config) -> dict:
    if hf_config.use_sliding_window:
        raise UnsupportedConfigError(
            "use_sliding_window=True: Qwen2 windows only the layers from "
            "max_window_layers on, which NeoX's sliding_window_width can't express."
        )
    return {
        **rotary.neox_args(hf_config),
        "norm": "rmsnorm",
        "rms_norm_epsilon": hf_config.rms_norm_eps,
        "rope_scaling": rope_scaling_from_hf(hf_config.rope_scaling),
        "use_bias_in_attn_linear": "qkv",
        "use_bias_in_mlp": False,
    }


def weight_map(cfg: NeoXConfig, head: Head):
    if cfg.attention_bias == "qkv":
        biases = [layout.qkv(cfg, *rotary.QKV_BIAS)]
    else:
        biases = layout.qkv_bias_zeros(
            cfg, *rotary.QKV_BIAS, "use_bias_in_attn_linear is 'none'"
        )
    return rotary.llama_weights(cfg, head, attention_biases=biases)
