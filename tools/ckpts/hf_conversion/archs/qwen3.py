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

"""Qwen3 applies per-head RMSNorm to queries and keys before RoPE."""

from transformers import Qwen3Config

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..weights import Head
from . import _rotary as rotary
from ._common import head_dim_neox_args, rope_scaling_from_hf

HF_CONFIG = Qwen3Config
CAUSAL_LM = "Qwen3ForCausalLM"
SEQ_CLS = "Qwen3ForSequenceClassification"

HANDLED_ARGS = rotary.HANDLED_ARGS | {
    "rms_norm_epsilon",
    "qk_norm",
    "qk_norm_type",
    "qk_norm_separate",
    "rope_scaling",
    "use_qk_norm",
}
HF_MAPPED_FIELDS = rotary.HF_MAPPED_FIELDS | {
    "head_dim",
    "rms_norm_eps",
    "rope_scaling",
    "attention_bias",
    "use_sliding_window",
}
HF_INERT_FIELDS = {
    "use_cache": "a generation switch",
    "sliding_window": "only read when use_sliding_window is true",
    "max_window_layers": "only read when use_sliding_window is true",
}


def validate_config(cfg: NeoXConfig) -> None:
    rotary.check_config(cfg, HANDLED_ARGS, CAUSAL_LM)
    require(cfg, "use_bias_in_attn_linear", ["all", "none", "qkv"], CAUSAL_LM)
    require(cfg, "use_bias_in_mlp", [False], CAUSAL_LM)
    require(cfg, "use_qk_norm", [True], CAUSAL_LM)
    require(cfg, "qk_norm_type", ["per_head"], CAUSAL_LM)
    qk_norm = cfg.get("qk_norm") or cfg.get("norm")
    if qk_norm not in ("rmsnorm", "te_rmsnorm"):
        raise UnsupportedConfigError(
            f"Qwen3's QK-norm is an RMSNorm with weights; qk_norm={qk_norm!r} isn't."
        )


def to_hf_config(cfg: NeoXConfig, vocab_size: int, head: Head):
    return Qwen3Config(
        **rotary.hf_args(cfg, vocab_size, head),
        head_dim=cfg.head_dim,
        rms_norm_eps=cfg.get("rms_norm_epsilon"),
        rope_scaling=cfg.get("rope_scaling"),
        attention_bias=cfg.attention_bias != "none",
        use_sliding_window=False,
    )


def from_hf_config(hf_config) -> dict:
    if hf_config.use_sliding_window:
        raise UnsupportedConfigError(
            "use_sliding_window=True: Qwen3 windows only the layers from "
            "max_window_layers on, which NeoX's sliding_window_width can't express."
        )
    return {
        **rotary.neox_args(hf_config),
        **head_dim_neox_args(hf_config),
        "norm": "rmsnorm",
        "rms_norm_epsilon": hf_config.rms_norm_eps,
        "rope_scaling": rope_scaling_from_hf(hf_config.rope_scaling),
        "use_bias_in_attn_linear": "all" if hf_config.attention_bias else "none",
        "use_bias_in_mlp": False,
        "use_qk_norm": True,
        "qk_norm": "rmsnorm",
        "qk_norm_type": "per_head",
        # HF keeps separate Q and K weights; NeoX's shared norm would tie them
        "qk_norm_separate": True,
    }


weight_map = rotary.llama_weights
