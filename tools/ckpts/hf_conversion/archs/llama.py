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
from ..weights import Head
from . import _rotary as rotary
from ._common import head_dim_neox_args, rope_scaling_from_hf

HF_CONFIG = LlamaConfig
CAUSAL_LM = "LlamaForCausalLM"
SEQ_CLS = "LlamaForSequenceClassification"

HANDLED_ARGS = rotary.HANDLED_ARGS | {"rms_norm_epsilon", "rope_scaling"}
HF_MAPPED_FIELDS = rotary.HF_MAPPED_FIELDS | {
    "head_dim",
    "rms_norm_eps",
    "rope_scaling",
    "attention_bias",
    "mlp_bias",
}
HF_INERT_FIELDS = {
    "use_cache": "a generation switch",
    "pretraining_tp": "splits the same matmuls into slices; same result",
}


def validate_config(cfg: NeoXConfig) -> None:
    rotary.check_config(cfg, HANDLED_ARGS, CAUSAL_LM)
    require(cfg, "use_bias_in_attn_linear", ["all", "none", "qkv"], CAUSAL_LM)


def to_hf_config(cfg: NeoXConfig, vocab_size: int, head: Head):
    return LlamaConfig(
        **rotary.hf_args(cfg, vocab_size, head),
        head_dim=cfg.head_dim,
        rms_norm_eps=cfg.get("rms_norm_epsilon"),
        rope_scaling=cfg.get("rope_scaling"),
        attention_bias=cfg.attention_bias != "none",
        mlp_bias=bool(cfg.get("use_bias_in_mlp")),
    )


def from_hf_config(hf_config) -> dict:
    return {
        **rotary.neox_args(hf_config),
        **head_dim_neox_args(hf_config),
        "norm": "rmsnorm",
        "rms_norm_epsilon": hf_config.rms_norm_eps,
        "rope_scaling": rope_scaling_from_hf(hf_config.rope_scaling),
        "use_bias_in_attn_linear": "all" if hf_config.attention_bias else "none",
        "use_bias_in_mlp": bool(hf_config.mlp_bias),
    }


weight_map = rotary.llama_weights
