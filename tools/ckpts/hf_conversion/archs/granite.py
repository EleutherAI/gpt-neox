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
from ..weights import Head
from . import _rotary as rotary
from ._common import reject_decoupled_head_dim, rope_scaling_from_hf

HF_CONFIG = GraniteConfig
CAUSAL_LM = "GraniteForCausalLM"
SEQ_CLS = None

HANDLED_ARGS = rotary.HANDLED_ARGS | {
    "rms_norm_epsilon",
    "embedding_multiplier_dtype_rounding",
    "rope_scaling",
    "embedding_multiplier",
    "attention_softmax_scale",
    "residual_branch_multiplier",
    "output_logit_scale",
}
HF_MAPPED_FIELDS = rotary.HF_MAPPED_FIELDS | {
    "rms_norm_eps",
    "rope_scaling",
    "attention_bias",
    "mlp_bias",
    "embedding_multiplier",
    "attention_multiplier",
    "residual_multiplier",
    "logits_scaling",
}
HF_INERT_FIELDS = {"use_cache": "a generation switch"}


def validate_config(cfg: NeoXConfig) -> None:
    rotary.check_config(cfg, HANDLED_ARGS, CAUSAL_LM)
    require(cfg, "use_bias_in_attn_linear", ["all", "none", "qkv"], CAUSAL_LM)
    # HF Granite multiplies by the Python float, without rounding it first
    require(cfg, "embedding_multiplier_dtype_rounding", [False], CAUSAL_LM)
    if float(cfg.get("output_logit_scale")) <= 0:
        raise UnsupportedConfigError("output_logit_scale must be positive.")
    reject_decoupled_head_dim(cfg, CAUSAL_LM)


def to_hf_config(cfg: NeoXConfig, vocab_size: int, head: Head):
    scale = cfg.get("attention_softmax_scale")
    return GraniteConfig(
        **rotary.hf_args(cfg, vocab_size),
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


def from_hf_config(hf_config) -> dict:
    args = {
        **rotary.neox_args(hf_config),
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


weight_map = rotary.llama_weights
