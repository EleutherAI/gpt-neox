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

"""Config conversions for activations, RoPE and attention head widths."""

from typing import Any, Dict, Optional

from ..config import NeoXConfig, UnsupportedConfigError

PLAIN_ACTIVATIONS = {"gelu": "gelu", "relu": "relu", "silu": "silu"}

# HF's names for the tanh approximation of GELU. NeoX's "gelu" is the exact
# GELU, unless bias_gelu_fusion is on: its fused kernel is the tanh
# approximation (identical to gelu_fast, within rounding of the other two).
TANH_GELUS = ("gelu_fast", "gelu_pytorch_tanh", "gelu_new")

# RoPE scaling types NeoX implements (megatron/model/positional_embeddings.py)
NEOX_ROPE_TYPES = ("linear", "llama3")


def invert(mapping: Dict[str, str], value: str, what: str) -> str:
    """Look up the NeoX name for an HF activation."""
    for k, v in mapping.items():
        if v == value:
            return k
    raise UnsupportedConfigError(
        f"{what} {value!r} has no NeoX equivalent (supported: {', '.join(mapping.values())})."
    )


def plain_mlp_activation_to_hf(cfg: NeoXConfig, tanh_gelu: str) -> str:
    """Select the HF activation that matches NeoX's GELU implementation."""
    activation = cfg.get("activation")
    if activation == "gelu" and cfg.get("bias_gelu_fusion"):
        if not cfg.get("use_bias_in_mlp"):
            raise UnsupportedConfigError(
                "bias_gelu_fusion needs use_bias_in_mlp: NeoX can't run this config."
            )
        return tanh_gelu
    return PLAIN_ACTIVATIONS[activation]


def plain_mlp_activation_from_hf(hf_act: str, what: str) -> Dict[str, Any]:
    """Map an HF activation to NeoX, including its GELU fusion setting."""
    if hf_act in TANH_GELUS:
        return {"activation": "gelu", "bias_gelu_fusion": True}
    activation = invert(PLAIN_ACTIVATIONS, hf_act, what)
    if activation == "gelu":
        return {"activation": "gelu", "bias_gelu_fusion": False}
    return {"activation": activation}


def rope_scaling_from_hf(
    rope_scaling: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Return supported scaling settings or None for unscaled RoPE."""
    if not rope_scaling:
        return None
    rope_type = rope_scaling.get("rope_type", rope_scaling.get("type"))
    if rope_type == "default":
        return None
    if rope_type not in NEOX_ROPE_TYPES:
        raise UnsupportedConfigError(
            f"rope_scaling type {rope_type!r} isn't implemented in NeoX "
            f"(supported: {', '.join(NEOX_ROPE_TYPES)})."
        )
    return dict(rope_scaling)


def head_dim_neox_args(hf_config) -> Dict[str, Any]:
    """Write an explicit head width only when it differs from hidden_size / heads."""
    head_dim = hf_config.head_dim
    if (
        head_dim is None
        or head_dim * hf_config.num_attention_heads == hf_config.hidden_size
    ):
        return {}
    return {"head_dim": head_dim}


def reject_decoupled_head_dim(cfg: NeoXConfig, target: str) -> None:
    """Require the head width that HF derives from hidden_size / heads."""
    if cfg.decoupled_head_dim:
        raise UnsupportedConfigError(
            f"head_dim={cfg.head_dim} with {cfg.num_heads} heads doesn't match "
            f"hidden_size={cfg.hidden_size}; {target} always uses hidden_size / heads."
        )
