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

"""Small config-mapping helpers that several specs use.

Each spec still writes out its own config mapping; these only hold the bits
that are easy to get wrong.
"""

from typing import Any, Dict, Optional

from ..config import NeoXConfig, UnsupportedConfigError

# NeoX gated activation -> HF hidden_act. HF applies hidden_act to gate_proj
# and multiplies by up_proj, which is NeoX's swiglu/geglu/reglu.
GATED_ACTIVATIONS = {"swiglu": "silu", "geglu": "gelu", "reglu": "relu"}

# HF's names for the tanh approximation of GELU. NeoX's "gelu" is the exact
# GELU, unless bias_gelu_fusion is on: its fused kernel is the tanh
# approximation (identical to gelu_fast, within rounding of the other two).
TANH_GELUS = ("gelu_fast", "gelu_pytorch_tanh", "gelu_new")

# RoPE scaling types NeoX implements (megatron/model/positional_embeddings.py)
NEOX_ROPE_TYPES = ("linear", "llama3")


def invert(mapping: Dict[str, str], value: str, what: str) -> str:
    """The key of `mapping` whose value is `value`, e.g. HF "silu" -> NeoX "swiglu"."""
    for k, v in mapping.items():
        if v == value:
            return k
    raise UnsupportedConfigError(
        f"{what} {value!r} has no NeoX equivalent (supported: {', '.join(mapping.values())})."
    )


def plain_mlp_activation_to_hf(
    cfg: NeoXConfig, activations: Dict[str, str], tanh_gelu: str
) -> str:
    """HF's name for the activation of NeoX's plain (ungated) MLP."""
    activation = cfg.get("activation")
    if activation == "gelu" and cfg.get("bias_gelu_fusion"):
        if not cfg.get("use_bias_in_mlp"):
            raise UnsupportedConfigError(
                "bias_gelu_fusion needs use_bias_in_mlp: NeoX can't run this config."
            )
        return tanh_gelu
    return activations[activation]


def plain_mlp_activation_from_hf(
    hf_act: str, activations: Dict[str, str], what: str
) -> Dict[str, Any]:
    """NeoX args for an HF plain-MLP activation, inverse of the function above."""
    if hf_act in TANH_GELUS:
        return {"activation": "gelu", "bias_gelu_fusion": True}
    activation = invert(activations, hf_act, what)
    if activation == "gelu":
        return {"activation": "gelu", "bias_gelu_fusion": False}
    return {"activation": activation}


def rope_scaling_from_hf(
    rope_scaling: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """HF rope_scaling -> NeoX rope_scaling (same format), or None for plain RoPE."""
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


def require_gated_mlp(cfg: NeoXConfig, target: str) -> None:
    """Reject configs whose gated MLP NeoX can't even build consistently."""
    linear1_out, linear2_in = cfg.mlp_sizes(gated=True)
    if linear1_out != 2 * linear2_in:
        raise UnsupportedConfigError(
            f"This config builds a gated MLP of mismatched widths "
            f"({linear1_out} vs 2 x {linear2_in}), which {target} can't hold."
        )


def gated_mlp_neox_args(hf_intermediate_size: int) -> Dict[str, Any]:
    """NeoX args that build a gated MLP whose branches are hf_intermediate_size wide.

    NeoX takes 2/3 of intermediate_size for the pair of gated branches, so 3x
    the HF width gives it back exactly; mlp_multiple_of 1 stops any rounding.
    """
    return {"intermediate_size": 3 * hf_intermediate_size, "mlp_multiple_of": 1}


def head_dim_neox_args(hf_config) -> Dict[str, Any]:
    """{"head_dim": ...} if the HF head width isn't hidden_size / heads, else {}.

    Writing head_dim only when needed keeps other configs valid on NeoX
    versions without the head_dim arg (EleutherAI/gpt-neox#1436).
    """
    head_dim = hf_config.head_dim
    if (
        head_dim is None
        or head_dim * hf_config.num_attention_heads == hf_config.hidden_size
    ):
        return {}
    return {"head_dim": head_dim}


def reject_decoupled_head_dim(cfg: NeoXConfig, target: str) -> None:
    """For HF classes without a head_dim field: they always use hidden_size / heads."""
    if cfg.decoupled_head_dim:
        raise UnsupportedConfigError(
            f"head_dim={cfg.head_dim} with {cfg.num_heads} heads doesn't match "
            f"hidden_size={cfg.hidden_size}; {target} always uses hidden_size / heads."
        )
