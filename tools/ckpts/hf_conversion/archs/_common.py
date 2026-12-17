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

"""Small helpers shared by several architecture specs."""

from typing import Any, Dict, Optional

from ..config import UnsupportedConfigError

# RoPE scaling types NeoX implements (megatron/model/positional_embeddings.py)
NEOX_ROPE_TYPES = ("linear", "llama3")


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


def invert(mapping: Dict[str, str], value: str, what: str) -> str:
    for k, v in mapping.items():
        if v == value:
            return k
    raise UnsupportedConfigError(
        f"{what} {value!r} has no NeoX equivalent (supported: {', '.join(mapping.values())})."
    )


class QwenSlidingWindowOff:
    """Qwen2/Qwen3 config fields for a sliding window NeoX can't express.

    Qwen windows only the layers from max_window_layers on, and only when
    use_sliding_window is true. Import requires it to be false; export writes false.
    """

    extra_hf_mapped = frozenset({"use_sliding_window"})
    hf_inert_fields = {
        "use_cache": "a generation switch",
        "sliding_window": "only read when use_sliding_window is true",
        "max_window_layers": "only read when use_sliding_window is true",
    }

    def extra_hf_config_args(self, cfg):
        return {"use_sliding_window": False}

    def check_hf_values(self, hf_config):
        if hf_config.use_sliding_window:
            raise UnsupportedConfigError(
                "use_sliding_window=True: Qwen windows only the layers from "
                "max_window_layers on, which NeoX's sliding_window_width can't express."
            )
