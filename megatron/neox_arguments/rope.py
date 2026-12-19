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

import math

from megatron.utils import expand_attention_types


def _validate_rope_variants(variants):
    if not isinstance(variants, dict):
        raise ValueError("rope_variants must be a dictionary of named overrides")
    for name, overrides in variants.items():
        if not isinstance(name, str) or not name or name in ("default", "nope"):
            raise ValueError(f"Invalid or reserved rope_variants name {name!r}")
        if not isinstance(overrides, dict) or overrides.keys() - {"base", "pct"}:
            raise ValueError(f"rope_variants[{name!r}] accepts only 'base' and 'pct'")
        for field, value in overrides.items():
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(
                    f"rope_variants[{name!r}].{field} must be a positive finite number"
                )
            if field == "pct" and value > 1:
                raise ValueError(f"rope_variants[{name!r}].pct must be at most 1")


def _validate_rope_pattern(config, num_layers):
    if not isinstance(config, list):
        raise ValueError("rope_config must be a list")
    if all(isinstance(item, str) for item in config):
        return
    for item in config:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("rope_config expects [pattern, repeat] pairs")
        pattern, repeat = item
        if (
            not isinstance(pattern, list)
            or not pattern
            or not all(isinstance(name, str) for name in pattern)
        ):
            raise ValueError("rope_config patterns must be nonempty lists of names")
        if repeat == "all":
            if len(config) != 1 or num_layers % len(pattern):
                raise ValueError(
                    "rope_config with 'all' requires a single pattern whose length divides num_layers"
                )
        elif type(repeat) is not int or repeat < 0:
            raise ValueError(
                "rope_config repeat must be a nonnegative integer or 'all'"
            )


def expand_rope_config(rope_config, rope_variants, num_layers, pos_emb):
    """Validate variant definitions and expand the layer pattern once at startup."""
    if rope_variants is not None:
        _validate_rope_variants(rope_variants)
    if rope_config is None:
        return ["default"] * num_layers if pos_emb == "rotary" else None
    if pos_emb != "rotary":
        raise ValueError("rope_config requires pos_emb: rotary")
    _validate_rope_pattern(rope_config, num_layers)
    names = expand_attention_types(rope_config, num_layers)
    if len(names) != num_layers:
        raise ValueError(
            f"rope_config expands to {len(names)} entries, expected num_layers ({num_layers})"
        )
    unknown = set(names).difference(("default", "nope"), rope_variants or {})
    if unknown:
        raise ValueError(f"Unknown rope_config variants: {sorted(unknown)}")
    return names


def resolve_rope_variant(name, variants, base, pct):
    """Return the effective (base, pct) for a variant, or None for a NoPE layer."""
    if name == "nope":
        return None
    if name == "default":
        return base, pct
    overrides = variants[name]
    return overrides.get("base", base), overrides.get("pct", pct)
