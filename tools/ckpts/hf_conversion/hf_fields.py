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

"""Validate raw config.json fields before a Transformers constructor can overwrite them."""

from typing import Any, Dict, Iterable

import transformers
from transformers import PretrainedConfig

from .config import UnsupportedConfigError

GENERIC_FIELDS = frozenset(PretrainedConfig().to_dict())

# Generic fields that change a model's structure. These converters only handle
# plain decoders, so they must keep their defaults.
GENERIC_REQUIRED_DEFAULTS = {
    "is_encoder_decoder": False,
    "add_cross_attention": False,
    "cross_attention_hidden_size": None,
    "tie_encoder_decoder": False,
    "pruned_heads": {},
}

# Generic fields the converters read
GENERIC_MAPPED = frozenset({"tie_word_embeddings"})

# Everything else generic is generation defaults, output switches, token ids
# (the tokenizer owns those), labels (checked separately for reward heads),
# bookkeeping (architectures, model_type, transformers_version, torch_dtype)
# or chunk_size_feed_forward, which computes the same thing in chunks.
GENERIC_INERT = GENERIC_FIELDS - set(GENERIC_REQUIRED_DEFAULTS) - GENERIC_MAPPED

# Accepted by every config's constructor but not written back by to_dict(),
# or added by transformers' own loader (_commit_hash)
GENERIC_EXTRA_KWARGS = frozenset({"num_labels", "_commit_hash"})


def class_defaults(config_class) -> Dict[str, Any]:
    return config_class().to_dict()


def own_fields(config_class) -> frozenset:
    """Fields a config class adds on top of PretrainedConfig."""
    return frozenset(class_defaults(config_class)) - GENERIC_FIELDS


def check_hf_config(family, raw: Dict[str, Any], ignore: Iterable[str] = ()) -> None:
    """Raise UnsupportedConfigError unless every field in `raw` is accounted for."""
    config_class = family.HF_CONFIG
    defaults = class_defaults(config_class)
    ignore = set(ignore)
    target = f"{config_class.__name__} (transformers {transformers.__version__})"

    model_type = raw.get("model_type")
    if model_type and model_type != config_class.model_type:
        raise UnsupportedConfigError(
            f"config.json has model_type {model_type!r}, but {config_class.__name__} "
            f"converts {config_class.model_type!r} models."
        )

    unknown = set(raw) - set(defaults) - GENERIC_EXTRA_KWARGS - ignore
    for key, default in getattr(family, "HF_LEGACY_DEFAULTS", {}).items():
        # JSON booleans and integers compare equal in Python (False == 0).
        if key in unknown and type(raw[key]) is type(default) and raw[key] == default:
            unknown.remove(key)
    if unknown:
        fields = sorted(unknown)
        raise UnsupportedConfigError(
            f"config.json sets {fields}, which {target} doesn't define. The "
            "checkpoint may come from a newer transformers or from remote code, "
            "so the converter can't tell whether they change the model. If you've "
            "checked that they don't, pass --ignore-hf-fields " + " ".join(fields)
        )

    aliases = getattr(family, "HF_ALIASES", {})
    unclassified = sorted(
        own_fields(config_class)
        - family.HF_MAPPED_FIELDS
        - set(family.HF_INERT_FIELDS)
        - set(aliases)
    )
    if unclassified:
        raise UnsupportedConfigError(
            f"archs/{config_class.model_type}.py doesn't classify {target}'s fields {unclassified}. "
            "Add each to HF_MAPPED_FIELDS or HF_INERT_FIELDS."
        )

    for key, default in GENERIC_REQUIRED_DEFAULTS.items():
        if key in raw and key not in ignore and raw[key] not in (default, None):
            raise UnsupportedConfigError(
                f"config.json sets {key}={raw[key]!r}; only plain decoders "
                f"({key}={default!r}) can be converted."
            )

    for alias, field in aliases.items():
        if alias in raw and alias not in ignore:
            effective = raw.get(field, defaults.get(field))
            if raw[alias] != effective:
                raise UnsupportedConfigError(
                    f"config.json sets {alias}={raw[alias]!r} but {field}={effective!r}. "
                    f"{target} computes with {field} and overwrites {alias}, so this "
                    "checkpoint was probably saved by a transformers version that "
                    f"reads {alias} instead."
                )
