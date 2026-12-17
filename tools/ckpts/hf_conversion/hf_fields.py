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

"""The HF-side guard: every field of an imported config.json must be accounted for.

It mirrors the NeoX-side guard in config.py. Each spec classifies every field
its HF config class has (ArchSpec.hf_mapped_fields / hf_inert_fields /
hf_aliases), and the fields every HF config inherits from PretrainedConfig are
classified here. On import:

- a field the installed HF config class doesn't define at all (e.g. one
  written by a newer transformers, or by remote code) is an error, unless the
  caller lists it in ignore_hf_fields after checking it;
- a structural generic field away from its default is an error;
- an alias that disagrees with the field it duplicates is an error;
- a class field the spec doesn't classify is an error (a spec bug, caught by
  tests when transformers is upgraded).

The check runs on the raw config.json dict, not on the config object: HF
config constructors can silently overwrite fields (GPTNeoXConfig sets
rope_theta from rotary_emb_base), which hides what the file asked for.
"""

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


def check_hf_config(spec, raw: Dict[str, Any], ignore: Iterable[str] = ()) -> None:
    """Raise UnsupportedConfigError unless every field in `raw` is accounted for."""
    config_class = spec.hf_config_class
    defaults = class_defaults(config_class)
    ignore = set(ignore)
    target = f"{config_class.__name__} (transformers {transformers.__version__})"

    model_type = raw.get("model_type")
    if model_type and model_type != spec.hf_model_type:
        raise UnsupportedConfigError(
            f"config.json has model_type {model_type!r}, but the {spec.name} spec "
            f"converts {spec.hf_model_type!r} models."
        )

    unknown = sorted(set(raw) - set(defaults) - GENERIC_EXTRA_KWARGS - ignore)
    if unknown:
        raise UnsupportedConfigError(
            f"config.json sets {unknown}, which {target} doesn't define. The "
            "checkpoint may come from a newer transformers or from remote code, "
            "so the converter can't tell whether they change the model. If you've "
            "checked that they don't, pass --ignore-hf-fields " + " ".join(unknown)
        )

    unclassified = sorted(
        own_fields(config_class)
        - spec.hf_mapped_fields
        - set(spec.hf_inert_fields)
        - set(spec.hf_aliases)
    )
    if unclassified:
        raise UnsupportedConfigError(
            f"archs/{spec.name}.py doesn't classify {target}'s fields {unclassified}. "
            "Add each to hf_mapped_fields or hf_inert_fields."
        )

    for key, default in GENERIC_REQUIRED_DEFAULTS.items():
        if key in raw and key not in ignore and raw[key] not in (default, None):
            raise UnsupportedConfigError(
                f"config.json sets {key}={raw[key]!r}; only plain decoders "
                f"({key}={default!r}) can be converted."
            )

    for alias, field in spec.hf_aliases.items():
        if alias in raw and alias not in ignore:
            effective = raw.get(field, defaults.get(field))
            if raw[alias] != effective:
                raise UnsupportedConfigError(
                    f"config.json sets {alias}={raw[alias]!r} but {field}={effective!r}. "
                    f"{target} computes with {field} and overwrites {alias}, so this "
                    "checkpoint was probably saved by a transformers version that "
                    f"reads {alias} instead."
                )
