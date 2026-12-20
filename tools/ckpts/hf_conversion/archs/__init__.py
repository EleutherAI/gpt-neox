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

"""Look up a conversion module by its CLI name or Hugging Face model class."""

from types import ModuleType

from ..config import UnsupportedConfigError
from ..weights import Head
from . import gpt_bigcode, gpt_neox, granite, llama, mistral, olmo, qwen2, qwen3

FAMILIES = {
    "gpt_bigcode": gpt_bigcode,
    "granite": granite,
    "llama": llama,
    "mistral": mistral,
    "neox": gpt_neox,
    "olmo": olmo,
    "qwen2": qwen2,
    "qwen3": qwen3,
}

# Imports can name either HF head in config.json's architectures list.
_BY_NAME = FAMILIES.copy()
for family in FAMILIES.values():
    for hf_name in (family.CAUSAL_LM, family.SEQ_CLS):
        if hf_name is not None:
            if hf_name in _BY_NAME:
                raise ValueError(f"Duplicate architecture name: {hf_name}")
            _BY_NAME[hf_name] = family


def get_family(name: str) -> ModuleType:
    if name not in _BY_NAME:
        raise KeyError(
            f"No converter for '{name}'. Known: {', '.join(sorted(FAMILIES))}"
        )
    return _BY_NAME[name]


def family_for_hf_config(hf_config) -> ModuleType:
    for name in hf_config.architectures or ():
        if name in _BY_NAME:
            return _BY_NAME[name]
    raise KeyError(
        f"No converter for HF architectures {hf_config.architectures} "
        f"(model_type '{hf_config.model_type}')."
    )


def hf_class_name(family: ModuleType, head: Head) -> str:
    if head == Head.SEQ_CLS:
        if family.SEQ_CLS is None:
            raise UnsupportedConfigError(
                f"{family.HF_CONFIG.model_type} has no sequence-classification export"
            )
        return family.SEQ_CLS
    return family.CAUSAL_LM
