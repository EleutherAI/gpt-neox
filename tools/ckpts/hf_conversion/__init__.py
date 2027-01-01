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

"""NeoX <-> Hugging Face checkpoint conversion, one module per HF model family.

See README.md in this folder for the design and how to add an architecture.
"""

from .archs import FAMILIES, get_family
from .config import NeoXConfig, UnsupportedConfigError
from .convert import (
    UnmappedWeightsError,
    export_to_hf,
    hf_to_neox_modules,
    import_from_hf,
    neox_to_hf_state_dict,
)
from .weights import Head

__all__ = [
    "FAMILIES",
    "Head",
    "NeoXConfig",
    "UnmappedWeightsError",
    "UnsupportedConfigError",
    "export_to_hf",
    "get_family",
    "hf_to_neox_modules",
    "import_from_hf",
    "neox_to_hf_state_dict",
]
