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

from .config import NeoXConfig, UnsupportedConfigError
from .convert import (
    UnmappedWeightsError,
    export_to_hf,
    hf_to_neox_modules,
    import_from_hf,
    neox_to_hf_state_dict,
)
from .spec import ArchSpec, Head, available_specs, get_spec, register

__all__ = [
    "ArchSpec",
    "Head",
    "NeoXConfig",
    "UnmappedWeightsError",
    "UnsupportedConfigError",
    "available_specs",
    "export_to_hf",
    "get_spec",
    "hf_to_neox_modules",
    "import_from_hf",
    "neox_to_hf_state_dict",
    "register",
]
