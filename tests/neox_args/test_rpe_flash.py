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

"""
Relative position bias is only applied by standard attention, so a
configuration that combines it with flash attention is rejected.
"""

from copy import deepcopy

import pytest

from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG

pytestmark = pytest.mark.cpu


@pytest.fixture(autouse=True)
def flash_attn_version(monkeypatch):
    # Validation reads the installed flash-attn version for flash layers. Pin it
    # so these tests do not depend on flash-attn being installed.
    monkeypatch.setattr(
        "megatron.neox_arguments.arguments.version", lambda package: "2.6.3"
    )


def _args(**config):
    full = deepcopy(BASE_CONFIG)
    full.update(global_num_gpus=1, user_script="train.py")
    full.update(config)
    return NeoXArgs.from_dict(full)


@pytest.mark.parametrize(
    "attention_config",
    [
        [[["flash"], "all"]],
        [[["global", "flash"], "all"]],
    ],
)
def test_rpe_with_flash_attention_is_rejected(attention_config):
    with pytest.raises(ValueError, match="rpe"):
        _args(pos_emb="rpe", attention_config=attention_config)


def test_rpe_with_global_attention_is_accepted():
    args = _args(pos_emb="rpe", attention_config=[[["global"], "all"]])
    assert args.pos_emb == "rpe"


def test_rotary_with_flash_attention_is_accepted():
    args = _args(pos_emb="rotary", attention_config=[[["flash"], "all"]])
    assert args.pos_emb == "rotary"
