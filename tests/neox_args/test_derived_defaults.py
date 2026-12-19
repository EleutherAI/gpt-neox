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
Worker overrides must give the same derived defaults as applying those values
before launch, while explicit settings keep their values.
"""

from copy import deepcopy

import pytest

from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG

pytestmark = pytest.mark.cpu

PROMPTS = "prompts.txt"


def before_launch(config, overrides=None):
    full = deepcopy(BASE_CONFIG)
    full.update(global_num_gpus=1, user_script="train.py")
    full.update(config)
    full.update(overrides or {})
    return NeoXArgs.from_dict(full)


def on_worker(config, overrides=None):
    launcher = before_launch(config)
    return NeoXArgs.consume_neox_args(
        input_args=launcher.get_deepspeed_main_args(),
        overwrite_values=deepcopy(overrides),
    )


@pytest.mark.parametrize(
    "config, overrides, key, expected",
    [
        # derived defaults follow the worker's overrides
        ({}, {"num_layers": 3}, "attention_config", ["global"] * 3),
        ({"pos_emb": "rotary"}, {"num_layers": 3}, "rope_config", ["default"] * 3),
        ({}, {"sample_input_file": PROMPTS}, "text_gen_type", "input-file"),
        # explicit settings keep their values
        (
            {"text_gen_type": "unconditional"},
            {"sample_input_file": PROMPTS},
            "text_gen_type",
            "unconditional",
        ),
    ],
)
def test_worker_matches_before_launch(config, overrides, key, expected):
    assert getattr(on_worker(config, overrides), key) == expected
    assert getattr(before_launch(config, overrides), key) == expected
