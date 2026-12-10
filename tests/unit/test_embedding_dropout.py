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

from copy import deepcopy

import pytest

from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG


@pytest.mark.cpu
@pytest.mark.parametrize(
    "dropout, expected",
    [
        ({"hidden_dropout": 0.1}, 0.1),
        ({"hidden_dropout": 0.1, "embedding_dropout": 0.0}, 0.0),
        ({"hidden_dropout": 0.0, "embedding_dropout": 0.2}, 0.2),
    ],
    ids=["unset", "phi-2", "embedding-only"],
)
def test_embedding_dropout_defaults_to_hidden_dropout(dropout, expected):
    config = deepcopy(BASE_CONFIG)
    config.update(global_num_gpus=1, **dropout)
    args = NeoXArgs.from_dict(config)
    assert args.embedding_dropout == expected
    assert args.hidden_dropout == dropout["hidden_dropout"]
