# Copyright (c) 2025, EleutherAI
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

from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG


def test_main_constructor():
    input_args = [
        "train.py",
        "tests/config/test_setup.yml",
        "configs/cpu_mock_config.yml",
    ]
    neox_args = NeoXArgs.consume_deepy_args(input_args)
    deepspeed_main_args = neox_args.get_deepspeed_main_args()
    neox_args = NeoXArgs.consume_neox_args(input_args=deepspeed_main_args)
    neox_args.configure_distributed_args()


def test_constructor_from_ymls():
    neox_args = NeoXArgs.from_ymls(
        ["tests/config/test_setup.yml", "configs/cpu_mock_config.yml"]
    )
    neox_args.configure_distributed_args()


def test_constructor_from_dict():
    config = BASE_CONFIG.copy()
    config["global_num_gpus"] = 1
    NeoXArgs.from_dict(config)
