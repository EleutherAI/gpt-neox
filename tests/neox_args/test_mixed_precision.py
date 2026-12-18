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
import torch
from deepspeed.runtime.config import get_dynamic_loss_scale_args, get_loss_scale
from deepspeed.runtime.fp16.loss_scaler import CreateLossScaler

from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG, get_configs_with_path

pytestmark = pytest.mark.cpu


def load_args(**overrides):
    config = deepcopy(BASE_CONFIG)
    config.update(precision=None, global_num_gpus=1, user_script="train.py")
    config.update(overrides)
    return NeoXArgs.from_dict(config)


@pytest.mark.parametrize(
    "config, mode, section, overrides",
    [
        ({"precision": "FP16"}, "fp16", "fp16", {}),
        (
            {"fp16": {"enabled": True, "loss_scale": 128}},
            "fp16",
            "fp16",
            {"loss_scale": 128},
        ),
        ({"precision": "BFLOAT16"}, "bfloat16", "bf16", {}),
        (
            {"bf16": {"enabled": True, "immediate_grad_update": True}},
            "bfloat16",
            "bf16",
            {"immediate_grad_update": True},
        ),
    ],
)
def test_emitted_precision(config, mode, section, overrides):
    args = load_args(**config)
    expected = (
        {
            "enabled": True,
            "auto_cast": False,
            "loss_scale": 0,
            "initial_scale_power": 16,
            "loss_scale_window": 1000,
            "hysteresis": 2,
            "consecutive_hysteresis": False,
            "min_loss_scale": 1,
            "fp16_master_weights_and_grads": False,
        }
        if section == "fp16"
        else {"enabled": True, "immediate_grad_update": False}
    )
    assert args.precision == mode
    assert getattr(args, section) == {"enabled": True, **overrides}
    emitted = args.deepspeed_config
    assert emitted[section] == {**expected, **overrides}
    assert {"fp16", "bf16"}.intersection(emitted) == {section}


@pytest.mark.parametrize(
    "section, mode", [("fp16", "fp16"), ("bf16", "bfloat16"), ("bfloat16", "bfloat16")]
)
def test_extra_precision_round_trips_to_workers(section, mode):
    options = (
        {"loss_scale": 128} if section == "fp16" else {"immediate_grad_update": True}
    )
    extra = {
        section: {"enabled": True, **options},
        "zero_allow_untested_optimizer": True,
    }
    original = deepcopy(extra)
    args = load_args(deepspeed_extra_args=extra)
    worker = NeoXArgs.consume_neox_args(input_args=args.get_deepspeed_main_args())

    key = "fp16" if section == "fp16" else "bf16"
    for loaded in (args, worker):
        assert loaded.precision == mode
        assert getattr(loaded, key) == {"enabled": True, **options}
        emitted = loaded.deepspeed_config
        assert all(emitted[key][name] == value for name, value in options.items())
        assert emitted["zero_allow_untested_optimizer"] is True
        assert "bfloat16" not in emitted
    assert worker.deepspeed_config == args.deepspeed_config
    assert extra == original


@pytest.mark.parametrize(
    "config, error, message",
    [
        (
            {
                "fp16": {"loss_scale": 128},
                "deepspeed_extra_args": {"fp16": {"initial_scale_power": 12}},
            },
            ValueError,
            "fp16 is already specified",
        ),
        (
            {
                "bf16": {"enabled": True},
                "deepspeed_extra_args": {"bfloat16": {"enabled": True}},
            },
            ValueError,
            "Specify BF16 options only once",
        ),
        (
            {"precision": "fp16", "deepspeed_extra_args": {"bf16": {"enabled": True}}},
            ValueError,
            "bf16.enabled conflicts",
        ),
        (
            {"fp16": {"enabled": True}, "bf16": {"enabled": True}},
            ValueError,
            "conflicts",
        ),
        ({"fp16": {"type": "bfloat16"}}, ValueError, "fp16.type"),
        ({"deepspeed_extra_args": {"fp16": {"fp16": True}}}, ValueError, "fp16.fp16"),
        (
            {"deepspeed_extra_args": {"bf16": {"loss_scale": 128}}},
            ValueError,
            "bf16.loss_scale",
        ),
        ({"fp16": {"unknown": 1}}, ValueError, "fp16.unknown"),
        (
            {"deepspeed_extra_args": {"bf16": {"enabled": "false"}}},
            TypeError,
            "bf16.enabled",
        ),
        ({"precision": "bf16"}, ValueError, "Unsupported precision"),
    ],
)
def test_invalid_precision_rejected(config, error, message):
    with pytest.raises(error, match=message):
        load_args(**config)


def test_validate_effective_precision_before_emitting():
    args = load_args(precision="fp32")
    args.deepspeed_extra_args = {"bf16": {"loss_scale": 128}}
    with pytest.raises(ValueError, match="bf16.loss_scale"):
        _ = args.deepspeed_config


@pytest.mark.parametrize(
    "options, initial_scale, hysteresis",
    [({}, 2**16, 2), ({"initial_scale_power": 32, "hysteresis": 1}, 2**32, 1)],
)
def test_zero_dynamic_loss_scaler(options, initial_scale, hysteresis):
    args = load_args(precision="fp16", fp16=options, zero_optimization={"stage": 1})
    config = args.deepspeed_config
    scale = get_loss_scale(config)
    scaler = CreateLossScaler(
        torch.float16, scale, scale == 0, get_dynamic_loss_scale_args(config)
    )
    assert scaler.cur_scale == initial_scale
    assert scaler.delayed_shift == hysteresis


def test_pythia_1b_uses_bfloat16():
    args = NeoXArgs.from_ymls(
        get_configs_with_path(["pythia/1B.yml", "cpu_mock_config.yml"])
    )
    assert args.params_dtype == torch.bfloat16
    assert args.deepspeed_config["bf16"]["enabled"] is True
    assert "fp16" not in args.deepspeed_config
