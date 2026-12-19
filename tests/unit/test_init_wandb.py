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

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from megatron import utils as megatron_utils


class DummyUsageError(Exception):
    pass


def _make_neox_args():
    neox_args = SimpleNamespace(
        use_wandb=True,
        wandb_init_all_ranks=True,
        wandb_project="test-project",
        wandb_group="test-group",
        wandb_run_name="test-run",
        wandb_team="test-team",
        all_config={"lr": 1e-4},
    )
    neox_args.update_value = lambda k, v: setattr(neox_args, k, v)
    return neox_args


@pytest.mark.cpu
def test_init_wandb_skips_config_update_on_usage_error(monkeypatch):
    neox_args = _make_neox_args()
    fake_wandb = SimpleNamespace(
        UsageError=DummyUsageError,
        init=MagicMock(side_effect=DummyUsageError("wandb not logged in")),
        config=SimpleNamespace(update=MagicMock()),
    )
    monkeypatch.setattr(megatron_utils, "wandb", fake_wandb, raising=False)

    megatron_utils.init_wandb(neox_args)

    assert neox_args.use_wandb is False
    fake_wandb.init.assert_called_once()
    fake_wandb.config.update.assert_not_called()


@pytest.mark.cpu
def test_init_wandb_updates_config_on_success(monkeypatch):
    neox_args = _make_neox_args()
    fake_wandb = SimpleNamespace(
        UsageError=DummyUsageError,
        init=MagicMock(),
        config=SimpleNamespace(update=MagicMock()),
    )
    monkeypatch.setattr(megatron_utils, "wandb", fake_wandb, raising=False)

    megatron_utils.init_wandb(neox_args)

    assert neox_args.use_wandb is True
    fake_wandb.init.assert_called_once()
    fake_wandb.config.update.assert_called_once_with(neox_args.all_config)
