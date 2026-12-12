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

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from megatron.model.utils import mark_weight_decay_group
from megatron.training import get_optimizer

pytestmark = pytest.mark.cpu

LR = 0.1


class _PositionalFusedAdam(torch.optim.Optimizer):
    """Stands in for Apex FusedAdam, which records one list per group at construction
    (param_groups_master) and pairs it with param_groups by position in step()."""

    def __init__(self, params, lr, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay))
        self.param_groups_master = [
            {"params": [None] * len(group["params"])} for group in self.param_groups
        ]

    @torch.no_grad()
    def step(self):
        for group, group_master in zip(self.param_groups, self.param_groups_master):
            for p, _ in zip(group["params"], group_master["params"]):
                if p.grad is not None:
                    p.add_(p.grad + group["weight_decay"] * p, alpha=-group["lr"])
                    self.state[p]["step"] = 1


@pytest.fixture
def fake_apex(monkeypatch):
    apex, optimizers = ModuleType("apex"), ModuleType("apex.optimizers")
    optimizers.FusedAdam = _PositionalFusedAdam
    apex.optimizers = optimizers
    monkeypatch.setitem(sys.modules, "apex", apex)
    monkeypatch.setitem(sys.modules, "apex.optimizers", optimizers)


class _FinalStage(torch.nn.Module):
    """The last stage of an untied pipeline: final norm and output projection."""

    def __init__(self):
        super().__init__()
        self.norm = torch.nn.LayerNorm(4)
        self.output = torch.nn.Linear(4, 8, bias=False)
        mark_weight_decay_group(self.output.parameters(), "output_layer")


def _neox_args(weight_decay_exclude):
    return SimpleNamespace(
        no_load_optim=False,
        deepspeed=True,
        optimizer={"params": {"lr": LR}},
        optimizer_type="adam",
        use_bnb_optimizer=False,
        weight_decay=0.1,
        weight_decay_exclude=weight_decay_exclude,
        parameterization="sp",
    )


def _drop_empty_groups_like_deepspeed(optimizer):
    # DeepSpeedEngine._configure_optimizer does this to the client optimizer after
    # it has been built.
    optimizer.param_groups[:] = [
        pg for pg in optimizer.param_groups if len(pg["params"]) != 0
    ]


@pytest.mark.parametrize(
    ("freeze_output", "weight_decay_exclude"),
    [
        (True, ["norms", "biases"]),  # the decay group is left with frozen params only
        (False, ["norms", "biases", "output_layer"]),  # every param is exempt
    ],
)
def test_stage_without_decayed_params_updates(
    fake_apex, freeze_output, weight_decay_exclude
):
    torch.manual_seed(0)
    stage = _FinalStage()
    stage.output.weight.requires_grad_(not freeze_output)
    trainable = [p for p in stage.parameters() if p.requires_grad]

    optimizer, param_groups = get_optimizer(stage, _neox_args(weight_decay_exclude))
    _drop_empty_groups_like_deepspeed(optimizer)

    before = [p.detach().clone() for p in trainable]
    for p in trainable:
        p.grad = torch.ones_like(p)
    optimizer.step()

    assert len(optimizer.state) == len(trainable)
    for p, old in zip(trainable, before):
        # exempt params move by the gradient step alone, with no weight decay
        torch.testing.assert_close(p.detach(), old - LR)
    assert all(group["params"] for group in param_groups)


def test_fully_frozen_stage_builds_an_optimizer(fake_apex):
    stage = _FinalStage()
    stage.requires_grad_(False)
    optimizer, param_groups = get_optimizer(stage, _neox_args(["norms", "biases"]))
    assert not any(group["params"] for group in param_groups)
    _drop_empty_groups_like_deepspeed(optimizer)
    optimizer.step()
    assert not optimizer.state


def test_dummy_optimizer_keeps_one_trainable_param(fake_apex):
    stage = _FinalStage()
    stage.output.weight.requires_grad_(False)
    _, param_groups = get_optimizer(stage, _neox_args(["norms", "biases"]), dummy=True)
    assert len(param_groups) == 1
    assert param_groups[0]["params"] == [stage.norm.weight]
