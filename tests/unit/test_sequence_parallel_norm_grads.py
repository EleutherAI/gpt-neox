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
from unittest.mock import Mock

import pytest
import torch

from megatron.model import utils
from megatron.model.transformer import NormPipe

pytestmark = pytest.mark.cpu


class _NestedNorm(torch.nn.Module):
    def __init__(self, child):
        super().__init__()
        self.child = child

    def forward(self, x):
        return self.child(x)


@pytest.mark.parametrize("depth", [0, 1, 2])
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_norm_gradient_is_reduced_once(monkeypatch, depth, sequence_parallel):
    norm = torch.nn.LayerNorm(2)
    if depth:
        model = NormPipe(torch.nn.LayerNorm, 2, eps=1e-5)
        norm = model.norm
    else:
        model = norm
    if depth == 2:
        model = _NestedNorm(model)
    reduce = Mock(side_effect=lambda grad: grad)
    monkeypatch.setattr(utils, "reduce_weight_grads_from_model_parallel_region", reduce)
    utils.mark_norms_for_sequence_parallel_grad_sync(
        model, SimpleNamespace(sequence_parallel=sequence_parallel)
    )
    model(torch.tensor([[1.0, 3.0]])).sum().backward()
    assert norm.weight.grad is not None and norm.bias.grad is not None
    assert reduce.call_count == (2 if sequence_parallel else 0)


def test_norm_gradient_sync_respects_skip_and_frozen(monkeypatch):
    model = NormPipe(torch.nn.LayerNorm, 2, eps=1e-5)
    model.norm.bias.skip_sequence_parallel_grad_sync = True
    model.norm.weight.requires_grad_(False)
    reduce = Mock(side_effect=lambda grad: grad)
    monkeypatch.setattr(utils, "reduce_weight_grads_from_model_parallel_region", reduce)
    utils.mark_norms_for_sequence_parallel_grad_sync(
        model, SimpleNamespace(sequence_parallel=True)
    )
    model(torch.tensor([[1.0, 3.0]])).sum().backward()
    assert model.norm.bias.grad is not None
    reduce.assert_not_called()
