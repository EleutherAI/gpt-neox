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

import pytest
import torch

from megatron.model.norms import RMSNorm
from megatron.model.utils import (
    get_params_for_weight_decay_optimization,
    mark_weight_decay_group,
)

pytestmark = pytest.mark.cpu


class _ToyModel(torch.nn.Module):
    """One parameter of each kind the grouping tells apart."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 4)
        mark_weight_decay_group([self.embedding.weight], "input_embeddings")
        self.linear = torch.nn.Linear(4, 4)
        self.norm = RMSNorm(4, bias=True)
        self.vector = torch.nn.Parameter(torch.ones(4))
        self.flagged = torch.nn.Parameter(torch.ones(4, 4))
        self.flagged._no_weight_decay = True
        # a matrix as ZeRO-3 leaves it: partitioned, with the full shape in ds_shape
        self.partitioned = torch.nn.Parameter(torch.empty(0))
        self.partitioned.ds_shape = torch.Size([4, 4])
        # parameter names of a Transformer Engine LayerNormMLP
        self.fused = torch.nn.Module()
        for name, shape in [
            ("layer_norm_weight", (4,)),
            ("layer_norm_bias", (4,)),
            ("fc1_weight", (4, 4)),
            ("fc1_bias", (4,)),
        ]:
            self.fused.register_parameter(name, torch.nn.Parameter(torch.ones(shape)))


MATRICES = {"embedding.weight", "linear.weight", "partitioned", "fused.fc1_weight"}
NORMS = {"norm.scale", "norm.offset", "fused.layer_norm_weight", "fused.layer_norm_bias"}
BIASES = {"linear.bias", "norm.offset", "fused.layer_norm_bias", "fused.fc1_bias"}
VECTORS = {"vector"} | NORMS | BIASES


@pytest.mark.parametrize(
    ("exclude", "decayed"),
    [
        ([], MATRICES | VECTORS),
        (["norms"], MATRICES | VECTORS - NORMS),
        (["biases"], MATRICES | VECTORS - BIASES),
        (["norms", "biases"], MATRICES | {"vector"}),
        (["non_matrix"], MATRICES),
        (["input_embeddings"], MATRICES - {"embedding.weight"} | VECTORS),
    ],
)
def test_grouping(exclude, decayed):
    args = SimpleNamespace(weight_decay=0.1, weight_decay_exclude=exclude)
    model = _ToyModel()
    names = {id(p): name for name, p in model.named_parameters()}
    decay, no_decay = get_params_for_weight_decay_optimization(model, args)
    assert no_decay["weight_decay"] == 0.0
    assert len(decay["params"]) + len(no_decay["params"]) == len(names)
    assert {names[id(p)] for p in decay["params"]} == decayed
