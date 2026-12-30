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

import pytest
import torch

from megatron.model.norms import get_norm
from megatron.neox_arguments import NeoXArgs


@pytest.mark.cpu
@pytest.mark.parametrize("norm", ["layernorm", "rmsnorm"])
def test_zero_centered_norm_matches_standard_norm_with_one_plus_weight(norm):
    def build(zero_centered_gamma):
        args = NeoXArgs(
            global_num_gpus=1,
            train_micro_batch_size_per_gpu=1,
            num_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            seq_length=8,
            max_position_embeddings=8,
            norm=norm,
            zero_centered_gamma=zero_centered_gamma,
        )
        norm_class, eps = get_norm(args)
        return norm_class(16, eps=eps)

    standard, zero_centered = build(False), build(True)
    weight = "weight" if norm == "layernorm" else "scale"
    assert not getattr(zero_centered, weight).any()
    torch.manual_seed(0)
    offset = 0.25 * torch.randn(16)
    with torch.no_grad():
        getattr(zero_centered, weight).copy_(offset)
        getattr(standard, weight).copy_(1 + offset)
    x = torch.randn(3, 16, requires_grad=True)
    expected = standard(x)
    actual = zero_centered(x)
    torch.testing.assert_close(actual, expected)
    probe = torch.randn_like(expected)
    grads = [
        torch.autograd.grad((y * probe).sum(), (x, getattr(m, weight)))
        for y, m in ((actual, zero_centered), (expected, standard))
    ]
    for actual_grad, expected_grad in zip(*grads):
        torch.testing.assert_close(actual_grad, expected_grad)
