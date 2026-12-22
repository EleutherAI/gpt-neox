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

from megatron import mpu


@pytest.mark.cpu
def test_sequence_gather_preserves_saved_input(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 2)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    monkeypatch.setattr(mpu.initialize, "_MODEL_PARALLEL_GROUP", object())

    def all_gather(outputs, source, group):
        outputs[0].copy_(source)
        outputs[1].fill_(2)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    x = torch.zeros(1, 2, 3, requires_grad=True)
    # Like memory-efficient fused RMSNorm, exp saves its output for backward.
    hidden = x.exp()
    gathered = mpu.gather_from_sequence_parallel_region(hidden, seq_dim=1)
    expected = torch.cat([hidden, torch.full_like(hidden, 2)], dim=1)
    torch.testing.assert_close(gathered, expected)

    hidden.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
