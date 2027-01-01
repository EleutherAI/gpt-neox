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

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from megatron import mpu
from megatron.model.transformer import ParallelSelfAttention

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("training,prob", [(True, 0.25), (True, 0.0), (False, 0.25)])
def test_flash_dropout_rng(monkeypatch, packed, training, prob):
    attention = ParallelSelfAttention.__new__(ParallelSelfAttention)
    torch.nn.Module.__init__(attention)
    attention.train(training)
    attention.use_flash_attention = True
    attention.use_triton = False
    attention.num_kv_heads_per_partition = 2
    attention.sliding_window_width = None
    attention.pos_emb = "rotary"
    attention.flash_softmax_scale = None
    attention.dropout_p = prob
    calls = []
    active = False

    @contextmanager
    def fork():
        nonlocal active
        assert not active
        active = True
        try:
            yield
        finally:
            active = False

    def kernel(q, k, v, dropout_p=0.0, **kwargs):
        calls.append((active, dropout_p))
        return q

    def varlen(q, k, v, cu_q, cu_k, max_q, max_k, **kwargs):
        return kernel(q, k, v, **kwargs)

    monkeypatch.setattr(mpu, "get_cuda_rng_tracker", lambda: SimpleNamespace(fork=fork))
    attention.flash_qkv_fn = kernel
    attention.flash_varlen_qkv_fn = varlen
    q = torch.ones(8, 1, 2, 16)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32) if packed else None
    result = attention.flash_attention(q, q, q, cu, 4 if packed else None)
    assert result.shape == (1, 2, 8, 16)
    assert calls == [(training and prob > 0, prob if training else 0.0)]
    assert not active
