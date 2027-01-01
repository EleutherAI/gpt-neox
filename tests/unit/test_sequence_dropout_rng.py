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
from megatron.model.transformer import ParallelTransformerLayer

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("fusion", [False, True])
@pytest.mark.parametrize("branch", ["attention", "attention_no_bias", "mlp"])
@pytest.mark.parametrize(
    "sp,gpt_j,tp,training,prob,sharded",
    [
        (True, False, 2, True, 0.25, True),
        (False, False, 2, True, 0.25, False),
        (True, True, 2, True, 0.25, False),
        (True, False, 1, True, 0.25, False),
        (True, False, 2, False, 0.25, False),
        (True, False, 2, True, 0.0, False),
    ],
)
def test_residual_dropout_rng(
    monkeypatch, fusion, branch, sp, gpt_j, tp, training, prob, sharded
):
    layer = ParallelTransformerLayer.__new__(ParallelTransformerLayer)
    torch.nn.Module.__init__(layer)
    layer.train(training)
    layer.neox_args = SimpleNamespace(sequence_parallel=sp, te_fp8_mha=False)
    layer.hidden_dropout = prob
    layer.bias_dropout_fusion = fusion
    layer.gpt_j_residual = gpt_j
    layer.gpt_j_tied = layer.mlp_applies_norm = layer.use_cache = False
    layer.layer_past = None
    layer.residual_multiplier = layer.residual_stream_multiplier = 1.0
    layer.num_experts = 1
    layer.input_layernorm = torch.nn.Identity()
    layer.post_attention_layernorm = torch.nn.Identity()
    layer.reduce = torch.nn.Identity()
    x = torch.zeros(8, 1, 64)
    ones = torch.ones_like(x)
    bias = torch.zeros(64)
    layer.attention = lambda *args, **kwargs: (
        x if branch == "mlp" else ones,
        None if branch == "attention_no_bias" else bias,
    )
    layer.mlp = lambda hidden: (ones if branch == "mlp" else x, bias)
    monkeypatch.setattr(mpu, "get_model_parallel_world_size", lambda: tp)

    def run(rank):
        # Emulate two TP streams while exercising the actual CPU dropout ops.
        stream = torch.Generator().manual_seed(100 + rank)
        calls = []

        @contextmanager
        def fork():
            calls.append(rank)
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(stream.get_state())
                yield
                stream.set_state(torch.get_rng_state())

        monkeypatch.setattr(
            mpu, "get_cuda_rng_tracker", lambda: SimpleNamespace(fork=fork)
        )
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(42).get_state())
            before = torch.get_rng_state()
            result = layer(x, None)
            assert len(calls) == (2 if sharded else 0)
            if sharded:
                assert torch.equal(before, torch.get_rng_state())
            return result != 0

    assert torch.equal(run(0), run(1)) == (not sharded)
