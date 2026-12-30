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

"""With sequence parallelism, RowParallelLinear adds its bias after the reduce-scatter,
so each tensor-parallel rank adds its whole copy of the bias to its own part of the
sequence and computes only that part of the bias gradient."""

import pytest
import torch
import torch.distributed as dist

from megatron.mpu import RowParallelLinear
from megatron.model.utils import mark_norms_for_sequence_parallel_grad_sync
from megatron.neox_arguments import NeoXArgs
from tests.unit.test_qk_layernorm import _spawn_two_ranks, _tp_rank

SEQ, BATCH, HIDDEN = 4, 2, 8


def _run_row_parallel_bias_grad_sync_test(rank, world_size, store_path):
    with _tp_rank(rank, world_size, store_path) as device:
        args = NeoXArgs(
            global_num_gpus=world_size,
            train_micro_batch_size_per_gpu=BATCH,
            use_cpu_initialization=True,
            num_layers=1,
            hidden_size=HIDDEN,
            num_attention_heads=2,
            max_position_embeddings=SEQ,
            sequence_parallel=True,
        )
        torch.manual_seed(0)
        tokens = torch.randn(SEQ, BATCH, HIDDEN, device=device)
        coefficients = torch.randn(SEQ, BATCH, HIDDEN, device=device)
        local_tokens = coefficients.chunk(world_size)[rank]
        for skip_bias_add in (True, False):
            layer = RowParallelLinear(
                args,
                HIDDEN,
                HIDDEN,
                input_is_parallel=True,
                skip_bias_add=skip_bias_add,
            ).to(device)
            with torch.no_grad():
                layer.bias.normal_()
            mark_norms_for_sequence_parallel_grad_sync(
                torch.nn.ModuleList([layer]), args
            )

            output, bias = layer(tokens.chunk(world_size, dim=-1)[rank])
            if bias is not None:
                output = output + bias
            (output * local_tokens).sum().backward()
            # The bias gradient of the whole sequence, as on one rank.
            torch.testing.assert_close(layer.bias.grad, coefficients.sum(dim=(0, 1)))


def test_row_parallel_bias_grads_are_synced_with_sequence_parallel(tmp_path):
    _spawn_two_ranks(_run_row_parallel_bias_grad_sync_test, tmp_path)
