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

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from megatron import mpu
from megatron.model.gpt2_model import cross_entropy

pytestmark = pytest.mark.cpu


def _check_sharded_lm_loss(rank, world_size, device, dtype, fused, coefficient, fp16):
    # Targets and token maxima lie on different shards. Large offsets exercise
    # logsumexp stability, and the largest offset belongs to a masked token.
    logits = torch.tensor(
        [
            [1, 3, 2, -1, 0, 1],
            [-2, 0, 1, 2, 3, 0],
            [1, 0, 2, 3, 0, 1],
            [0, -50, -50, -50, -50, -50],
        ],
        device=device,
        dtype=dtype,
    )
    logits = (logits + logits.new_tensor([[300], [400], [-100], [1e-7]])).unsqueeze(0)
    labels = torch.tensor([[4, 1, 0, 0]], device=device)
    mask = torch.tensor([[1.0, 0.0, 0.5, 1.0]], device=device)
    if fp16:
        mask = mask.half()

    # Keep the reference logsumexp gradient accurate at large offsets.
    reference = logits.detach().double().requires_grad_()
    token_losses = F.cross_entropy(reference.transpose(1, 2), labels, reduction="none")
    penalty = reference.logsumexp(dim=-1).square()
    expected = ((token_losses + coefficient * penalty) * mask).sum() / mask.sum()
    expected.backward()

    shard = logits.chunk(world_size, dim=-1)[rank].contiguous().requires_grad_()
    metrics = {}
    loss = cross_entropy(
        shard,
        (labels, mask),
        _fp16=fp16,
        _fused=fused,
        z_loss=coefficient,
        metrics=metrics,
    )
    loss.backward()

    work_dtype = torch.float16 if fp16 and coefficient == 0.0 else torch.float32
    torch.testing.assert_close(loss, expected.to(work_dtype))
    if coefficient:
        torch.testing.assert_close(
            metrics["lm_loss"], ((token_losses * mask).sum() / mask.sum()).float()
        )
        torch.testing.assert_close(
            metrics["z_loss"], ((penalty * mask).sum() / mask.sum()).float()
        )
    else:
        assert metrics == {}
    expected_grad = reference.grad.chunk(world_size, dim=-1)[rank].to(dtype)
    torch.testing.assert_close(shard.grad, expected_grad)
    if rank == 0 and dtype == torch.float32:
        # The last target has probability one in FP32 and a tiny Z-loss gradient.
        torch.testing.assert_close(
            shard.grad[0, -1, 0], expected_grad[0, -1, 0], rtol=1e-5, atol=0
        )


def _run_tensor_parallel_lm_loss(rank, store_path, world_size, use_cuda):
    import faulthandler, sys
    faulthandler.dump_traceback_later(120, repeat=False, file=sys.stderr, exit=True)
    device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl" if use_cuda else "gloo",
        store=dist.FileStore(str(store_path), world_size),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        mpu.initialize_model_parallel(world_size)
        for coefficient in (0.0, 0.025):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for fused in (False, True):
                    print(f'rank {rank} start {coefficient} {dtype} fused={fused}', flush=True)
                    _check_sharded_lm_loss(
                        rank, world_size, device, dtype, fused, coefficient, False
                    )
                    print(f'rank {rank} done', flush=True)
            # fp16_lm_cross_entropy
            _check_sharded_lm_loss(
                rank, world_size, device, torch.float16, False, coefficient, True
            )
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


def test_tensor_parallel_lm_loss_matches_dense_loss_and_gradients(tmp_path):
    world_size = 2
    torch.multiprocessing.spawn(
        _run_tensor_parallel_lm_loss,
        args=(
            tmp_path / "tp-store",
            world_size,
            torch.cuda.device_count() >= world_size,
        ),
        nprocs=world_size,
    )
