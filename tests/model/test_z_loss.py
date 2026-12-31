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
import torch.nn.functional as F

from megatron.model.gpt2_model import cross_entropy
from tests.unit.test_qk_layernorm import _spawn_two_ranks, _tp_rank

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


def _run_tensor_parallel_lm_loss(rank, world_size, store_path):
    with _tp_rank(rank, world_size, store_path) as device:
        for coefficient in (0.0, 0.025):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for fused in (False, True):
                    _check_sharded_lm_loss(
                        rank, world_size, device, dtype, fused, coefficient, False
                    )
            # fp16_lm_cross_entropy
            _check_sharded_lm_loss(
                rank, world_size, device, torch.float16, False, coefficient, True
            )


def test_tensor_parallel_lm_loss_matches_dense_loss_and_gradients(tmp_path):
    _spawn_two_ranks(_run_tensor_parallel_lm_loss, tmp_path)


def _check_masked_lm_loss(
    rank, world_size, device, dtype, fused, coefficient, fp16, mask_values
):
    # Edge labels on both shards and large offsets, so a fully masked batch
    # still runs the full cross entropy and Z-loss paths before masking.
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
    labels = torch.tensor([[0, 5, 5, 0]], device=device)
    mask = torch.tensor([mask_values], device=device)
    if fp16:
        mask = mask.half()

    reference = logits.detach().double().requires_grad_()
    token_losses = F.cross_entropy(reference.transpose(1, 2), labels, reduction="none")
    penalty = reference.logsumexp(dim=-1).square()
    denominator = mask.double().sum().clamp_min(1.0)
    expected = ((token_losses + coefficient * penalty) * mask.double()).sum()
    expected = expected / denominator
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

    assert torch.isfinite(loss)
    assert torch.isfinite(shard.grad).all()
    work_dtype = torch.float16 if fp16 and coefficient == 0.0 else torch.float32
    torch.testing.assert_close(loss, expected.to(work_dtype))
    if coefficient:
        torch.testing.assert_close(
            metrics["lm_loss"],
            ((token_losses * mask.double()).sum() / denominator).float(),
        )
        torch.testing.assert_close(
            metrics["z_loss"],
            ((penalty * mask.double()).sum() / denominator).float(),
        )
        assert torch.isfinite(metrics["lm_loss"])
        assert torch.isfinite(metrics["z_loss"])
    else:
        assert metrics == {}
    expected_grad = reference.grad.chunk(world_size, dim=-1)[rank].to(dtype)
    torch.testing.assert_close(shard.grad, expected_grad)
    if not any(mask_values):
        # The regression: 0 / 0 used to give NaN loss, metrics and gradients.
        torch.testing.assert_close(loss, torch.zeros_like(loss))
        torch.testing.assert_close(shard.grad, torch.zeros_like(shard.grad))
        if coefficient:
            torch.testing.assert_close(
                metrics["lm_loss"], torch.zeros_like(metrics["lm_loss"])
            )
            torch.testing.assert_close(
                metrics["z_loss"], torch.zeros_like(metrics["z_loss"])
            )


def _run_masked_lm_loss(rank, world_size, store_path):
    with _tp_rank(rank, world_size, store_path) as device:
        # Fully masked micro-batch across dtypes, fused and unfused kernels,
        # with and without Z-loss, plus the fp16 cross entropy path.
        for coefficient in (0.0, 0.025):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for fused in (False, True):
                    _check_masked_lm_loss(
                        rank,
                        world_size,
                        device,
                        dtype,
                        fused,
                        coefficient,
                        False,
                        [0.0, 0.0, 0.0, 0.0],
                    )
            _check_masked_lm_loss(
                rank,
                world_size,
                device,
                torch.float16,
                False,
                coefficient,
                True,
                [0.0, 0.0, 0.0, 0.0],
            )
            # Fractional weights below, at and above the clamped denominator.
            for mask_values in (
                [0.5, 0.0, 0.0, 0.0],
                [0.25, 0.25, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.5, 0.5, 0.0, 0.0],
                [0.5, 0.5, 0.5, 0.0],
            ):
                for fused in (False, True):
                    _check_masked_lm_loss(
                        rank,
                        world_size,
                        device,
                        torch.float32,
                        fused,
                        coefficient,
                        False,
                        mask_values,
                    )


def test_fully_masked_micro_batch_has_zero_loss_and_gradients(tmp_path):
    _spawn_two_ranks(_run_masked_lm_loss, tmp_path)
