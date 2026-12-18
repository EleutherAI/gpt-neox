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


def _reference_penalty(reference, z_loss_type):
    if z_loss_type == "gpt_j":
        # GPT-J's sharded projection stops gradients through the global maximum.
        shifted = reference - reference.detach().amax(dim=-1, keepdim=True)
        return shifted.logsumexp(dim=-1).square()
    if z_loss_type == "max_z":
        # torch.max sends the gradient to the first maximal logit.
        return reference.max(dim=-1).values.square()
    return reference.logsumexp(dim=-1).square()


def _check_sharded_lm_loss(
    rank, world_size, device, dtype, fused, coefficient, fp16, z_loss_type
):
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
    penalty = _reference_penalty(reference, z_loss_type)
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
        z_loss_type=z_loss_type,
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


def _check_max_z_ties(rank, world_size, device, fused):
    # Maxima tie across shards, within a shard, and both: the gradient goes to
    # the first maximal logit.
    logits = torch.tensor(
        [[[1, 5, 2, 0, 5, 3], [0, 1, 2, 7, 7, 3], [4, 4, 1, 0, 2, 4]]],
        device=device,
        dtype=torch.float32,
    )
    labels = torch.tensor([[4, 0, 5]], device=device)
    mask = torch.ones(1, 3, device=device)
    coefficient = 0.025

    reference = logits.double().requires_grad_()
    token_losses = F.cross_entropy(reference.transpose(1, 2), labels, reduction="none")
    penalty = _reference_penalty(reference, "max_z")
    expected = ((token_losses + coefficient * penalty) * mask).sum() / mask.sum()
    expected.backward()

    shard = logits.chunk(world_size, dim=-1)[rank].contiguous().requires_grad_()
    loss = cross_entropy(
        shard,
        (labels, mask),
        _fused=fused,
        z_loss=coefficient,
        z_loss_type="max_z",
    )
    loss.backward()

    torch.testing.assert_close(loss, expected.float())
    torch.testing.assert_close(
        shard.grad, reference.grad.chunk(world_size, dim=-1)[rank].float()
    )


def _run_tensor_parallel_lm_loss(rank, world_size, store_path):
    with _tp_rank(rank, world_size, store_path) as device:
        for coefficient, z_loss_type in (
            (0.0, "log_z"),
            (0.0, "max_z"),
            (0.025, "log_z"),
            (1e-4, "gpt_j"),
            (0.025, "gpt_j"),
            (2e-4, "max_z"),
            (0.025, "max_z"),
        ):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for fused in (False, True):
                    _check_sharded_lm_loss(
                        rank,
                        world_size,
                        device,
                        dtype,
                        fused,
                        coefficient,
                        False,
                        z_loss_type,
                    )
            # fp16_lm_cross_entropy
            _check_sharded_lm_loss(
                rank,
                world_size,
                device,
                torch.float16,
                False,
                coefficient,
                True,
                z_loss_type,
            )
        for fused in (False, True):
            _check_max_z_ties(rank, world_size, device, fused)


def test_tensor_parallel_lm_loss_matches_dense_loss_and_gradients(tmp_path):
    _spawn_two_ranks(_run_tensor_parallel_lm_loss, tmp_path)
