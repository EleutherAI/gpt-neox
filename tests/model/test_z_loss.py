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

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import yaml

from megatron import NeoXArgs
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
    with patch.object(
        torch.distributed, "all_reduce", wraps=torch.distributed.all_reduce
    ) as all_reduce:
        loss = cross_entropy(
            shard,
            (labels, mask),
            _fused=fused,
            z_loss=coefficient,
            z_loss_type="max_z",
        )
        loss.backward()

    ops = [call.kwargs["op"] for call in all_reduce.call_args_list]
    assert ops.count(torch.distributed.ReduceOp.MIN) == int(world_size > 1)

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


@pytest.mark.unforked
def test_single_rank_max_z_uses_first_local_max(tmp_path):
    with _tp_rank(0, 1, tmp_path / "tp-store") as device:
        for fused in (False, True):
            _check_max_z_ties(0, 1, device, fused)


@pytest.mark.unforked
def test_cross_entropy_skips_unused_argmax(tmp_path):
    with _tp_rank(0, 1, tmp_path / "tp-store") as device:
        logits = torch.randn(1, 2, 4, device=device)
        labels = torch.tensor([[0, 1]], device=device)
        mask = torch.ones_like(labels, dtype=logits.dtype)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as trace:
            for fused in (False, True):
                for coefficient, selector in (
                    (0.0, "max_z"),
                    (0.025, "log_z"),
                    (0.025, "gpt_j"),
                ):
                    cross_entropy(
                        logits.clone(),
                        (labels, mask),
                        _fused=fused,
                        z_loss=coefficient,
                        z_loss_type=selector,
                    )
    ops = {event.key for event in trace.key_averages()}
    assert "aten::amax" in ops
    assert "aten::max" not in ops


def _load_z_loss_config(tmp_path, **settings):
    root = Path(__file__).resolve().parents[2]
    config = tmp_path / "z_loss.yml"
    config.write_text(yaml.safe_dump({"global_num_gpus": 1, **settings}))
    return NeoXArgs.consume_deepy_args(
        [str(root / "train.py"), str(root / "configs" / "125M.yml"), str(config)]
    )


@pytest.mark.unforked
@pytest.mark.parametrize(
    "settings,expected",
    [
        ({}, "log_z"),
        ({"z_loss": 0.0}, "log_z"),
        ({"z_loss": 0.025}, "log_z"),
        ({"z_loss": 1e-4, "z_loss_type": "gpt_j"}, "gpt_j"),
        ({"z_loss": 2e-4, "z_loss_type": "max_z"}, "max_z"),
    ],
)
def test_z_loss_config_round_trip_and_first_batch(tmp_path, settings, expected):
    launcher = _load_z_loss_config(tmp_path, **settings)
    config = launcher.all_config
    if config["z_loss"] == 0:
        assert "z_loss_type" not in config
        with pytest.raises(ValueError, match="requires a nonzero z_loss"):
            NeoXArgs.from_dict({**config, "z_loss_type": "log_z"})
    else:
        assert config["z_loss_type"] == expected

    restored = NeoXArgs.from_dict(config)
    worker = NeoXArgs.consume_neox_args(input_args=launcher.get_deepspeed_main_args())
    assert restored.z_loss_type == worker.z_loss_type == expected
    assert restored.z_loss == worker.z_loss == settings.get("z_loss", 0.0)
    with _tp_rank(0, 1, tmp_path / "tp-store") as device:
        for fused in (False, True):
            _check_sharded_lm_loss(
                rank=0,
                world_size=1,
                device=device,
                dtype=torch.float32,
                fused=fused,
                coefficient=worker.z_loss,
                fp16=False,
                z_loss_type=worker.z_loss_type,
            )


@pytest.mark.parametrize(
    "value", [None, "GPT_J", "Max_Z", "LOG_Z", "log_z ", "gptjj", False]
)
def test_invalid_z_loss_type_rejected_during_load(tmp_path, caplog, value):
    with pytest.raises(ValueError) as error:
        _load_z_loss_config(tmp_path, z_loss=0.025, z_loss_type=value)
    assert "z_loss_type" in f"{error.value} {caplog.text}"


@pytest.mark.parametrize(
    "selector,settings",
    [
        ("log_z", {}),
        ("log_z", {"z_loss": 0.0}),
        ("gpt_j", {}),
        ("max_z", {"z_loss": 0.0}),
    ],
)
def test_explicit_z_loss_type_requires_nonzero_coefficient(
    tmp_path, selector, settings
):
    with pytest.raises(
        ValueError, match=f"z_loss_type='{selector}' requires a nonzero z_loss"
    ):
        _load_z_loss_config(tmp_path, z_loss_type=selector, **settings)


@pytest.mark.parametrize("settings", [{}, {"z_loss_type": "log_z"}])
def test_z_loss_coefficient_worker_override(tmp_path, settings):
    launcher = _load_z_loss_config(tmp_path, z_loss=0.025, **settings)
    worker_args = launcher.get_deepspeed_main_args()
    worker = NeoXArgs.consume_neox_args(
        input_args=worker_args, overwrite_values={"z_loss": 0.0}
    )
    assert (worker.z_loss, worker.z_loss_type) == (0.0, "log_z")

    with pytest.raises(
        ValueError, match="z_loss_type='log_z' requires a nonzero z_loss"
    ):
        NeoXArgs.consume_neox_args(
            input_args=worker_args,
            overwrite_values={"z_loss": 0.0, "z_loss_type": "log_z"},
        )
