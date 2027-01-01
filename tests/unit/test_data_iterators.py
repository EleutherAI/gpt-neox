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

import gc
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron import mpu
from megatron.checkpointing import load_checkpoint
from megatron.data.data_utils import shift_and_wrap_data_loaders
from megatron.data.samplers import DistributedBatchSampler


def _iterators(iteration):
    """Train, valid and test iterators over 6 one-element batches."""
    dataset = torch.arange(6)
    sampler = torch.utils.data.SequentialSampler(dataset)
    loaders = {
        split: torch.utils.data.DataLoader(
            dataset,
            batch_sampler=DistributedBatchSampler(
                sampler, batch_size=1, drop_last=True, rank=0, world_size=1
            ),
        )
        for split in ("train", "valid", "test")
    }
    args = SimpleNamespace(
        iteration=iteration,
        gradient_accumulation_steps=1,
        eval_interval=1000,
        extra_eval_iters=None,
        eval_iters=1,
    )
    return shift_and_wrap_data_loaders(args, loaders)


@pytest.mark.cpu
def test_resumed_train_iterator_restarts_from_first_batch_after_wrapping():
    # Resuming at iteration 4 of a 6-batch loader starts at batch 4. Once the
    # loader is exhausted, the next pass starts at batch 0.
    train_iterator = _iterators(iteration=4)[0]
    seen = [int(next(train_iterator)) for _ in range(10)]
    assert seen == [4, 5, 0, 1, 2, 3, 4, 5, 0, 1]


@pytest.mark.cpu
@pytest.mark.parametrize("split", [0, 1, 2], ids=["train", "valid", "test"])
def test_consumed_batches_are_released(split):
    iterator = _iterators(iteration=0)[split]
    batch = weakref.ref(next(iterator))
    next(iterator)
    gc.collect()
    # The iterator must not keep every batch it has produced.
    assert batch() is None


@pytest.mark.cpu
@pytest.mark.parametrize(
    "batch_size, micro_batch_size, grad_accum, expected_start, warn",
    [
        (16, 4, 4, 160, True),
        (4, 2, 2, 40, True),
        (8, 2, 4, 80, False),
        (8, 4, 2, 80, False),
    ],
)
@pytest.mark.parametrize("no_load_optim", [False, True])
def test_checkpoint_resume_warns_about_different_sample_count(
    batch_size,
    micro_batch_size,
    grad_accum,
    expected_start,
    warn,
    no_load_optim,
    monkeypatch,
    capsys,
):
    # The saved run consumed 10 optimizer steps of 8 samples each. DeepSpeed
    # returns global_samples in client_state even in load_module_only mode.
    model = Mock()
    model.load_checkpoint.return_value = (
        "global_step10",
        {"iteration": 10, "global_samples": 80},
    )
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)
    args = SimpleNamespace(
        deepspeed=True,
        load="checkpoint",
        no_load_optim=no_load_optim,
        finetune=False,
        train_impl="lm",
        train_batch_size=batch_size,
        no_load_rng=True,
        checkpoint_validation_with_forward_pass=False,
        gradient_accumulation_steps=grad_accum,
        eval_interval=1000,
        extra_eval_iters=None,
        eval_iters=1,
    )
    args.iteration = load_checkpoint(args, model, None, None)
    assert model.load_checkpoint.call_args.kwargs["load_module_only"] == no_load_optim
    dataset = torch.arange(256)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=DistributedBatchSampler(
            torch.utils.data.SequentialSampler(dataset),
            batch_size=micro_batch_size,
            drop_last=True,
            rank=0,
            world_size=1,
        ),
    )
    train, _, _ = shift_and_wrap_data_loaders(
        args, {"train": loader, "valid": None, "test": None}
    )
    # The warning intentionally does not change the iteration-based offset.
    assert int(next(train)[0]) == expected_start

    output = capsys.readouterr().out
    assert ("Training data may be skipped or repeated" in output) == warn
    if warn:
        assert "80 consumed samples" in output
        assert f"assumes {expected_start}" in output


@pytest.mark.cpu
@pytest.mark.parametrize(
    "state, finetune, inference, expected_iteration",
    [
        ({"total_iters": 10}, False, False, 10),
        ({"iteration": 10, "global_samples": 80}, True, False, 0),
        ({"iteration": 10, "global_samples": 80}, False, True, 10),
        ({"iteration": 0, "global_samples": 0}, False, False, 0),
    ],
)
def test_checkpoint_resume_warning_does_not_apply_to_other_modes(
    state,
    finetune,
    inference,
    expected_iteration,
    monkeypatch,
    capsys,
):
    model = Mock()
    model.load_checkpoint.return_value = ("checkpoint", state)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)
    args = SimpleNamespace(
        deepspeed=True,
        load="checkpoint",
        no_load_optim=False,
        finetune=finetune,
        train_impl="lm",
        train_batch_size=16,
        no_load_rng=True,
        checkpoint_validation_with_forward_pass=False,
    )
    assert (
        load_checkpoint(args, model, None, None, inference=inference)
        == expected_iteration
    )
    assert "Training data may be skipped or repeated" not in capsys.readouterr().out
