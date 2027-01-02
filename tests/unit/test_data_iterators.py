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

import pytest
import torch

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
