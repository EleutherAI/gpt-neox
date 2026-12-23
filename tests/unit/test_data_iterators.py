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


class _Dataset(torch.utils.data.Dataset):
    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        return {"text": torch.full((4,), idx, dtype=torch.int64)}


def _data_loader(size):
    dataset = _Dataset(size)
    batch_sampler = DistributedBatchSampler(
        sampler=torch.utils.data.SequentialSampler(dataset),
        batch_size=1,
        drop_last=True,
        rank=0,
        world_size=1,
    )
    return torch.utils.data.DataLoader(dataset, batch_sampler=batch_sampler)


def _neox_args(iteration):
    return SimpleNamespace(
        iteration=iteration,
        gradient_accumulation_steps=1,
        eval_interval=1000,
        extra_eval_iters=None,
        eval_iters=1,
    )


def _wrap(iteration, size=6):
    data_loaders = {
        "train": _data_loader(size),
        "valid": _data_loader(size),
        "test": _data_loader(size),
    }
    return shift_and_wrap_data_loaders(_neox_args(iteration), data_loaders)


@pytest.mark.cpu
@pytest.mark.parametrize("split", [0, 1, 2], ids=["train", "valid", "test"])
def test_consumed_batches_are_released(split):
    iterator = _wrap(iteration=0)[split]
    batch = next(iterator)
    ref = weakref.ref(batch["text"])
    del batch
    next(iterator)
    gc.collect()
    # The iterator must not hold every batch it has produced.
    assert ref() is None


@pytest.mark.cpu
def test_resumed_train_iterator_restarts_from_first_batch_after_wrapping():
    # Resuming at iteration 4 of a 6-batch loader starts at batch 4; once the
    # loader is exhausted the next pass must start at batch 0 again.
    train_iterator = _wrap(iteration=4)[0]
    seen = [int(next(train_iterator)["text"][0, 0]) for _ in range(10)]
    assert seen == [4, 5, 0, 1, 2, 3, 4, 5, 0, 1]
