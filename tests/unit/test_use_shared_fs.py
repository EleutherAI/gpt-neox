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


import numpy as np
import pytest
import torch

from megatron import mpu
from megatron.data import data_utils, indexed_dataset
from megatron.neox_arguments.neox_args import NeoXArgsTraining

pytestmark = pytest.mark.cpu


def _write_corpus(prefix):
    builder = indexed_dataset.make_builder(prefix + ".bin", "mmap", vocab_size=512)
    for start in range(0, 60, 6):
        builder.add_item(np.arange(start, start + 6, dtype=np.uint16))
        builder.end_document()
    builder.finalize(prefix + ".idx")
    return prefix


def test_pairwise_data_paths_honor_use_shared_fs(tmp_path, monkeypatch):
    # The first process on a second node: global rank 1, local rank 0, no CUDA.
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda **kwargs: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "LongTensor", lambda values: np.array(values))
    monkeypatch.setattr(mpu, "get_io_parallel_group", lambda: None)
    args = NeoXArgsTraining()
    args.use_shared_fs = False
    args.seq_length = 4
    args.seed = 1234
    args.precompute_model_name = None
    args.dataset_impl = "pairwise"
    args.pack_impl = "unpacked"
    args.pos_train_data_paths = [_write_corpus(str(tmp_path / "pos_text_document"))]
    args.neg_train_data_paths = [_write_corpus(str(tmp_path / "neg_text_document"))]

    train, _, _ = data_utils.build_weighted_datasets(
        args, [8], [0], [0], None, None, None
    )

    # Without a shared filesystem, local rank 0 of every node builds the index maps.
    assert len(list(tmp_path.glob("*.npy"))) == 3
    assert len(train[0][0]["pos"]) == len(train[0][0]["neg"]) == 5
