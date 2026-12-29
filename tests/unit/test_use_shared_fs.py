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

from megatron.data import data_utils, gpt2_dataset, indexed_dataset
from megatron.neox_arguments.neox_args import NeoXArgsTraining


pytestmark = pytest.mark.cpu


@pytest.fixture
def second_node_process(monkeypatch):
    """The first process on a second node: global rank 1, LOCAL_RANK 0, no CUDA."""
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(gpt2_dataset.torch.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(
        gpt2_dataset.torch.distributed, "get_world_size", lambda **kwargs: 1
    )
    monkeypatch.setattr(
        gpt2_dataset.torch.distributed, "all_reduce", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        gpt2_dataset.torch.cuda, "LongTensor", lambda values: np.array(values)
    )
    monkeypatch.setattr(gpt2_dataset.mpu, "get_io_parallel_group", lambda: None)


@pytest.fixture(scope="module")
def index_helpers():
    try:
        from megatron.data import helpers  # noqa: F401
    except ImportError:
        data_utils.compile_helper()


def write_corpus(prefix):
    builder = indexed_dataset.make_builder(prefix + ".bin", "mmap", vocab_size=512)
    for start in range(0, 60, 6):
        builder.add_item(np.arange(start, start + 6, dtype=np.uint16))
        builder.end_document()
    builder.finalize(prefix + ".idx")
    return prefix


def make_args(use_shared_fs, **paths):
    args = NeoXArgsTraining()
    args.use_shared_fs = use_shared_fs
    args.seq_length = 4
    args.seed = 1234
    args.precompute_model_name = None
    for name, value in paths.items():
        setattr(args, name, value)
    return args


@pytest.mark.parametrize("use_shared_fs", [True, False])
def test_data_paths_honor_use_shared_fs(
    tmp_path, second_node_process, index_helpers, use_shared_fs
):
    prefix = write_corpus(str(tmp_path / "corpus_text_document"))
    args = make_args(
        use_shared_fs,
        train_data_paths=[prefix],
        valid_data_paths=[prefix],
        test_data_paths=[prefix],
    )
    if use_shared_fs:
        # On a shared filesystem only global rank 0 builds the index maps.
        with pytest.raises(FileNotFoundError):
            data_utils.build_weighted_datasets(args, [8], [2], [2], None, None, None)
        return
    # Without one, local rank 0 of every node builds them on its own disk.
    datasets = data_utils.build_weighted_datasets(args, [8], [2], [2], None, None, None)
    assert [len(split) for split in datasets] == [1, 1, 1]
    assert len(list(tmp_path.glob("*.npy"))) == 9
    for split in datasets:
        assert len(split[0][0]["text"]) == 5


def test_pairwise_data_paths_honor_use_shared_fs(tmp_path, second_node_process):
    pos = write_corpus(str(tmp_path / "pos_text_document"))
    neg = write_corpus(str(tmp_path / "neg_text_document"))
    args = make_args(
        False,
        dataset_impl="pairwise",
        pack_impl="unpacked",
        pos_train_data_paths=[pos],
        neg_train_data_paths=[neg],
    )
    train, _, _ = data_utils.build_weighted_datasets(
        args, [8], [0], [0], None, None, None
    )
    assert len(list(tmp_path.glob("*.npy"))) == 3
    assert len(train[0][0]["pos"]) == len(train[0][0]["neg"]) == 5
