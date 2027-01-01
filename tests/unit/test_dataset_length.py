# Copyright (c) 2027, EleutherAI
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
from megatron.data import gpt2_dataset, indexed_dataset, pairwise_dataset

pytestmark = pytest.mark.cpu


@pytest.fixture
def single_process(monkeypatch):
    # Exercise the real mmap files and index mappings without CUDA collectives.
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda **kwargs: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "LongTensor", lambda values: np.array(values))
    monkeypatch.setattr(mpu, "get_io_parallel_group", lambda: None)


@pytest.fixture(scope="module")
def index_helpers():
    try:
        from megatron.data import helpers  # noqa: F401
    except ImportError:
        from megatron.data import data_utils

        data_utils.compile_helper()


def make_indexed(prefix, documents):
    builder = indexed_dataset.make_builder(str(prefix) + ".bin", "mmap")
    for document in documents:
        builder.add_item(document)
        builder.end_document()
    builder.finalize(str(prefix) + ".idx")
    return indexed_dataset.make_dataset(str(prefix), "mmap", skip_warmup=True)


@pytest.mark.parametrize("num_samples", [1, 3, 8])
@pytest.mark.parametrize(
    "kind,pack_impl",
    [
        ("gpt2", "packed"),
        ("gpt2", "unpacked"),
        ("pairwise", "unpacked"),
        ("gpt2", "pack_until_overflow"),
        ("pairwise", "pack_until_overflow"),
    ],
)
def test_dataset_length_matches_usable_mappings(
    tmp_path, single_process, index_helpers, kind, pack_impl, num_samples
):
    documents = [
        np.arange(i * 100 + 1, i * 100 + 6, dtype=np.int32) for i in range(num_samples)
    ]
    ids = np.arange(num_samples, dtype=np.int32)
    pos_prefix = tmp_path / "pos"
    pos = make_indexed(pos_prefix, documents)
    neg = make_indexed(tmp_path / "neg", [doc + 10000 for doc in documents])

    def build():
        if kind == "gpt2":
            return gpt2_dataset.GPT2Dataset(
                "train",
                str(pos_prefix),
                ids,
                pos,
                num_samples,
                1,
                4,
                123,
                pack_impl=pack_impl,
            )
        return pairwise_dataset.PairwiseDataset(
            "train",
            str(pos_prefix),
            ids,
            pos,
            neg,
            num_samples,
            4,
            123,
            pack_impl=pack_impl,
        )

    expected = (5 * num_samples - 1) // 4 if pack_impl == "packed" else num_samples
    # Keep the legacy exclusion for pack_until_overflow: its terminal mapping
    # is distinct from the complete packed/unpacked boundary arrays.
    if pack_impl == "pack_until_overflow":
        expected -= 1

    # Fresh indices followed by the same cached mmap indices.
    for dataset in (build(), build()):
        assert len(dataset) == expected
        assert len(dataset.sample_idx) == len(dataset.shuffle_idx) + 1
        if pack_impl == "pack_until_overflow":
            continue
        assert len(dataset) == len(dataset.shuffle_idx)
        loader = torch.utils.data.DataLoader(dataset, batch_size=1)
        batches = list(loader)
        assert len(batches) == expected
        last_index = dataset.shuffle_idx[-1]
        if pack_impl == "packed":
            stream = np.concatenate([documents[i] for i in dataset.doc_idx])
            expected_last = stream[4 * last_index : 4 * last_index + 5]
        else:
            expected_last = documents[dataset.doc_idx[last_index]]
        key = "text" if kind == "gpt2" else "pos"
        np.testing.assert_array_equal(batches[-1][key][0].numpy(), expected_last)
        if kind == "pairwise":
            np.testing.assert_array_equal(
                batches[-1]["neg"][0].numpy(), expected_last + 10000
            )
