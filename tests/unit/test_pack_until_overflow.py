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

from megatron.data import gpt2_dataset, indexed_dataset
from megatron.data.gpt2_dataset import GPT2Dataset


@pytest.fixture
def single_process(monkeypatch):
    """Build index mappings without a CUDA process group."""
    torch = gpt2_dataset.torch
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda **kwargs: 1)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "LongTensor", lambda values: np.array(values))
    monkeypatch.setattr(gpt2_dataset.mpu, "get_io_parallel_group", lambda: None)


def _write_corpus(prefix, documents):
    builder = indexed_dataset.make_builder(prefix + ".bin", "mmap")
    for document in documents:
        builder.add_item(np.asarray(document, dtype=np.int32))
        builder.end_document()
    builder.finalize(prefix + ".idx")
    return indexed_dataset.make_dataset(prefix, "mmap", skip_warmup=True)


def _build(prefix, data, num_samples, seed, label_dataset=None):
    return GPT2Dataset(
        name="train",
        data_prefix=prefix,
        documents=np.arange(len(data.sizes), dtype=np.int32),
        indexed_dataset=data,
        num_samples=num_samples,
        num_epochs=None,
        seq_length=8,
        seed=seed,
        pack_impl="pack_until_overflow",
        allow_chopped=False,
        label_dataset=label_dataset,
    )


@pytest.mark.cpu
@pytest.mark.parametrize("seed", range(6))
def test_skipping_last_document_of_a_pass_wraps(tmp_path, single_process, seed):
    # Document 2 is longer than seq_length + 1, so it is skipped with
    # allow_chopped=False. Whenever it is the last document of a shuffled pass,
    # building the index must move on to the next pass instead of reading past it.
    prefix = str(tmp_path / f"corpus_{seed}")
    data = _write_corpus(prefix, [[1, 2, 3], [4, 5, 6], list(range(1, 40))])

    dataset = _build(prefix, data, num_samples=4, seed=seed)

    assert len(dataset.sample_idx) == 5
    assert set(np.asarray(dataset.doc_idx).tolist()) == {0, 1}


@pytest.mark.cpu
def test_skipping_masked_label_document_wraps(tmp_path, single_process):
    # Same for a document whose labels are all -100.
    prefix = str(tmp_path / "corpus")
    data = _write_corpus(prefix, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    labels = _write_corpus(str(tmp_path / "labels"), [[1, 2, 3], [4, 5, 6], [-100] * 3])

    for seed in range(6):
        dataset = _build(prefix, data, num_samples=4, seed=seed, label_dataset=labels)
        assert set(np.asarray(dataset.doc_idx).tolist()) == {0, 1}


@pytest.mark.cpu
def test_no_usable_documents_raises(tmp_path, single_process):
    prefix = str(tmp_path / "corpus")
    data = _write_corpus(prefix, [list(range(1, 40)), list(range(1, 30))])

    with pytest.raises(ValueError, match="No usable documents"):
        _build(prefix, data, num_samples=2, seed=1234)
