import numpy as np
import pytest

from megatron.data import indexed_dataset


@pytest.mark.cpu
@pytest.mark.parametrize("impl", ["cached", "mmap"])
def test_make_dataset_infers_index_format(tmp_path, impl):
    prefix = str(tmp_path / "tokens")
    builder = indexed_dataset.make_builder(prefix + ".bin", impl)
    tokens = np.array([1, 2, 3], dtype=builder.dtype)
    builder.add_item(tokens)
    builder.end_document()
    builder.finalize(prefix + ".idx")

    dataset = indexed_dataset.make_dataset(prefix, "infer", skip_warmup=True)
    if impl == "cached":
        dataset.prefetch([0])
    np.testing.assert_array_equal(dataset[0], tokens)


class _FakeAddedTokensTokenizer:
    vocab_size = 50257  # base BPE vocab_size < 65500

    def __len__(self):
        return 66257

    def get_vocab(self):
        return {"a": 0, "<|extra|>": 65757}


class _FakeSparseTokenizer:
    vocab_size = 32000

    def __len__(self):
        return 32005

    def get_vocab(self):
        return {"a": 0, "<|sparse_special|>": 70000}


@pytest.mark.cpu
def test_effective_vocab_size_accounts_for_added_and_sparse_tokens(tmp_path):
    added_tok = _FakeAddedTokensTokenizer()
    sparse_tok = _FakeSparseTokenizer()
    assert indexed_dataset.effective_vocab_size(added_tok) == 66257
    assert indexed_dataset.effective_vocab_size(sparse_tok) == 70001

    prefix = str(tmp_path / "added_tokens")
    builder = indexed_dataset.make_builder(
        prefix + ".bin",
        "mmap",
        vocab_size=indexed_dataset.effective_vocab_size(added_tok),
    )
    assert builder.dtype == np.int32
    builder.add_item(np.asarray([65757, 18435, 995], dtype=np.int64))
    builder.end_document()
    builder.finalize(prefix + ".idx")

    dataset = indexed_dataset.make_dataset(prefix, "mmap", skip_warmup=True)
    assert dataset[0].tolist() == [65757, 18435, 995]


@pytest.mark.cpu
@pytest.mark.parametrize("impl", ["cached", "mmap"])
@pytest.mark.parametrize("bad_tokens", [[65536, 1, 2], [-1, 5]])
def test_uint16_builder_rejects_out_of_range_token_ids(tmp_path, impl, bad_tokens):
    import torch

    prefix = str(tmp_path / f"overflow_{impl}")
    builder = (
        indexed_dataset.IndexedDatasetBuilder(prefix + ".bin", dtype=np.uint16)
        if impl == "cached"
        else indexed_dataset.make_builder(prefix + ".bin", impl, vocab_size=50257)
    )
    with pytest.raises(OverflowError):
        builder.add_item(np.asarray(bad_tokens, dtype=np.int64))
    with pytest.raises(OverflowError):
        builder.add_item(torch.tensor(bad_tokens, dtype=torch.int64))
