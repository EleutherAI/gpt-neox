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
