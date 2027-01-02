import json

import numpy as np
import pytest

from megatron.data import indexed_dataset
from tools.datasets import preprocess_data

DOCUMENTS = [
    {"text": "ignored", "title": "First", "body": "Alpha body"},
    {"text": "ignored", "title": "Second", "body": "Beta body"},
]


@pytest.mark.cpu
@pytest.mark.parametrize("workers", [1, 2])
def test_each_jsonl_key_is_tokenized_from_its_own_field(tmp_path, workers):
    input_file = tmp_path / "docs.jsonl"
    input_file.write_text(
        "".join(json.dumps(document) + "\n" for document in DOCUMENTS),
        encoding="utf-8",
    )
    prefix = tmp_path / "out"

    preprocess_data.main(
        [
            "--input",
            str(input_file),
            "--output-prefix",
            str(prefix),
            "--tokenizer-type",
            "CharLevelTokenizer",
            "--jsonl-keys",
            "title",
            "body",
            "--workers",
            str(workers),
        ]
    )

    for key in ("title", "body"):
        dataset = indexed_dataset.make_dataset(
            f"{prefix}_{key}_document", "mmap", skip_warmup=True
        )
        assert len(dataset) == len(DOCUMENTS)
        for index, document in enumerate(DOCUMENTS):
            expected = list(document[key].encode("utf-8"))
            np.testing.assert_array_equal(dataset[index], expected)
