"""Documents that normalize to no tokens must not break preprocessing."""

import json
import sys

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from megatron.data import indexed_dataset
from tools.datasets import preprocess_data, preprocess_data_with_mask


@pytest.mark.cpu
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("append_eod", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
def test_preprocess_empty_token_sequence(
    tmp_path, monkeypatch, masked, append_eod, workers
):
    # A nonempty source document can produce no tokens, for example a
    # whitespace-only string with the Whitespace pre-tokenizer.
    tokenizer = Tokenizer(
        models.WordLevel(
            {"<|endoftext|>": 0, "<unk>": 1, "alpha": 2, "beta": 3, "gamma": 4},
            unk_token="<unk>",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    vocab = tmp_path / "tokenizer.json"
    tokenizer.save(str(vocab))
    assert tokenizer.encode(" \t ").ids == []

    source = tmp_path / "data.jsonl"
    source.write_text(
        "".join(
            json.dumps({"text": text}) + "\n"
            for text in ["alpha beta", " \t ", "gamma beta"]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "out"
    args = [
        "--input",
        str(source),
        "--output-prefix",
        str(output),
        "--tokenizer-type",
        "HFTokenizer",
        "--vocab-file",
        str(vocab),
        "--workers",
        str(workers),
    ]
    if append_eod:
        args.append("--append-eod")

    if masked:
        args.extend(["--mask-before-token", "2"])
        monkeypatch.setattr(sys, "argv", ["preprocess_data_with_mask.py"] + args)
        preprocess_data_with_mask.main()
    else:
        preprocess_data.main(args)

    suffix = [0] if append_eod else []
    expected = [[2, 3] + suffix, [4, 3] + suffix]
    text = indexed_dataset.make_dataset(
        str(output) + "_text_document", "mmap", skip_warmup=True
    )
    assert [text[i].tolist() for i in range(len(text))] == expected
    assert text.doc_idx.tolist() == [0, 1, 1, 2]
    if masked:
        labels = indexed_dataset.make_dataset(
            str(output) + "_label_document", "mmap", skip_warmup=True
        )
        assert [labels[i].tolist() for i in range(len(labels))] == [
            [-100, 3] + suffix,
            [4, 3] + suffix,
        ]
        assert labels.doc_idx.tolist() == text.doc_idx.tolist()
