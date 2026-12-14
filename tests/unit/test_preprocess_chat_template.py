import json
import sys

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from megatron.data.indexed_dataset import make_dataset
from tools.datasets import preprocess_data_with_chat_template as preprocess


@pytest.mark.cpu
@pytest.mark.parametrize("no_mask", [False, True])
@pytest.mark.parametrize("with_reward", [False, True])
def test_chat_preprocessing_writes_labels(monkeypatch, tmp_path, no_mask, with_reward):
    vocab = {"[UNK]": 0, "</s>": 1, "user": 2, "assistant": 3, "hello": 4, "world": 5}
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="</s>"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' ' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    tokenizer_path = tmp_path / "tokenizer"
    tokenizer.save_pretrained(tokenizer_path)
    chat = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "world"},
    ]
    input_path = tmp_path / "chat.jsonl"
    input_path.write_text(
        json.dumps({"conversation": chat, "reward": True}) + "\n", encoding="utf-8"
    )
    output = tmp_path / "out"
    args = [
        "preprocess_data_with_chat_template.py",
        "--input",
        str(input_path),
        "--output-prefix",
        str(output),
        "--tokenizer-path",
        str(tokenizer_path),
        "--workers",
        "1",
    ]
    if no_mask:
        args.append("--no-mask")
    if with_reward:
        args.extend(["--reward-key", "reward", "--binary-reward"])
    monkeypatch.setattr(sys, "argv", args)
    preprocess.main()

    def read(suffix):
        dataset = make_dataset(f"{output}_conversation{suffix}_document", "mmap", True)
        return dataset[0].tolist()

    tokens, labels = read(""), read("_label")
    if no_mask:
        assert tokens == labels == tokenizer.apply_chat_template(chat)
    else:
        assert (
            len(tokens) == len(labels) and -100 in labels and vocab["world"] in labels
        )
    if with_reward:
        assert read("_reward") == [1]
