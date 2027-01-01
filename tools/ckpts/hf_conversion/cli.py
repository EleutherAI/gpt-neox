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

"""Command line for NeoX <-> HF conversion.

Export a NeoX checkpoint:
    python tools/ckpts/hf_convert.py export --architecture llama \\
        --config configs/my_model.yml --input_dir checkpoints/global_step1000 \\
        --output_dir hf_model

Import an HF model (writes a checkpoint plus neox_config.yml):
    python tools/ckpts/hf_convert.py import --model meta-llama/Llama-3.2-1B \\
        --output_dir checkpoints/llama32_1b --tp 2

List the supported architectures:
    python tools/ckpts/hf_convert.py list
"""

import argparse
import os
import sys
import warnings

from .archs import FAMILIES
from .config import NeoXConfig
from .convert import DTYPES, checkpoint_dtype, export_to_hf, import_from_hf


def _special_token_ids(cfg: NeoXConfig):
    """NeoX's end-of-document id, via megatron's tokenizer when it can be imported."""
    try:
        from megatron.tokenizer import build_tokenizer
    except ImportError:
        return None

    class TokenizerArgs:
        rank = 0
        make_vocab_size_divisible_by = cfg.get("make_vocab_size_divisible_by")
        model_parallel_size = cfg.get("model_parallel_size", 1)
        vocab_file = cfg.get("vocab_file", None)
        merge_file = cfg.get("merge_file", None)
        tokenizer_type = cfg.get("tokenizer_type", "GPT2BPETokenizer")
        tokenizer_eod_token = cfg.get("tokenizer_eod_token", None)

    try:
        return build_tokenizer(TokenizerArgs()).eod
    except Exception as e:  # tokenizer files missing, etc.
        warnings.warn(
            f"Couldn't build the NeoX tokenizer ({e}); leaving bos/eos ids unset."
        )
        return None


def _save_tokenizer(cfg: NeoXConfig, args) -> None:
    vocab_file = cfg.get("vocab_file", None)
    tokenizer = None
    if args.vocab_is_hf_tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(os.path.dirname(vocab_file))
    elif cfg.get("tokenizer_type", None) == "HFTokenizer":
        from transformers import PreTrainedTokenizerFast

        tokenizer = PreTrainedTokenizerFast(tokenizer_file=vocab_file)
    if tokenizer is None:
        print("Tokenizer type has no HF equivalent here; not saving a tokenizer.")
        return
    if args.pad_token_id != -1:
        tokenizer.pad_token_id = args.pad_token_id
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved tokenizer to {args.output_dir}")


def cmd_export(args) -> None:
    cfg = NeoXConfig.from_yaml(args.config)
    if args.precision == "auto":
        dtype = checkpoint_dtype(cfg)
    else:
        dtype = DTYPES[args.precision]

    hf_config = export_to_hf(
        args.input_dir, cfg, args.output_dir, args.architecture, dtype
    )

    eod = _special_token_ids(cfg)
    if eod is not None or args.pad_token_id != -1:
        if eod is not None:
            hf_config.bos_token_id = hf_config.eos_token_id = eod
        if args.pad_token_id != -1:
            hf_config.pad_token_id = args.pad_token_id
        hf_config.save_pretrained(args.output_dir)
    if cfg.get("train_impl") == "rm" and args.pad_token_id == -1:
        warnings.warn(
            "Reward models need --pad-token-id for HF to find the last token."
        )
    if not args.no_save_tokenizer:
        _save_tokenizer(cfg, args)
    print(f"Saved {hf_config.architectures[0]} to {args.output_dir}")


def cmd_import(args) -> None:
    dtype = None if args.precision == "auto" else DTYPES[args.precision]
    neox_args = import_from_hf(
        args.model,
        args.output_dir,
        tp=args.tp,
        layout=args.layout,
        architecture=args.architecture,
        dtype=dtype,
        save_tokenizer=not args.no_save_tokenizer,
        ignore_hf_fields=args.ignore_hf_fields,
    )
    print(
        f"Wrote a {neox_args['num_layers']}-layer NeoX checkpoint (tp={args.tp}, {args.layout}) "
        f"and {os.path.join(args.output_dir, 'neox_config.yml')}."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert between NeoX and Hugging Face checkpoints."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="NeoX checkpoint -> HF model")
    exp.add_argument(
        "--architecture",
        required=True,
        help="Target HF family, e.g. neox, llama, mistral",
    )
    exp.add_argument(
        "--config",
        nargs="+",
        required=True,
        help="NeoX YAML config(s) the model was trained with",
    )
    exp.add_argument(
        "--input_dir",
        required=True,
        help="NeoX checkpoint, e.g. checkpoints/global_step1000",
    )
    exp.add_argument("--output_dir", required=True)
    exp.add_argument("--precision", default="auto", choices=["auto", *DTYPES])
    exp.add_argument("--no_save_tokenizer", action="store_true")
    exp.add_argument(
        "--vocab-is-hf-tokenizer", dest="vocab_is_hf_tokenizer", action="store_true"
    )
    exp.add_argument("--pad-token-id", dest="pad_token_id", type=int, default=-1)
    exp.set_defaults(func=cmd_export)

    imp = sub.add_parser("import", help="HF model -> NeoX checkpoint and config")
    imp.add_argument("--model", required=True, help="HF hub id or local directory")
    imp.add_argument(
        "--output_dir", required=True, help="Becomes the NeoX `load` directory"
    )
    imp.add_argument(
        "--tp", type=int, default=1, help="Tensor-parallel size to shard for"
    )
    imp.add_argument(
        "--layout",
        default="sequential",
        choices=["sequential", "pipeline"],
        help="sequential for pipe_parallel_size 0, pipeline for >= 1",
    )
    imp.add_argument(
        "--architecture",
        default=None,
        help="Override the family chosen from config.json",
    )
    imp.add_argument("--precision", default="auto", choices=["auto", *DTYPES])
    imp.add_argument("--no_save_tokenizer", action="store_true")
    imp.add_argument(
        "--ignore-hf-fields",
        dest="ignore_hf_fields",
        nargs="+",
        default=[],
        help="config.json fields to accept although the HF config class doesn't "
        "define them; check first that they don't change the model",
    )
    imp.set_defaults(func=cmd_import)

    lst = sub.add_parser("list", help="List supported architectures")
    lst.set_defaults(func=lambda _: print("\n".join(sorted(FAMILIES))))
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
