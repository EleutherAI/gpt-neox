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

"""Save HF generation logits, then compare them to a NeoX generation from the same IDs."""

import argparse
import json
import os
import sys
from itertools import islice
from pathlib import Path

if __name__ == "__main__":
    # Both generation stages must override the container's TF32 setting before importing torch.
    os.environ["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def dataset_prompts(args):
    from datasets import load_dataset

    data = load_dataset(args.dataset, args.dataset_config, split=args.split)
    if args.text_field not in data.column_names:
        raise ValueError(
            f"Missing {args.text_field!r} in dataset columns {data.column_names}."
        )
    for row, example in enumerate(data.select_columns([args.text_field])):
        value = example[args.text_field]
        if value is None:
            continue
        if not isinstance(value, str):
            raise ValueError(
                f"Dataset row {row}: {args.text_field!r} must contain text."
            )
        if value.strip():
            yield row, value


def row_file(directory, row):
    return directory / f"row_{row:06d}.pt"


def write_json(path, records):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, indent=2))
    temporary.replace(path)


@torch.inference_mode()
def generate_hf(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.hf_model)
    model = AutoModelForCausalLM.from_pretrained(args.hf_model, torch_dtype=args.dtype)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    config = GenerationConfig(
        do_sample=False,
        max_new_tokens=args.max_new_tokens,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    if min(args.max_new_tokens, args.num_samples) < 1 or (
        args.max_prompt_tokens is not None and args.max_prompt_tokens < 1
    ):
        raise ValueError("Token budgets and sample count must be positive.")
    if args.dataset:
        output = args.output or Path("hf_samples")
        output.mkdir(parents=True, exist_ok=True)
        prompts = islice(dataset_prompts(args), args.num_samples)
    else:
        output = args.output or Path("hf_logits.pt")
        prompts = [(0, args.prompt)]

    samples = []
    for row, text in prompts:
        ids = tokenizer.encode(text)
        if args.max_prompt_tokens is not None:
            ids = ids[: args.max_prompt_tokens]
        if not ids:
            raise ValueError(f"Empty tokenized prompt at row {row}.")
        prompt = torch.tensor([ids], device=model.device)
        generated = model.generate(
            input_ids=prompt,
            attention_mask=torch.ones_like(prompt),
            generation_config=config,
            return_dict_in_generate=True,
            output_logits=True,
        )
        record = {
            "prompt_ids": ids,
            "token_ids": generated.sequences[0, len(ids) :].cpu(),
            "logits": torch.cat(generated.logits).float().cpu(),
            "eos_token_id": config.eos_token_id,
            "max_new_tokens": args.max_new_tokens,
        }
        torch.save(record, row_file(output, row) if args.dataset else output)
        samples.append({"row": row, "prompt_ids": ids})
    if args.dataset:
        if not samples:
            raise ValueError("No nonblank text rows in the selected dataset split.")
        # Workers only need the IDs. Rank zero reads the full reference logits to compare.
        index = {
            "dataset": args.dataset,
            "config": args.dataset_config,
            "split": args.split,
            "text_field": args.text_field,
            "model": args.hf_model,
            "revision": getattr(model.config, "_commit_hash", None),
            "dtype": str(model.dtype),
            "max_prompt_tokens": args.max_prompt_tokens,
            "max_new_tokens": args.max_new_tokens,
            "eos_token_id": config.eos_token_id,
            "samples": samples,
        }
        write_json(output / "samples.json", index)
    print(f"Saved HF logits for {len(samples)} prompt(s) to {output}")


def compare(reference, generated, atol):
    """Include the first differing greedy decision. Later rows have different inputs."""
    if reference["prompt_ids"] != generated["prompt_ids"]:
        raise ValueError("HF and NeoX received different prompt IDs.")
    expected, actual = reference["token_ids"], generated["token_ids"]
    steps = min(len(expected), len(actual))
    different = (expected[:steps] != actual[:steps]).nonzero()
    first_difference = None
    if len(different):
        steps = different[0].item() + 1
        first_difference = steps
    hf, neox = reference["logits"], generated["logits"]
    if (
        not steps
        or hf.ndim != 2
        or neox.ndim != 2
        or hf.size(1) != neox.size(1)
        or len(hf) != len(expected)
        or len(neox) != len(actual)
    ):
        raise ValueError(
            f"Incompatible generation logits: HF {hf.shape}, NeoX {neox.shape}."
        )
    diff = (hf[:steps] - neox[:steps]).abs()
    finite = torch.isfinite(diff).all().item()
    maximum = diff.max().item() if finite else None
    same_tokens = first_difference is None and len(expected) == len(actual)
    result = {
        "passed": same_tokens and finite and maximum <= atol,
        "same_tokens": same_tokens,
        "first_difference": first_difference,
        "hf_steps": len(expected),
        "neox_steps": len(actual),
        "aligned_steps": steps,
        "hf_token": int(expected[steps - 1]) if first_difference else None,
        "neox_token": int(actual[steps - 1]) if first_difference else None,
        "logit_count": diff.numel(),
        "max_abs": maximum,
        "mean_abs": diff.mean(dtype=torch.float64).item() if finite else None,
    }
    if first_difference and finite:
        i = steps - 1
        hf_id, neox_id = result["hf_token"], result["neox_token"]
        result["hf_gap"] = (hf[i, hf_id] - hf[i, neox_id]).item()
        result["neox_gap"] = (neox[i, neox_id] - neox[i, hf_id]).item()
    return result


def generate_neox(args):
    from megatron.text_generation_utils import stream_tokens
    from megatron.utils import setup_for_inference_or_eval

    dataset = args.reference.is_dir()
    output = args.output or Path("neox_samples" if dataset else "neox_logits.pt")
    if output.resolve() == args.reference.resolve():
        raise ValueError("Use separate paths for HF and NeoX logits.")
    if dataset:
        reference = json.loads((args.reference / "samples.json").read_text())
        samples = reference["samples"]
    else:
        reference = torch.load(args.reference, map_location="cpu", weights_only=True)
        samples = [{"row": 0, "prompt_ids": reference["prompt_ids"]}]
    model, config = setup_for_inference_or_eval(
        config_files=args.neox_config,
        overwrite_values=dict(
            return_logits=True,
            train_micro_batch_size_per_gpu=1,
            gradient_accumulation_steps=1,
            train_batch_size=None,
            global_num_gpus=int(os.environ["WORLD_SIZE"]),
            train_iters=1,  # NeoX constructs a dummy LR scheduler during inference setup.
        ),
    )
    context_limit = config.seq_length
    if config.tokenizer.eod is None:
        raise ValueError(
            "Set tokenizer_eod_token in the NeoX config to the tokenizer's EOS token."
        )
    eos = reference["eos_token_id"]
    stop_ids = [eos] if isinstance(eos, int) else eos or []
    budget = reference["max_new_tokens"]
    writer = torch.distributed.get_rank() == 0
    if writer and dataset:
        output.mkdir(parents=True, exist_ok=True)
    results = []
    for sample in samples:
        row, prompt = sample["row"], sample["prompt_ids"]
        if len(prompt) + budget > context_limit:
            raise ValueError(f"Row {row} exceeds NeoX seq_length {context_limit}.")
        # stream_tokens allocates its causal mask at seq_length.
        config.seq_length = len(prompt) + budget
        for tokens, start, _, logits, _ in stream_tokens(
            config,
            model,
            [prompt],
            maximum_tokens=budget,
            eos_token_id=-1,
            stop_tokens=[[token] for token in stop_ids],
            temperature=0.0,
        ):
            pass
        if writer:
            start = start.item()
            generated = {
                "prompt_ids": tokens[0, :start].tolist(),
                "token_ids": tokens[0, start : start + len(logits)].cpu(),
                "logits": logits.cpu(),
            }
            torch.save(generated, row_file(output, row) if dataset else output)
            hf = (
                torch.load(
                    row_file(args.reference, row), map_location="cpu", weights_only=True
                )
                if dataset
                else reference
            )
            result = {"row": row, **compare(hf, generated, args.atol)}
            results.append(result)
            if not dataset or not result["passed"]:
                print(json.dumps(result), flush=True)
    if writer:
        if dataset:
            write_json(output / "comparisons.json", results)
        passed = sum(r["passed"] for r in results)
        print(f"{passed}/{len(samples)} samples passed; saved NeoX logits to {output}.")
        if passed != len(samples):
            raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    hf = stages.add_parser(
        "hf", help="Save greedy HF token IDs and raw per-step logits."
    )
    hf.add_argument("--hf-model", required=True)
    hf.add_argument(
        "--tokenizer", help="HF tokenizer if stored separately from the model."
    )
    inputs = hf.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--dataset", help="Hugging Face dataset ID.")
    hf.add_argument("--dataset-config")
    hf.add_argument("--split", default="test")
    hf.add_argument("--text-field", default="text")
    hf.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Use the first N nonblank dataset rows.",
    )
    hf.add_argument(
        "--max-prompt-tokens",
        type=int,
        help="Use at most this many leading prompt tokens.",
    )
    hf.add_argument("--max-new-tokens", type=int, default=8)
    hf.add_argument(
        "--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto"
    )
    hf.add_argument(
        "--output",
        type=Path,
        help="One .pt file for a prompt or a directory for a dataset.",
    )
    hf.set_defaults(run=generate_hf)
    neox = stages.add_parser(
        "neox", help="Run with torchrun to save and compare NeoX generation logits."
    )
    neox.add_argument(
        "--neox-config",
        required=True,
        nargs="+",
        help="NeoX YAML with load and tokenizer settings.",
    )
    neox.add_argument("--reference", type=Path, default=Path("hf_logits.pt"))
    neox.add_argument("--output", type=Path)
    neox.add_argument(
        "--atol", type=float, default=0.1, help="Maximum absolute difference per logit."
    )
    neox.set_defaults(run=generate_neox)
    args = parser.parse_args()
    print(
        f"{args.stage} rank {os.environ.get('RANK', '0')} "
        f"CUDA matmul allow_tf32={torch.backends.cuda.matmul.allow_tf32}",
        flush=True,
    )
    args.run(args)


if __name__ == "__main__":
    main()
