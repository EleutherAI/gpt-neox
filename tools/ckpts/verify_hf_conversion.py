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

"""Check a NeoX <-> HF conversion on a real model and real text.

Not part of the test suite or CI: run it by hand, on the hardware the model
needs. It works in both directions.

Import (start from an HF model):

    python tools/ckpts/verify_hf_conversion.py --hf-model Qwen/Qwen2.5-0.5B \\
        --data hf:wikitext:wikitext-2-raw-v1:test --tp 1 2

Export (start from your NeoX checkpoint and the config it was trained with):

    python tools/ckpts/verify_hf_conversion.py --architecture llama \\
        --neox-checkpoint checkpoints/global_step1000 --neox-config configs/my_model.yml \\
        --tokenizer meta-llama/Llama-3.2-1B --data my_eval_text.jsonl

Checks (--checks, default both):

  roundtrip  Import: HF -> NeoX -> HF at each --tp and --layout.
             Export: NeoX -> HF -> NeoX -> HF.
             Every weight must come back bit-identical, and so must the logits.
  neox       Load the NeoX checkpoint into NeoX's own model code, run it next to
             the HF model on the same tokens, and compare logits, top-1
             agreement, loss and KL. This catches mistakes the round trip can't:
             a mapping that's wrong both ways still round-trips. Needs NeoX's
             training environment (DeepSpeed etc.); TP > 1 starts one process
             per rank (on GPUs, one GPU per rank).

--data takes a text file, a .jsonl file (field --text-field), hf:NAME[:CONFIG[:SPLIT]]
for a Hugging Face dataset (needs `datasets`), or "sample" (this repo's README,
for a quick offline check). Texts are tokenized, joined with EOS and cut into
--num-sequences sequences of --seq-length tokens.

Prints a table and writes a JSON report (--report). Exits 1 if any check fails.
"""

import argparse
import contextlib
import glob
import json
import math
import os
import shutil
import socket
import sys
import tempfile
import traceback
from typing import Any, Dict, List, Optional

import torch

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
)
sys.path.insert(0, REPO_ROOT)

import transformers  # noqa: E402

from tools.ckpts.hf_conversion import (  # noqa: E402
    NeoXConfig,
    export_to_hf,
    get_spec,
    import_from_hf,
)
from tools.ckpts.hf_conversion import checkpoint as ckpt  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}
NEOX_PRECISION = {"fp32": "fp32", "bf16": "bfloat16", "fp16": "fp16"}

# Default pass thresholds for the neox check, per dtype: minimum top-1 agreement
# and maximum |loss difference| in nats/token. Override with --min-top1 / --max-loss-diff.
DEFAULT_THRESHOLDS = {"fp32": (0.999, 1e-3), "bf16": (0.98, 2e-2), "fp16": (0.99, 1e-2)}

# In bf16/fp16, a token whose top two logits are within rounding error of each
# other can flip between models without anything being wrong. Top-1 agreement
# for the verdict only counts tokens whose top-two margin (in the reference)
# exceeds this. Override with --top1-margin.
DEFAULT_TOP1_MARGIN = {"fp32": 0.0, "bf16": 0.1, "fp16": 0.05}


# --- data -------------------------------------------------------------------


def load_texts(data: str, text_field: str, max_docs: int) -> List[str]:
    if data == "sample":
        with open(os.path.join(REPO_ROOT, "README.md")) as f:
            return [f.read()]
    if data.startswith("hf:"):
        try:
            import datasets
        except ImportError:
            sys.exit("--data hf:... needs the `datasets` package: pip install datasets")
        name, *rest = data[3:].split(":")
        config = rest[0] if rest else None
        split = rest[1] if len(rest) > 1 else "test"
        ds = datasets.load_dataset(name, config, split=split)
        texts = [t for t in ds[text_field] if t and t.strip()]
        return texts[:max_docs]
    if data.endswith(".jsonl"):
        texts = []
        with open(data) as f:
            for line in f:
                if line.strip():
                    texts.append(json.loads(line)[text_field])
                if len(texts) >= max_docs:
                    break
        return texts
    with open(data) as f:
        return [f.read()]


def make_sequences(
    tokenizer, texts: List[str], seq_length: int, num_sequences: int, vocab_size: int
) -> torch.Tensor:
    """[num_sequences, seq_length] token ids: texts joined with EOS, cut into sequences."""
    if tokenizer is None:
        print("  no tokenizer: using random token ids instead of --data")
        g = torch.Generator().manual_seed(0)
        return torch.randint(0, vocab_size, (num_sequences, seq_length), generator=g)
    eos = tokenizer.eos_token_id
    ids: List[int] = []
    needed = seq_length * num_sequences
    for text in texts:
        ids += tokenizer(text, add_special_tokens=False)["input_ids"]
        if eos is not None:
            ids.append(eos)
        if len(ids) >= needed:
            break
    n = len(ids) // seq_length
    if n == 0:
        sys.exit(
            f"--data gave {len(ids)} tokens, fewer than one sequence of {seq_length}"
        )
    if n < num_sequences:
        print(
            f"  --data has enough text for {n} sequences of {seq_length} tokens, not {num_sequences}"
        )
    n = min(n, num_sequences)
    return torch.tensor(ids[: n * seq_length]).view(n, seq_length)


def load_tokenizer(source: Optional[str], neox_cfg: Optional[NeoXConfig] = None):
    if source:
        try:
            return transformers.AutoTokenizer.from_pretrained(source)
        except (OSError, ValueError) as e:
            print(f"  couldn't load a tokenizer from {source}: {e}")
            return None
    if neox_cfg is not None and neox_cfg.get("tokenizer_type", None) == "HFTokenizer":
        return transformers.PreTrainedTokenizerFast(
            tokenizer_file=neox_cfg.get("vocab_file")
        )
    return None


# --- comparing logits -------------------------------------------------------


class LogitStats:
    """Accumulates how far a model's logits are from a reference model's."""

    def __init__(self, top1_margin: float = 0.0):
        self.top1_margin = top1_margin
        self.clear_tokens = 0  # reference top-two margin above top1_margin
        self.clear_agree = 0
        self.tokens = 0
        self.max_abs = 0.0
        self.sum_abs = 0.0
        self.top1_agree = 0
        self.ref_nll = 0.0
        self.other_nll = 0.0
        self.kl = 0.0
        self.max_abs_logit = 0.0
        self.loss_tokens = 0  # predicted tokens: all but the first of each sequence

    def update(self, ref: torch.Tensor, other: torch.Tensor, ids: torch.Tensor) -> None:
        vocab = min(ref.shape[-1], other.shape[-1])  # NeoX may pad the vocab
        ref, other = ref[..., :vocab].float(), other[..., :vocab].float()
        diff = (ref - other).abs()
        self.max_abs = max(self.max_abs, diff.max().item())
        self.sum_abs += diff.mean(-1).sum().item()
        self.max_abs_logit = max(self.max_abs_logit, ref.abs().max().item())
        agree = ref.argmax(-1) == other.argmax(-1)
        self.top1_agree += agree.sum().item()
        top2 = ref.topk(2, dim=-1).values
        clear = (top2[..., 0] - top2[..., 1]) > self.top1_margin
        self.clear_tokens += clear.sum().item()
        self.clear_agree += (agree & clear).sum().item()
        ref_logp, other_logp = ref.log_softmax(-1), other.log_softmax(-1)
        self.kl += (ref_logp.exp() * (ref_logp - other_logp)).sum(-1).sum().item()
        # next-token loss on the sequence itself
        targets = ids[:, 1:].to(ref.device)
        self.ref_nll -= ref_logp[:, :-1].gather(-1, targets.unsqueeze(-1)).sum().item()
        self.other_nll -= (
            other_logp[:, :-1].gather(-1, targets.unsqueeze(-1)).sum().item()
        )
        self.tokens += ids.shape[0] * ids.shape[1]
        self.loss_tokens += ids.shape[0] * (ids.shape[1] - 1)

    def summary(self) -> Dict[str, float]:
        ref_loss = self.ref_nll / self.loss_tokens
        other_loss = self.other_nll / self.loss_tokens
        return {
            "tokens": self.tokens,
            "max_abs_logit_diff": self.max_abs,
            "mean_abs_logit_diff": self.sum_abs / self.tokens,
            "max_abs_logit": self.max_abs_logit,
            "top1_agreement": self.top1_agree / self.tokens,
            "top1_margin": self.top1_margin,
            "top1_agreement_clear": (
                self.clear_agree / self.clear_tokens if self.clear_tokens else None
            ),
            "clear_token_fraction": self.clear_tokens / self.tokens,
            "ref_loss": ref_loss,
            "loss": other_loss,
            "loss_diff": abs(ref_loss - other_loss),
            "ref_ppl": math.exp(ref_loss),
            "ppl": math.exp(other_loss),
            "mean_kl": self.kl / self.tokens,
        }


@torch.no_grad()
def hf_logits(model, ids: torch.Tensor) -> torch.Tensor:
    return model(ids.to(model.device)).logits


def compare_hf_models(
    reference, other, sequences: torch.Tensor, batch_size: int
) -> Dict[str, Any]:
    stats = LogitStats()
    for batch in sequences.split(batch_size):
        stats.update(hf_logits(reference, batch), hf_logits(other, batch), batch)
    return stats.summary()


def compare_weights(
    a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]
) -> Dict[str, Any]:
    differing = sorted(
        k
        for k in set(a) | set(b)
        if k not in a
        or k not in b
        or a[k].shape != b[k].shape
        or not torch.equal(a[k], b[k])
    )
    return {
        "tensors": len(a),
        "differing": differing[:10],
        "num_differing": len(differing),
    }


def load_hf(path: str, dtype: torch.dtype, device: str):
    model = transformers.AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
    return model.to(device).eval()


# --- NeoX's own model, in one process per tensor-parallel rank ----------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _neox_state_dict(
    checkpoint_dir: str, rank: int, num_layers: int
) -> Dict[str, torch.Tensor]:
    """One rank's weights as "sequential.<module>.<name>", from either checkpoint layout."""
    source = ckpt.NeoXCheckpoint(checkpoint_dir)
    state = {}
    for idx in range(num_layers + 5):
        for key, value in source.module(idx)[rank].items():
            state[f"sequential.{idx}.{key}"] = value
    return state


def _neox_worker(rank: int, job: Dict[str, Any]) -> None:
    """Build NeoX's model for one TP rank, run it next to HF (on rank 0), compare."""
    tp, use_cuda = job["tp"], job["device"] == "cuda"
    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(tp),
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(job["port"]),
    )
    result: Dict[str, Any] = {}
    # NeoX prints a lot while building the model; keep it out of the table
    log_path = f"{job['result']}.rank{rank}.log"
    log = open(log_path, "w")
    sys.stdout = sys.stderr = log
    os.dup2(log.fileno(), 1)  # also catch what subprocesses and C code print
    os.dup2(log.fileno(), 2)
    try:
        if use_cuda:
            torch.cuda.set_device(rank)
        import deepspeed
        from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology

        deepspeed.init_distributed(
            dist_backend="nccl" if use_cuda else "gloo", auto_mpi_discovery=False
        )
        from megatron import mpu
        from megatron.model import GPT2ModelPipe
        from megatron.neox_arguments import NeoXArgs

        cfg = dict(job["neox_args"])
        # Weights are loaded by hand below; what NeoX would otherwise read from
        # disk (data, tokenizer, checkpoints) isn't needed.
        for key in (
            "load",
            "save",
            "finetune",
            "vocab_file",
            "merge_file",
            "fp16",
            "bf16",
        ):
            cfg.pop(key, None)
        cfg.update(
            tokenizer_type="CharLevelTokenizer",  # not built; padded_vocab_size is set below
            precision=NEOX_PRECISION[job["dtype"]],
            model_parallel_size=tp,
            pipe_parallel_size=0,  # the sequential model, whatever the checkpoint layout
            num_gpus=tp,
            global_num_gpus=tp,
            train_micro_batch_size_per_gpu=job["batch_size"],
            gradient_accumulation_steps=1,
            train_batch_size=job["batch_size"],
            hidden_dropout=0.0,
            attention_dropout=0.0,
            use_cpu_initialization=True,
        )
        if job["neox_attention"]:
            cfg["attention_config"] = [[[job["neox_attention"]], cfg["num_layers"]]]
        args = NeoXArgs.from_dict(cfg)
        args.update_value("padded_vocab_size", job["padded_vocab_size"])
        mpu.initialize_model_parallel(tp)
        if use_cuda:
            mpu.model_parallel_cuda_manual_seed(1234)
        else:  # no dropout runs, so the CUDA RNG tracker isn't needed
            mpu.get_cuda_rng_tracker().fork = lambda *a, **k: contextlib.nullcontext()

        topology = PipeModelDataParallelTopology(num_pp=1, num_mp=tp, num_dp=1)
        model = GPT2ModelPipe(
            neox_args=args,
            num_tokentypes=0,
            parallel_output=False,
            topology=topology,
            use_cache=False,
        ).to_sequential()
        state = _neox_state_dict(job["neox_checkpoint"], rank, cfg["num_layers"])
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if not ckpt.IGNORABLE_KEY_RE.search(k)]
        if missing or unexpected:
            raise RuntimeError(
                f"NeoX model and checkpoint disagree: missing={missing} unexpected={unexpected}"
            )
        device = f"cuda:{rank}" if use_cuda else "cpu"
        model = model.to(device=device, dtype=DTYPES[job["dtype"]]).eval()

        hf = (
            load_hf(job["hf_model"], DTYPES[job["dtype"]], job["hf_device"])
            if rank == 0
            else None
        )
        sequences = torch.load(job["sequences"])
        stats = LogitStats(job["top1_margin"])
        seq_len = sequences.shape[1]
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        mask = torch.tril(torch.ones(1, 1, seq_len, seq_len, device=device)) < 0.5
        with torch.no_grad():
            for batch in sequences.split(job["batch_size"]):
                ids = batch.to(device)
                out = model((ids, position_ids.expand_as(ids), mask))
                neox_logits = out[0] if isinstance(out, tuple) else out
                if rank == 0:
                    stats.update(hf_logits(hf, batch), neox_logits.to(hf.device), batch)
        if rank == 0:
            result = stats.summary()
    except Exception as e:  # report it in the table rather than crash the run
        traceback.print_exc()
        result = {"error": f"{type(e).__name__}: {e} (log: {log_path})"}
    log.flush()
    if rank == 0 or "error" in result:
        with open(job["result"] + (f".rank{rank}" if rank else ""), "w") as f:
            json.dump(result, f)


def run_neox_check(
    neox_checkpoint: str,
    neox_args: Dict[str, Any],
    hf_model: str,
    sequences: torch.Tensor,
    tp: int,
    opts,
    workdir: str,
) -> Dict[str, Any]:
    seq_path = os.path.join(workdir, "sequences.pt")
    torch.save(sequences, seq_path)
    embedding = ckpt.NeoXCheckpoint(neox_checkpoint).module(ckpt.EMBEDDING)
    padded_vocab = sum(r["word_embeddings.weight"].shape[0] for r in embedding)
    job = {
        "tp": tp,
        "device": opts.device,
        "hf_device": opts.hf_device or ("cuda:0" if opts.device == "cuda" else "cpu"),
        "dtype": opts.dtype,
        "port": _free_port(),
        "neox_args": neox_args,
        "neox_checkpoint": neox_checkpoint,
        "padded_vocab_size": padded_vocab,
        "neox_attention": opts.neox_attention,
        "hf_model": hf_model,
        "sequences": seq_path,
        "batch_size": opts.batch_size,
        "top1_margin": (
            opts.top1_margin
            if opts.top1_margin is not None
            else DEFAULT_TOP1_MARGIN[opts.dtype]
        ),
        "result": os.path.join(workdir, f"neox_tp{tp}.json"),
    }
    cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)  # megatron's args module runs `git describe` on import
        import deepspeed  # noqa: F401
        import megatron  # noqa: F401
    except Exception as e:
        return {
            "skipped": f"NeoX's environment isn't importable here ({type(e).__name__}: {e})"
        }
    finally:
        os.chdir(cwd)
    try:
        torch.multiprocessing.start_processes(
            _neox_worker, args=(job,), nprocs=tp, start_method="spawn"
        )
    except Exception as e:  # a worker died without writing its result
        logs = sorted(glob.glob(job["result"] + "*.log"))
        return {"error": f"a NeoX worker crashed ({e}); logs: {logs}"}
    results = [
        json.load(open(p))
        for p in sorted(glob.glob(job["result"] + "*"))
        if not p.endswith(".log")
    ]
    errors = [r for r in results if "error" in r]
    result = errors[0] if errors else results[0]
    width = neox_args.get("sliding_window_width")
    attention = opts.neox_attention or str(neox_args.get("attention_config", "global"))
    if (
        width is not None
        and sequences.shape[1] > width + 1
        and "flash" not in attention
    ):
        result["note"] = (
            f"NeoX applies sliding_window_width={width} only with flash attention, and these "
            f"sequences are longer than the window: rerun with --neox-attention flash, "
            f"or --seq-length {width + 1}"
        )
    return result


# --- the two directions -------------------------------------------------------


def verify_import(
    opts, sequences_for, results: List[Dict[str, Any]], workdir: str
) -> None:
    dtype = DTYPES[opts.dtype]
    hf_config = transformers.AutoConfig.from_pretrained(opts.hf_model)
    reference = load_hf(opts.hf_model, dtype, opts.hf_device or opts.device)
    tokenizer = load_tokenizer(opts.tokenizer or opts.hf_model)
    sequences = sequences_for(tokenizer, hf_config.vocab_size)
    for tp in opts.tp:
        for layout in opts.layouts:
            neox_dir = os.path.join(workdir, f"neox_tp{tp}_{layout}")
            row = {"direction": "import", "tp": tp, "layout": layout}
            try:
                neox_args = import_from_hf(
                    opts.hf_model,
                    neox_dir,
                    tp=tp,
                    layout=layout,
                    dtype=dtype,
                    save_tokenizer=False,
                    ignore_hf_fields=opts.ignore_hf_fields,
                )
            except Exception as e:
                results.append(
                    {**row, "check": "import", "error": f"{type(e).__name__}: {e}"}
                )
                continue
            ckpt_dir = os.path.join(neox_dir, "global_step0")
            if "roundtrip" in opts.checks:
                out = os.path.join(workdir, f"hf_tp{tp}_{layout}")
                spec = get_spec(hf_config.architectures[0])
                export_to_hf(ckpt_dir, NeoXConfig(neox_args), out, spec.name, dtype)
                back = load_hf(out, dtype, opts.hf_device or opts.device)
                results.append(
                    {
                        **row,
                        "check": "roundtrip",
                        "weights": compare_weights(
                            reference.state_dict(), back.state_dict()
                        ),
                        **compare_hf_models(
                            reference, back, sequences, opts.batch_size
                        ),
                    }
                )
                del back
            if "neox" in opts.checks and layout == opts.layouts[0]:
                results.append(
                    {
                        **row,
                        "check": "neox",
                        **run_neox_check(
                            ckpt_dir,
                            neox_args,
                            opts.hf_model,
                            sequences,
                            tp,
                            opts,
                            workdir,
                        ),
                    }
                )


def verify_export(
    opts, sequences_for, results: List[Dict[str, Any]], workdir: str
) -> None:
    dtype = DTYPES[opts.dtype]
    cfg = NeoXConfig.from_yaml(opts.neox_config)
    source = ckpt.NeoXCheckpoint(opts.neox_checkpoint)
    tp = source.tp_size
    row = {"direction": "export", "tp": tp, "layout": source.layout}
    del source
    exported = os.path.join(workdir, "hf_exported")
    export_to_hf(opts.neox_checkpoint, cfg, exported, opts.architecture, dtype)
    reference = load_hf(exported, dtype, opts.hf_device or opts.device)
    tokenizer = load_tokenizer(opts.tokenizer, cfg)
    sequences = sequences_for(tokenizer, reference.config.vocab_size)
    if "roundtrip" in opts.checks:
        reimported = os.path.join(workdir, "neox_reimported")
        neox_args = import_from_hf(
            exported,
            reimported,
            tp=tp,
            layout=row["layout"],
            dtype=dtype,
            save_tokenizer=False,
        )
        again = os.path.join(workdir, "hf_again")
        export_to_hf(
            os.path.join(reimported, "global_step0"),
            NeoXConfig(neox_args),
            again,
            opts.architecture,
            dtype,
        )
        back = load_hf(again, dtype, opts.hf_device or opts.device)
        results.append(
            {
                **row,
                "check": "roundtrip",
                "weights": compare_weights(reference.state_dict(), back.state_dict()),
                **compare_hf_models(reference, back, sequences, opts.batch_size),
            }
        )
        del back
    if "neox" in opts.checks:
        results.append(
            {
                **row,
                "check": "neox",
                **run_neox_check(
                    opts.neox_checkpoint,
                    cfg.values,
                    exported,
                    sequences,
                    tp,
                    opts,
                    workdir,
                ),
            }
        )


# --- verdicts and the report ---------------------------------------------------


def verdict(result: Dict[str, Any], opts) -> str:
    if "skipped" in result:
        return "SKIP"
    if "error" in result:
        return "ERROR"
    if result["check"] == "roundtrip":
        exact = (
            result["weights"]["num_differing"] == 0
            and result["max_abs_logit_diff"] == 0.0
        )
        return "PASS" if exact else "FAIL"
    min_top1, max_loss_diff = DEFAULT_THRESHOLDS[opts.dtype]
    min_top1 = opts.min_top1 if opts.min_top1 is not None else min_top1
    max_loss_diff = (
        opts.max_loss_diff if opts.max_loss_diff is not None else max_loss_diff
    )
    top1 = result["top1_agreement_clear"]
    top1_ok = top1 is None or top1 >= min_top1  # None: no token had a clear margin
    ok = top1_ok and result["loss_diff"] <= max_loss_diff
    return "PASS" if ok else "FAIL"


def print_table(results: List[Dict[str, Any]]) -> None:
    header = f"{'check':10s} {'dir':7s} {'tp':>3s} {'layout':10s} {'verdict':7s} {'max|dlogit|':>12s} {'mean|dlogit|':>13s} {'top1':>8s} {'loss ref':>9s} {'loss':>9s} {'KL':>10s}"
    print("\n" + header + "\n" + "-" * len(header))
    for r in results:
        head = f"{r['check']:10s} {r['direction']:7s} {r['tp']:>3d} {r['layout']:10s} {r['verdict']:7s}"
        if "error" in r or "skipped" in r:
            print(f"{head} {r.get('error') or r.get('skipped')}")
            continue
        print(
            f"{head} {r['max_abs_logit_diff']:12.3g} {r['mean_abs_logit_diff']:13.3g} "
            f"{r['top1_agreement']:8.4f} {r['ref_loss']:9.4f} {r['loss']:9.4f} {r['mean_kl']:10.3g}"
        )
        if r["check"] == "roundtrip" and r["weights"]["num_differing"]:
            print(
                f"    {r['weights']['num_differing']} weights differ, e.g. {r['weights']['differing']}"
            )
        if r["check"] == "neox" and r["top1_margin"] > 0:
            clear = r["top1_agreement_clear"]
            print(
                f"    top-1 over the {r['clear_token_fraction']:.0%} of tokens with a top-two "
                f"margin > {r['top1_margin']}: "
                + (f"{clear:.4f}" if clear is not None else "no such tokens")
            )
        if r.get("note"):
            print(f"    note: {r['note']}")
    print(
        "\nroundtrip: weights and logits must match exactly. neox: NeoX's model vs HF's; "
        "'loss ref' is HF's loss, 'loss' NeoX's. Differences of float rounding are expected."
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = p.add_argument_group("what to check (one of)")
    src.add_argument("--hf-model", help="HF hub id or directory: checks import")
    src.add_argument(
        "--neox-checkpoint",
        help="NeoX checkpoint directory (e.g. .../global_step1000): checks export",
    )
    p.add_argument(
        "--neox-config", nargs="+", help="NeoX YAML config(s) for --neox-checkpoint"
    )
    p.add_argument("--architecture", help="spec name for export, e.g. llama, qwen2")
    p.add_argument(
        "--checks",
        nargs="+",
        default=["roundtrip", "neox"],
        choices=["roundtrip", "neox"],
    )
    p.add_argument(
        "--data",
        default="sample",
        help="text file, .jsonl, hf:NAME[:CONFIG[:SPLIT]] or 'sample'",
    )
    p.add_argument(
        "--text-field",
        default="text",
        help="field holding the text in .jsonl and hf: data",
    )
    p.add_argument("--tokenizer", help="HF tokenizer to use (default: the model's)")
    p.add_argument("--num-sequences", type=int, default=16)
    p.add_argument("--seq-length", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument(
        "--tp",
        type=int,
        nargs="+",
        default=[1],
        help="tensor-parallel sizes to import at",
    )
    p.add_argument(
        "--layouts",
        nargs="+",
        default=["sequential", "pipeline"],
        choices=["sequential", "pipeline"],
    )
    p.add_argument(
        "--dtype", default="fp32", choices=list(DTYPES), help="dtype for every model"
    )
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        choices=["cuda", "cpu"],
    )
    p.add_argument(
        "--hf-device", help="where the HF models run (default: cuda:0 or cpu)"
    )
    p.add_argument(
        "--neox-attention",
        help="override NeoX's attention type, e.g. flash (NeoX applies sliding windows only with flash)",
    )
    p.add_argument(
        "--ignore-hf-fields", nargs="+", default=[], help="passed to the importer"
    )
    p.add_argument(
        "--min-top1", type=float, help="neox check: minimum top-1 agreement to pass"
    )
    p.add_argument(
        "--max-loss-diff",
        type=float,
        help="neox check: maximum |loss difference| to pass",
    )
    p.add_argument(
        "--top1-margin",
        type=float,
        help="neox check: only count top-1 agreement where the reference's top two "
        "logits differ by more than this (default 0 in fp32, 0.1 in bf16, 0.05 in fp16)",
    )
    p.add_argument(
        "--workdir",
        help="keep converted checkpoints here (default: a temp dir, deleted)",
    )
    p.add_argument(
        "--report", default="hf_conversion_report.json", help="JSON report path"
    )
    opts = p.parse_args(argv)
    if bool(opts.hf_model) == bool(opts.neox_checkpoint):
        p.error("give exactly one of --hf-model (import) or --neox-checkpoint (export)")
    if opts.neox_checkpoint and not (opts.neox_config and opts.architecture):
        p.error("--neox-checkpoint needs --neox-config and --architecture")
    return opts


def main(argv=None) -> None:
    opts = parse_args(argv)
    workdir = opts.workdir or tempfile.mkdtemp(prefix="verify_hf_conversion_")
    os.makedirs(workdir, exist_ok=True)
    texts = load_texts(opts.data, opts.text_field, max_docs=100_000)

    def sequences_for(tokenizer, vocab_size):
        seqs = make_sequences(
            tokenizer, texts, opts.seq_length, opts.num_sequences, vocab_size
        )
        print(
            f"  comparing on {seqs.shape[0]} sequences x {seqs.shape[1]} tokens from {opts.data}"
        )
        return seqs

    results: List[Dict[str, Any]] = []
    try:
        if opts.hf_model:
            verify_import(opts, sequences_for, results, workdir)
        else:
            verify_export(opts, sequences_for, results, workdir)
    finally:
        for r in results:
            r["verdict"] = verdict(r, opts)
        ok = bool(results) and all(r["verdict"] in ("PASS", "SKIP") for r in results)
        if ok and not opts.workdir:
            shutil.rmtree(workdir, ignore_errors=True)
        elif not ok:
            print(f"Kept the converted checkpoints and logs in {workdir}")
    print_table(results)
    with open(opts.report, "w") as f:
        json.dump({"args": vars(opts), "results": results}, f, indent=2)
    print(f"Report: {opts.report}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
