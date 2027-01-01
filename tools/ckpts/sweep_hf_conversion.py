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

"""Compare HF and NeoX generation over a dataset for a sequence of [TP, PP] pairs."""

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
VERIFY = ROOT / "tools/ckpts/verify_hf_conversion.py"
CONVERT = ROOT / "tools/ckpts/hf_convert.py"
PRECISIONS = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}


def run(command, log):
    print(f"Running {log.stem} (log: {log})", flush=True)
    with log.open("w") as stream:
        return subprocess.run(
            [sys.executable, *map(str, command)],
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
        ).returncode


def number(value):
    return "—" if value is None else f"{value:.6g}"


def failure_reason(row):
    if row["first_difference"] is not None:
        reason = f"Step {row['first_difference']}, HF ID {row['hf_token']}, NeoX ID {row['neox_token']}"
        if "hf_gap" in row:
            reason += (
                f" (HF gap {number(row['hf_gap'])}, NeoX gap {number(row['neox_gap'])})"
            )
        return reason
    if not row["same_tokens"]:
        return "Different generation lengths"
    if row["max_abs"] is None:
        return "Non-finite logits"
    return "Logit tolerance exceeded"


def write_report(directory, args, reference, runs):
    rows = reference["samples"]
    lengths = [len(row["prompt_ids"]) for row in rows]
    passed_runs = sum(
        result is not None
        and len(result) == len(rows)
        and all(r["passed"] for r in result)
        for _, _, _, result in runs
    )
    measured = [row for _, _, _, result in runs if result for row in result]
    failures = [row for row in measured if not row["passed"]]
    affected = len({r["row"] for r in failures})
    summary = (
        f"{len(measured) - len(failures)}/{len(measured)} sample comparisons passed. "
        f"Mismatches affected {affected} dataset {'row' if affected == 1 else 'rows'}."
        if measured
        else "No sample comparisons completed."
    )
    lines = [
        "# Generation logit comparison",
        "",
        f"**{summary}** "
        f"{passed_runs} of {len(args.topologies)} requested topologies passed every sample.",
        "",
        f"**Model** `{args.hf_model}` ({args.precision}, revision `{reference['revision'] or 'local'}`). "
        f"**Dataset** `{args.dataset}`, config `{args.dataset_config or 'default'}`, split `{args.split}`.",
        f"Used the first {len(rows)} nonblank rows from `{args.text_field}`, in dataset order. "
        f"The prompts span dataset rows {rows[0]['row']}–{rows[-1]['row']} and contain "
        f"{min(lengths)}–{max(lengths)} input tokens after a {args.max_prompt_tokens}-token cap. Each generated up to "
        f"{args.max_new_tokens} greedy tokens. The HF reference was generated once.",
        "",
        f"A sample passes when all generated IDs match and every raw logit differs by at most "
        f"{args.atol:g} (absolute tolerance). Logit statistics use all vocabulary entries on "
        "shared prefixes, including the prediction where tokens first diverge. "
        "The mean is weighted by the number of logits.",
        "",
        "| TP | PP | GPUs | Result | Samples passed | Identical token sequences | Top-1 matches / aligned steps | Max abs difference | Mean abs difference |",
        "|---:|---:|---:|:---|---:|---:|---:|---:|---:|",
    ]
    details = []
    for tp, pp, name, result in runs:
        prefix = f"| {tp} | {pp} | {tp * max(pp, 1)} |"
        if result is None:
            lines.append(f"{prefix} [ERROR]({name}.log) | — | — | — | — | — |")
            continue
        passed = sum(r["passed"] for r in result)
        same = sum(r["same_tokens"] for r in result)
        aligned = sum(r["aligned_steps"] for r in result)
        matching_steps = aligned - sum(
            r["first_difference"] is not None for r in result
        )
        maximum = mean = None
        if all(r["max_abs"] is not None for r in result):
            maximum = max(r["max_abs"] for r in result)
            mean = sum(r["mean_abs"] * r["logit_count"] for r in result) / sum(
                r["logit_count"] for r in result
            )
        verdict = "PASS" if passed == len(rows) else "FAIL"
        lines.append(
            f"{prefix} [{verdict}]({name}/comparisons.json) | {passed}/{len(rows)} | "
            f"{same}/{len(rows)} | {matching_steps}/{aligned} | "
            f"{number(maximum)} | {number(mean)} |"
        )
        for r in result:
            if not r["passed"]:
                details.append(
                    f"| {tp} | {pp} | {r['row']} | {failure_reason(r)} | {number(r['max_abs'])} |"
                )
    if details:
        lines.extend(
            [
                "",
                "## Mismatched samples",
                "",
                "For a token mismatch, the gap is how far each backend ranked its chosen token "
                "above the other backend's choice at that step.",
                "",
                "| TP | PP | Dataset row (zero-based) | Failure | Max abs difference |",
                "|---:|---:|---:|:---|---:|",
                *details,
            ]
        )
    lines.extend(
        [
            "",
            "The [HF sample index](hf/samples.json) records the exact prompt IDs. "
            "Each topology links to its per-row comparisons. HF and NeoX logits are saved "
            "as corresponding `row_*.pt` files.",
            "",
        ]
    )
    lines.extend(["## Run command", "", "```bash", args.command, "```", ""])
    report = directory / "report.md"
    temporary = report.with_suffix(".tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(report)


def run_topology(tp, pp, args, directory, scratch, sample_count):
    name = f"tp{tp}_pp{pp}"
    log = directory / f"{name}.log"
    layout = "pipeline" if pp else "sequential"
    checkpoint = scratch / f"tp{tp}_{layout}"
    config = checkpoint / "neox_config.yml"
    if not config.exists():
        import_log = directory / f"import_tp{tp}_{layout}.log"
        code = run(
            [
                CONVERT,
                "import",
                f"--model={args.hf_model}",
                f"--precision={args.precision}",
                f"--tp={tp}",
                f"--layout={layout}",
                f"--output_dir={checkpoint}",
            ],
            import_log,
        )
        if code:
            log.write_text(f"Conversion failed. See {import_log.name}\n")
            return None
    settings = yaml.safe_load(config.read_text())
    settings["pipe_parallel_size"] = pp
    run_config = checkpoint / f"{name}.yml"
    run_config.write_text(yaml.safe_dump(settings))
    output = directory / name
    code = run(
        [
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={tp * max(1, pp)}",
            VERIFY,
            "neox",
            f"--neox-config={run_config}",
            f"--reference={directory / 'hf'}",
            f"--output={output}",
            f"--atol={args.atol}",
        ],
        log,
    )
    comparisons = output / "comparisons.json"
    if not comparisons.exists():
        return None
    result = json.loads(comparisons.read_text())
    # A completed comparison with mismatches also exits nonzero.
    if len(result) != sample_count or (code and all(r["passed"] for r in result)):
        return None
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hf-model", required=True)
    p.add_argument("--dataset", default="wikitext")
    p.add_argument("--dataset-config")
    p.add_argument("--split", default="test")
    p.add_argument("--text-field", default="text")
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--max-prompt-tokens", type=int, default=128)
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--precision", choices=PRECISIONS, default="fp32")
    p.add_argument("--atol", type=float, default=0.1)
    p.add_argument(
        "--topologies",
        type=json.loads,
        required=True,
        help='Ordered JSON array, e.g. "[[1,0],[2,0],[1,2]]".',
    )
    p.add_argument(
        "--output-dir", type=Path, required=True, help="A new or empty sweep directory."
    )
    args = p.parse_args()
    args.command = shlex.join(
        ["python", "tools/ckpts/sweep_hf_conversion.py", *sys.argv[1:]]
    )
    if not isinstance(args.topologies, list) or not args.topologies:
        p.error("--topologies must be a nonempty JSON array")
    for pair in args.topologies:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(x) is not int for x in pair)
            or pair[0] < 1
            or pair[1] < 0
        ):
            p.error("each topology must be [TP >= 1, PP >= 0]")
    if len({tuple(pair) for pair in args.topologies}) != len(args.topologies):
        p.error("duplicate topology")
    if args.dataset == "wikitext" and args.dataset_config is None:
        args.dataset_config = "wikitext-2-raw-v1"
    directory = args.output_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        p.error(
            f"{directory} already contains files; use a new directory to preserve its results."
        )
    hf = directory / "hf"
    options = [f"--dataset-config={args.dataset_config}"] if args.dataset_config else []
    code = run(
        [
            VERIFY,
            "hf",
            f"--hf-model={args.hf_model}",
            f"--dataset={args.dataset}",
            *options,
            f"--split={args.split}",
            f"--text-field={args.text_field}",
            f"--num-samples={args.num_samples}",
            f"--max-prompt-tokens={args.max_prompt_tokens}",
            f"--max-new-tokens={args.max_new_tokens}",
            f"--dtype={PRECISIONS[args.precision]}",
            f"--output={hf}",
        ],
        directory / "hf.log",
    )
    if code:
        (directory / "report.md").write_text(
            "# Generation logit comparison\n\nHF reference generation failed. See the [HF log](hf.log).\n"
        )
        raise SystemExit(f"HF reference generation failed. See {directory / 'hf.log'}")
    reference = json.loads((hf / "samples.json").read_text())
    runs = []
    failed = False
    with tempfile.TemporaryDirectory(prefix="neox_sweep_") as scratch:
        for tp, pp in args.topologies:
            result = run_topology(
                tp, pp, args, directory, Path(scratch), len(reference["samples"])
            )
            runs.append((tp, pp, f"tp{tp}_pp{pp}", result))
            failed |= result is None or not all(r["passed"] for r in result)
            write_report(directory, args, reference, runs)
    print(directory / "report.md", flush=True)
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
