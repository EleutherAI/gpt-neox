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

import json
import sys

import pytest
import torch

from tools.ckpts import sweep_hf_conversion as sweep
from tools.ckpts.verify_hf_conversion import compare


pytestmark = pytest.mark.cpu


def record(tokens, logits):
    return {
        "prompt_ids": [1],
        "token_ids": torch.tensor(tokens),
        "logits": torch.tensor(logits),
    }


def test_logit_statistics_end_at_first_different_token():
    hf = record([1, 0, 1], [[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    neox = record([1, 1, 0], [[0.0, 1.0], [0.0, 1.0], [100.0, 0.0]])
    result = compare(hf, neox, atol=1.0)
    assert not result["passed"]
    assert result["first_difference"] == result["aligned_steps"] == 2
    assert (result["hf_token"], result["neox_token"]) == (0, 1)
    assert result["max_abs"] == 1.0 and result["mean_abs"] == 0.5
    assert result["logit_count"] == 4


def test_equal_greedy_tokens_can_exceed_logit_tolerance():
    hf = record([1], [[0.0, 2.0]])
    neox = record([1], [[1.0, 2.0]])
    result = compare(hf, neox, atol=0.1)
    assert result["same_tokens"] and not result["passed"]
    assert result["first_difference"] is None
    assert compare(hf, neox, atol=1.0)["passed"]


def test_sweep_finishes_later_topologies_after_a_sample_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sweep",
            "--hf-model",
            "test-model",
            "--num-samples",
            "1",
            "--topologies",
            "[[1,0],[1,1]]",
            "--output-dir",
            str(tmp_path),
        ],
    )
    calls = []

    def save_reference(command, log):
        calls.append("hf")
        output = tmp_path / "hf"
        output.mkdir()
        (output / "samples.json").write_text(
            json.dumps(
                {
                    "revision": None,
                    "samples": [{"row": 3, "prompt_ids": [1]}],
                }
            )
        )
        return 0

    def run_topology(tp, pp, args, directory, scratch, sample_count):
        calls.append((tp, pp))
        hf = record([1], [[0.0, 1.0]])
        neox = record([0], [[1.0, 0.0]]) if pp == 0 else hf
        return [{"row": 3, **compare(hf, neox, args.atol)}]

    monkeypatch.setattr(sweep, "run", save_reference)
    monkeypatch.setattr(sweep, "run_topology", run_topology)
    with pytest.raises(SystemExit) as exit_info:
        sweep.main()
    assert exit_info.value.code == 1
    assert calls == ["hf", (1, 0), (1, 1)]
    report = (tmp_path / "report.md").read_text()
    assert "[FAIL](tp1_pp0/comparisons.json)" in report
    assert "[PASS](tp1_pp1/comparisons.json)" in report
    assert "Step 1, HF ID 1, NeoX ID 0" in report
