#!/usr/bin/env python3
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

"""Run loss-normalization CPU tests with only torch and pytest installed.

The test module compiles real `cross_entropy` / `token_loss_normalizer` source via
ast; it does not import megatron or DeepSpeed.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQ = Path(__file__).with_name("requirements-loss-normalization.txt")


def _missing_deps() -> list[str]:
    missing = []
    try:
        import torch  # noqa: F401
    except ImportError:
        missing.append("torch")
    try:
        import pytest  # noqa: F401
    except ImportError:
        missing.append("pytest")
    return missing


def _ensure_deps() -> None:
    missing = _missing_deps()
    if not missing:
        return
    print(
        f"Installing {', '.join(missing)} from {REQ.name} (CPU torch; no CUDA required).",
        file=sys.stderr,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(REQ), "-q"],
        check=True,
    )
    still = _missing_deps()
    if still:
        raise RuntimeError(f"Could not import after install: {', '.join(still)}")


def main() -> int:
    _ensure_deps()
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests/model/test_loss_normalization.py",
    ]
    print("Running:", " ".join(cmd), file=sys.stderr)
    return subprocess.call(cmd, cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
