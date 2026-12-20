# Copyright (c) 2026, EleutherAI
# SPDX-License-Identifier: Apache-2.0

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import pytest
import torch

from megatron.neox_arguments import NeoXArgs
from megatron.profiling import TrainingProfiler


@pytest.mark.cpu
@pytest.mark.unforked
@pytest.mark.parametrize(
    "resume,start,stop,total,expected",
    [
        (0, 0, 0, 4, [0]),
        (3, 2, 4, 7, [3, 4]),
        (0, 2, 8, 4, [2, 3]),
        (5, 2, 3, 6, []),
    ],
)
def test_timing_window(monkeypatch, tmp_path, resume, start, stop, total, expected):
    monkeypatch.delenv("NSYS_PROFILING_SESSION_ID", raising=False)
    args = SimpleNamespace(
        profile=True,
        memory_profiling=False,
        rank=0,
        tensorboard_dir=str(tmp_path),
        profile_step_start=start,
        profile_step_stop=stop,
        train_iters=total,
    )
    with TrainingProfiler(args) as profiler:
        for iteration in range(resume, total):
            with profiler.step(iteration):
                torch.ones(1).sum()

    traces = list(tmp_path.glob("rank0.*.pt.trace.json"))
    assert len(traces) == int(bool(expected))
    if expected:
        events = json.loads(traces[0].read_text())["traceEvents"]
        steps = [
            e["name"] for e in events if e.get("name", "").startswith("ProfilerStep#")
        ]
        assert steps == [f"ProfilerStep#{i}" for i in expected]


@pytest.mark.cpu
@pytest.mark.parametrize("rank", [0, 1])
def test_memory_only_capture(monkeypatch, tmp_path, rank):
    history = Mock()
    monkeypatch.setattr(torch.cuda.memory, "_record_memory_history", history)
    snapshots = Mock(return_value={"segments": [], "device_traces": []})
    monkeypatch.setattr(torch.cuda.memory, "_snapshot", snapshots)
    args = SimpleNamespace(
        profile=False,
        memory_profiling=True,
        rank=rank,
        memory_profiling_path=str(tmp_path),
        profile_step_start=0,
        profile_step_stop=1,
        train_iters=4,
    )
    with TrainingProfiler(args) as profiler:
        for iteration in range(args.train_iters):
            with profiler.step(iteration):
                pass
            if iteration == args.profile_step_stop and rank == 0:
                assert history.call_args_list == [
                    call(
                        True,
                        trace_alloc_max_entries=100_000,
                        trace_alloc_record_context=True,
                    ),
                    call(False),
                ]

    assert (tmp_path / "mem_snapshot.pickle").exists() == (rank == 0)
    assert snapshots.call_count == (2 if rank == 0 else 0)
    assert history.call_count == (2 if rank == 0 else 0)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "fields,error",
    [
        ({"profile": True, "profile_step_start": -1}, "profile_step_start"),
        ({"profile": True, "profile_step_start": 13}, "profile_step_stop"),
        ({"memory_profiling": True}, "memory_profiling_path"),
    ],
)
def test_invalid_profiling_config(fields, error):
    with pytest.raises(ValueError, match=error):
        NeoXArgs.from_ymls(["configs/profiling/small.yml"], overwrite_values=fields)


@pytest.mark.cpu
def test_nsight_range_closes_on_interrupted_step(monkeypatch):
    monkeypatch.setenv("NSYS_PROFILING_SESSION_ID", "test")
    session = MagicMock()
    monkeypatch.setattr(torch.cuda.profiler, "profile", lambda: session)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch.cuda.nvtx, "range", nullcontext)
    args = SimpleNamespace(
        profile=True, memory_profiling=False, profile_step_start=1, profile_step_stop=3
    )
    with pytest.raises(RuntimeError, match="interrupted"):
        with TrainingProfiler(args) as profiler:
            with profiler.step(0):
                session.__enter__.assert_not_called()
            with profiler.step(1):
                raise RuntimeError("interrupted")
    session.__enter__.assert_called_once()
    session.__exit__.assert_called_once()
