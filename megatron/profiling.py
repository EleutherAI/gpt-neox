# Copyright (c) 2026, EleutherAI
# SPDX-License-Identifier: Apache-2.0

"""Capture one absolute window of training iterations on each worker."""

import os
import pickle
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


class TrainingProfiler(ExitStack):
    """Keep allocation history from setup and open a timing trace only in the window."""

    def __init__(self, neox_args):
        super().__init__()
        self.args = neox_args
        self.record_memory = neox_args.memory_profiling and neox_args.rank == 0
        self.timing = ExitStack()
        self.label = nullcontext

    def __enter__(self):
        if self.record_memory:
            # The boolean API also works on PyTorch 2.0. Keep Python allocation stacks.
            torch.cuda.memory._record_memory_history(
                True, trace_alloc_max_entries=100_000, trace_alloc_record_context=True
            )
            self.callback(torch.cuda.memory._record_memory_history, False)
        self.enter_context(self.timing)
        return self

    def _start_timing(self):
        if "NSYS_PROFILING_SESSION_ID" in os.environ:
            torch.cuda.synchronize()
            self.timing.enter_context(torch.cuda.profiler.profile())
            self.timing.callback(torch.cuda.synchronize)
            self.label = torch.cuda.nvtx.range
        else:
            trace_handler = torch.profiler.tensorboard_trace_handler(
                self.args.tensorboard_dir or "tensorboard",
                worker_name=f"rank{self.args.rank}",
            )
            self.timing.enter_context(
                torch.profiler.profile(
                    on_trace_ready=trace_handler,
                    record_shapes=True,
                    profile_memory=True,
                    with_flops=True,
                    with_modules=True,
                    with_stack=True,
                )
            )
            self.label = torch.profiler.record_function

    @staticmethod
    def _sync_workers():
        # Nsight can stop the whole process tree when the first worker signals.
        # All timing-enabled ranks participate, including workers on untraced nodes.
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            torch.cuda.synchronize()
            torch.distributed.barrier()

    @contextmanager
    def step(self, iteration):
        """Label a whole optimizer iteration, including accumulated microbatches."""
        if not (self.args.profile or self.record_memory):
            yield nullcontext
            return
        if not self.args.profile_step_start <= iteration <= self.args.profile_step_stop:
            if iteration > self.args.profile_step_stop and self.record_memory:
                # A checkpoint can resume beyond the requested window.
                self.close()
                self.record_memory = False
            yield nullcontext
            return

        if self.args.profile and self.label is nullcontext:
            self._start_timing()
            self._sync_workers()

        with self.label(f"ProfilerStep#{iteration}"):
            yield self.label

        last = iteration == min(self.args.profile_step_stop, self.args.train_iters - 1)
        if last and self.args.profile:
            self._sync_workers()
            self.timing.close()
        if self.record_memory:
            self._save_snapshot()
        if last:
            self.close()
            self.record_memory = False

    def _save_snapshot(self):
        directory = Path(self.args.memory_profiling_path)
        directory.mkdir(parents=True, exist_ok=True)
        # Keep the previous complete step readable if writing this one fails.
        with TemporaryDirectory(dir=directory) as staging:
            path = Path(staging) / "mem_snapshot.pickle"
            with path.open("wb") as output:
                pickle.dump(torch.cuda.memory._snapshot(), output)
            path.replace(directory / path.name)
