# GPT-NeoX profiling reference

Use this page to configure profiling for an existing training run. For a first capture, the tutorial walks through training a small model and reading its GPU timeline. You can also follow it with a saved trace. [Profiling tutorial](tutorials/PROFILING_TUTORIAL.md)

## Capture types and output files

| To investigate | Enable | Output | Viewer |
| --- | --- | --- | --- |
| Time spent in training phases, CPU operators, or GPU kernels | `profile: true` | One `rank<global_rank>.*.pt.trace.json` per worker under `tensorboard_dir` | [Perfetto](https://ui.perfetto.dev/) |
| Which PyTorch allocations remain live at a memory peak | `memory_profiling: true` and `memory_profiling_path` | Global rank 0 writes `mem_snapshot.pickle` under `memory_profiling_path` | [PyTorch memory visualizer](https://pytorch.org/memory_viz) |
| CUDA launches, streams, and NVTX ranges on an NVIDIA system | `profile: true` under `nsys profile` with `--capture-range=cudaProfilerApi` | `.nsys-rep` at the prefix given to `nsys profile -o` | Nsight Systems GUI or `nsys stats` |

The PyTorch timing example uses the GPU and PyTorch build you normally train with. Allocator snapshots require a build and backend that support the history and snapshot APIs in `torch.cuda.memory`. In an Nsight Systems session, NeoX routes timing capture to Nsight. Run a separate PyTorch capture if you also want the JSON timeline.

## Configuration

Add these fields to your training YAML or pass a profiling config alongside your usual configs to `deepy.py`. Define each key once across all input files. The combined example shows how to enable timing and memory together using a single pair of step bounds. [Timing config](configs/profiling/timing.yml) · [Memory config](configs/profiling/memory.yml) · [Combined config](configs/prof.yml)

| YAML key | Default | Meaning |
| --- | --- | --- |
| `profile` | `false` | Enable timing capture on every rank. |
| `profile_step_start` | `10` | First training iteration to capture, zero-based and inclusive. |
| `profile_step_stop` | `12` | Last training iteration to capture, zero-based and inclusive. Set both bounds to the same index to capture one iteration. |
| `tensorboard_dir` | Unset | Directory for PyTorch timing traces. The profiler falls back to `tensorboard/` when unset. |
| `memory_profiling` | `false` | Record allocator history and Python allocation stacks on global rank 0, starting before model construction. Can be enabled independently of timing. |
| `memory_profiling_path` | Unset | Required snapshot directory when `memory_profiling` is enabled. Each completed iteration in the window replaces the previous snapshot. |

With both profiling flags off, the hooks check the settings and enter empty Python contexts. Stack collection, profiler synchronization, and trace writes only run with profiling enabled. Use a run with both flags off for throughput comparisons.

## Capture window

- The bounds must satisfy `0 <= profile_step_start <= profile_step_stop`. To capture the full window, set `train_iters` to at least `profile_step_stop + 1`. For example, bounds `2` and `3` capture the third and fourth iterations, labeled `ProfilerStep#2` and `ProfilerStep#3`.
- Each step label covers a training iteration, including its accumulated microbatches. On distributed runs, timing-enabled workers synchronize at the capture boundaries outside the step labels. A multi-step trace can also include work between those labels, such as checkpoint writes.
- Checkpoint resumes retain the original iteration numbering. A run resumed after three completed iterations starts at index `3`. With bounds `2` and `3`, it captures only `ProfilerStep#3`.

## Finding a capture

First check that the run completed an iteration inside the window. The timing trace is finalized when the window closes or training ends. Check the worker's output directory on the host that ran that rank if storage is node-local.

For a PyTorch timeline, open the `.pt.trace.json` file. The `events.out.tfevents.*` files in the same directory hold TensorBoard metrics. For a memory snapshot, check the global rank 0 host. Its snapshot contains live blocks and up to 100,000 recent allocator events. GPU memory allocated directly by other libraries falls outside the PyTorch allocator's view.
