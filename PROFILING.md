# Profiling a GPT-NeoX training run

| Question | Capture | What to open |
| --- | --- | --- |
| Which operators or training phases take time? | PyTorch profiler | One `rank*.pt.trace.json` file per worker in Perfetto |
| What is each GPU stream doing while the CPU launches work or other ranks communicate? | NVIDIA Nsight Systems | The `.nsys-rep` file in Nsight Systems, or a summary from `nsys stats` |
| Which allocations are still live at a memory peak? | PyTorch CUDA allocator history | Rank 0’s `mem_snapshot.pickle` in the PyTorch memory visualizer |

## Capture two iterations on one GPU

Run these commands from the repository root in a CUDA-enabled [NeoX training environment](README.md#quick-start). The example uses a two-layer model and a character tokenizer. Prepare the text sample included in the checkout once.

```bash
mkdir -p logs/profiling/data
python tools/datasets/preprocess_data.py \
  --input tests/data/enwik8_first100.txt \
  --output-prefix logs/profiling/data/sample \
  --tokenizer-type CharLevelTokenizer --dataset-impl mmap --append-eod
```

Run the PyTorch timing capture.

```bash
python deepy.py train.py configs/profiling/small.yml configs/profiling/timing.yml
ls logs/profiling/torch/rank*.pt.trace.json
```

The model trains for six iterations. The timing config selects **zero-based iterations 2 and 3, both inclusive**. These appear as `ProfilerStep#2` and `ProfilerStep#3` in the trace and as completed iterations 3 and 4 in the training log. Each contains two microbatches because the example sets `gradient_accumulation_steps: 2`. Training continues after the trace is written. [Model config](configs/profiling/small.yml) · [Timing config](configs/profiling/timing.yml)

To compare pipeline stages on two local GPUs, copy the model config and set `num_gpus`, `global_num_gpus`, and `pipe_parallel_size` to `2`. Pass the copy to the same command and open the `rank0` and `rank1` traces for the same iteration. NeoX synchronizes workers at the capture boundaries. The step labels exclude those barriers.

## Read the PyTorch trace

1. Copy the JSON file to your workstation. Choose **Open trace file** in [Perfetto](https://ui.perfetto.dev/).
2. Search for `ProfilerStep#3` and select the slice on the training process. Zoom to its duration and expand the CPU thread and GPU stream tracks. On the non-pipeline engine, `Forward pass` includes `Get batch`. Each microbatch also has a `Backward pass` and an `Optimizer step`. The latter wraps the DeepSpeed step call, which updates weights at the accumulation boundary. With pipeline parallelism, expand the step to see work scheduled by the pipeline engine.
3. Select a CPU operator such as `aten::mm` and follow its launch to a CUDA kernel. The CPU slice measures host time and the GPU slice measures device execution. Kernels on different streams can overlap. Use the width of the step for elapsed time and the GPU tracks to see how much of that interval the device was busy.

For example, on one H100, `ProfilerStep#3` lasted 97 ms. Its two `Backward pass` slices occupied 22 ms and 27 ms on the CPU track, one per accumulated microbatch. Zooming into either slice shows how much of that time the GPU spent executing kernels.

| Pattern in a slow step | What to check next |
| --- | --- |
| All GPU streams are idle before forward kernels begin | Align the gap with `Get batch`, copies, and CPU launches. A long batch region points toward data loading or transfer. A long synchronization call can be waiting for earlier GPU work. |
| A few long matrix multiplications or attention kernels occupy the GPU | Follow their launches to the operators and input shapes. Compare the same shapes and precision in another run. |
| NCCL kernels extend past compute on a distributed run | Open the same step on the other ranks. Check which rank reaches the collective last and whether communication overlaps backward compute. |

The `events.out.tfevents.*` files in the same directory contain TensorBoard metrics. Use the `.pt.trace.json` file for the timeline. For throughput comparisons, run the same workload with profiling off. Stack collection, allocation history and trace export all add overhead.

## Capture an Nsight Systems timeline

Use the same data and timing config with the `nsys` CLI in the training environment. NeoX detects the Nsight session on the worker, emits NVTX ranges, and signals the start and end of the selected CUDA capture. PyTorch and Nsight timing traces are collected in separate launches.

```bash
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --flush-on-cudaprofilerstop=false \
  -o logs/profiling/neox \
  python deepy.py train.py configs/profiling/small.yml configs/profiling/timing.yml

nsys stats --report cuda_gpu_kern_sum,nvtx_sum logs/profiling/neox.nsys-rep
```

The `-o` prefix controls the report location. Choose a fresh prefix for a second capture. The flush option leaves buffer flushing to the end of collection when several workers call `cudaProfilerStop`. In the kernel summary, **Time (%)** is a share of the summed GPU kernel durations. In the NVTX summary, look for the step and phase names. To see overlap or idle time, open the report in the Nsight Systems GUI, expand the worker’s NVTX and CUDA streams, and zoom into one `ProfilerStep` range. With multiple nodes, collect on the nodes whose worker processes you want to inspect. [Nsight Systems user guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#focused-profiling)

## Inspect CUDA memory

```bash
python deepy.py train.py configs/profiling/small.yml configs/profiling/memory.yml
ls -lh logs/profiling/memory/mem_snapshot.pickle
```

Global rank 0 records allocator history and Python allocation stacks starting before model construction. After each completed iteration in the window, NeoX replaces `mem_snapshot.pickle` with the latest snapshot. This includes live blocks and up to 100,000 recent allocation and free events. Both training engines write once per iteration, after gradient accumulation. The memory config works independently of timing capture. [Memory config](configs/profiling/memory.yml)

Drag the pickle into the [PyTorch memory visualizer](https://pytorch.org/memory_viz). In **Active Memory Timeline**, zoom into a peak and hover over a block to see the allocation stack. Check which blocks survive across steps and which are freed after backward. In **Allocator State History**, select an event to see how reserved segments are divided between live allocations and free space. Direct CUDA allocations from libraries such as NCCL sit outside the PyTorch allocator, so process memory in `nvidia-smi` can be higher. [PyTorch CUDA memory guide](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

To export the allocation timeline as HTML with the PyTorch tools in the training environment, run

```bash
python -m torch.cuda._memory_viz trace_plot \
  logs/profiling/memory/mem_snapshot.pickle -o logs/profiling/memory/timeline.html
```

## Profile your own run

Keep your usual model, data, and launcher settings. Add the timing or memory fields to your YAML, or pass a profiling config alongside it. Define each key only once across input files. For example, if your local setup already sets `tensorboard_dir`, keep that value and copy only the other timing fields. For a combined timing and memory capture, add `memory_profiling: true` and `memory_profiling_path` to the timing config. A combined example selects iterations 10 through 12. [Combined config](configs/prof.yml)

- Choose a short window after startup and away from scheduled evaluation or checkpoints. A multi-step trace also contains work between the selected training steps. Set `profile_step_start` and `profile_step_stop` to the same index to isolate one step.
- To capture the entire window, set `train_iters` to at least `profile_step_stop + 1`. After a checkpoint resume, indices still refer to the original run. NeoX captures the part of the requested window that actually runs. A run that finishes before the start or resumes past the stop produces no new capture.
- For missing output, check the worker’s working directory and the log’s completed iteration count. PyTorch writes one trace per global rank under `tensorboard_dir` (default `tensorboard/`), Nsight uses `-o`, and only rank 0 writes under `memory_profiling_path`. With node-local storage, look on the host that ran that rank.
