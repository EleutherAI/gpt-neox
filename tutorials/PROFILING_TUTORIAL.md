# Profile your first GPT-NeoX training run

A training log tells you how long an iteration took. To see where that time went, you can follow a single operation from its CPU thread to a kernel on the GPU. In this tutorial you'll train a two-layer model for six iterations, capture two of them with PyTorch, and inspect the fourth iteration in Perfetto.

To record your own trace, run all commands from the NeoX repository root and use the GPU and PyTorch build you normally train with. The main walkthrough uses one GPU, a character tokenizer, and a text sample from the checkout. Kernel names and timings will vary with your hardware and software. [NeoX setup instructions](../README.md#quick-start)

To practice reading a trace without running training, download and unzip the saved H100 captures on your workstation, then start at [step 3](#3-follow-a-backward-pass-from-the-cpu-to-the-gpu). The archive contains the contents of `logs/profiling/`, so the single-GPU trace is in its `torch/` directory. [Download the example captures](https://github.com/aflah02/ProfilingTesting-NeoX/archive/e891f0be36c37ac15582e0940c58c850b862d7aa.zip)

## 1. Run the example once with profiling off

Prepare the dataset. You only need to do this once.

```bash
mkdir -p logs/profiling/data
python tools/datasets/preprocess_data.py \
  --input tests/data/enwik8_first100.txt \
  --output-prefix logs/profiling/data/sample \
  --tokenizer-type CharLevelTokenizer --dataset-impl mmap --append-eod
```

Look for `sample_text_document.bin` and `sample_text_document.idx` under `logs/profiling/data/`. The model config already points at this dataset. Start training with just that config.

```bash
python deepy.py train.py configs/profiling/small.yml
```

Let the log reach iteration 6 of 6. Note the `elapsed time per iteration (ms)` for a few steps after startup. Use this run as your throughput baseline because collecting stacks and writing a trace add work to the profiled run. [Example model config](../configs/profiling/small.yml)

## 2. Record the third and fourth iterations

Run the same model again, this time passing the timing config as the second file.

```bash
python deepy.py train.py configs/profiling/small.yml configs/profiling/timing.yml
ls -t logs/profiling/torch/rank0.*.pt.trace.json
```

The timing config sets `profile: true`, `profile_step_start: 2`, and `profile_step_stop: 3`. **Both endpoints are inclusive and count from zero.** When the training log reports completed iteration 4, the trace has just finished recording `ProfilerStep#3`. The model goes on to train for two more iterations. [Timing config](../configs/profiling/timing.yml)

Use the newest `.pt.trace.json` listed by the command. The timing config puts this run's trace in `logs/profiling/torch/`.

## 3. Follow a backward pass from the CPU to the GPU

1. Copy the JSON to your workstation. In Perfetto, choose **Open trace file**, load the JSON, and search for `ProfilerStep#3`. Select the slice on the training process's CPU thread and zoom until it fills the timeline. Its width is the elapsed time for that training iteration. [Open Perfetto](https://ui.perfetto.dev/)
2. On that same CPU thread, count the `Backward pass` slices inside the step. You should find **two**. The example accumulates gradients over two microbatches before updating the weights. Each microbatch has a `Forward pass` containing `Get batch`, followed by `Backward pass` and `Optimizer step`. The optimizer label marks each call to DeepSpeed's step method. The weight update happens at the accumulation boundary.
3. Zoom into the first backward pass. On the CPU operator tracks, find a matrix multiply such as `aten::mm` and inspect its input shapes. Select a kernel launch inside the call and follow its flow arrow to the GPU stream. Read the duration at each end. The CPU slice measures host time, while the kernel slice measures execution on that stream.

**Try it on the saved H100 trace.** The fourth iteration took 97 ms, and the two backward passes occupied 22 ms and 27 ms on the CPU timeline. During the first pass, look on `thread 248 (python)` under `MmBackward0` for the `aten::mm` with inputs shaped `[512, 256]` and `[256, 128]`. The host call lasted 170 µs and launched two GPU kernels lasting about 3 µs and 2 µs. [Saved PyTorch trace](https://github.com/aflah02/ProfilingTesting-NeoX/blob/e891f0be36c37ac15582e0940c58c850b862d7aa/torch/rank0.1797753071056249226.pt.trace.json)

Now look for a gap on the GPU timeline. Check the other streams at the same instant because kernels and copies can overlap. If every stream is idle, look directly above the gap. Is the CPU fetching a batch, launching the next operator, or waiting for earlier GPU work to finish? If a long kernel occupies the interval, follow its launch back to the operator and check the input shapes.

## 4. Capture a slow iteration in your own run

Suppose your training log shows a slowdown at **completed iteration 101**. Create a file called `profile-one-step.yml` that selects just that update.

```yaml
profile: true
profile_step_start: 100
profile_step_stop: 100
```

Append `profile-one-step.yml` to the `deepy.py` command you usually run and train through at least iteration 101. Open `ProfilerStep#100` and repeat the inspection from step 3. Set a fresh `tensorboard_dir` for the experiment. If your setup YAML already defines that key, change it there. NeoX expects each key once across the files you pass.

For a representative training measurement, choose a short window after startup and away from evaluation or checkpoint writes. If you resume from a checkpoint, use the original iteration numbers when selecting your window. [Capture window and checkpoint behavior](../PROFILING.md#capture-window)

## Optional exercises

### Follow a batch across two GPUs

If a step looks slow near a communication operation, inspect the same step on the other rank. To try pipeline parallelism on two local GPUs, copy `configs/profiling/small.yml` to `logs/profiling/two-stage.yml`. In the copy, set `num_gpus`, `global_num_gpus`, and `pipe_parallel_size` to `2`. Then run

```bash
python deepy.py train.py logs/profiling/two-stage.yml configs/profiling/timing.yml
```

Open the newest `rank0` and `rank1` JSON files in separate Perfetto tabs. Find `ProfilerStep#2` in each and expand the pipeline engine's scheduled work. Find a send on the first stage and its receive on the second. Inspect the compute leading into the send to see what the receiving stage was waiting for. In the saved H100 traces, the events are labeled `nccl:send 0->1` and `nccl:recv 1<-0`. NeoX synchronizes workers at capture boundaries, outside the step labels. [Saved pipeline traces](https://github.com/aflah02/ProfilingTesting-NeoX/tree/e891f0be36c37ac15582e0940c58c850b862d7aa/pipeline/torch)

### Find an allocation that survives the step

If memory stays high after backward, repeat the one-GPU run with the memory config. This exercise requires allocator history and snapshot support through `torch.cuda.memory` in your PyTorch build and GPU backend.

```bash
python deepy.py train.py configs/profiling/small.yml configs/profiling/memory.yml
ls -lh logs/profiling/memory/mem_snapshot.pickle
```

Open `mem_snapshot.pickle` to see which allocations were still live at the end of the fourth iteration and where they were created. [Memory config](../configs/profiling/memory.yml)

Drag the pickle into the PyTorch memory visualizer. In **Active Memory Timeline**, zoom into a peak and hover over a block to see where it was allocated. Switch to **Allocator State History**, select the last event, and inspect a segment to see which blocks are still live and which space is free. [Open the visualizer](https://pytorch.org/memory_viz)

In the saved snapshot, a live 256 KiB block has both `word_embeddings.py` and `setup_model_and_optimizer` on its stack. It was allocated during model setup and survived through the fourth training iteration. Compare its lifetime with a block freed during backward. The snapshot covers memory managed by PyTorch. Libraries such as NCCL can also allocate device memory directly. [Saved snapshot](https://github.com/aflah02/ProfilingTesting-NeoX/blob/e891f0be36c37ac15582e0940c58c850b862d7aa/memory/mem_snapshot.pickle) · [PyTorch memory guide](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

To view the allocation timeline as HTML, export it and open `timeline.html` in a browser.

```bash
python -m torch.cuda._memory_viz trace_plot \
  logs/profiling/memory/mem_snapshot.pickle -o logs/profiling/memory/timeline.html
```

### Inspect the same steps in NVIDIA Nsight Systems

On an NVIDIA CUDA system with `nsys` installed, you can use the same timing config to see how launches, kernels, and communication line up on the device streams. Run this from the NeoX checkout after preparing the sample data. If you already have a report named `neox.nsys-rep`, choose a fresh `-o` prefix and use the corresponding file in the `nsys stats` command.

```bash
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --flush-on-cudaprofilerstop=false \
  -o logs/profiling/neox \
  python deepy.py train.py configs/profiling/small.yml configs/profiling/timing.yml

nsys stats --report cuda_gpu_kern_sum,nvtx_sum logs/profiling/neox.nsys-rep
```

NeoX detects the Nsight session, signals when the window opens and closes, and labels training phases with NVTX. In the **NVTX Range Summary**, find `Backward pass`. The saved report shows four instances, matching the two microbatches in each of the two captured iterations. In the **CUDA GPU Kernel Summary**, the first row accounts for 9.7% of the summed kernel durations. To see whether that kernel overlapped other work, open the `.nsys-rep` in the Nsight Systems GUI, zoom into a step's NVTX range, and expand the CUDA streams. For a multi-node run, collect on the hosts whose workers you want to inspect. [Saved summary](https://github.com/aflah02/ProfilingTesting-NeoX/blob/e891f0be36c37ac15582e0940c58c850b862d7aa/nsys-stats.log) · [Nsight Systems guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#focused-profiling)
