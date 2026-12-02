# GPT-NeoX Container Image Guide

GPT-NeoX has one image, built on NGC PyTorch 26.11. The base image supplies CUDA 13, PyTorch, Transformer Engine 2.21 and FlashAttention 2, so the same image runs on Ampere, Hopper and Blackwell GPUs.

The image:

- removes TorchTitan, NVIDIA Resiliency and gRPC tools, whose dependencies conflict with the NeoX pins
- creates a virtual environment at `/opt/neox-venv` that sees the base image's packages, and pins NGC's `torch` and `transformer-engine` there
- installs `requirements.txt`, `requirements-onebitadam.txt` and `requirements-wandb.txt` into that environment, and checks them with `pip check`
- builds the GPT-NeoX fused kernels for compute capabilities 8.0, 8.6, 8.9, 9.0 and 10.0

Run the build commands from the `gpt-neox` repository root, so the recipes can read the requirements and the fused kernel sources.

```bash
docker build -f containers/docker/Dockerfile -t gpt-neox .
apptainer build gpt-neox.sif containers/apptainer/gpt-neox.def
```

Verify the image:

```bash
docker run --rm --gpus all --ipc=host gpt-neox \
  python -c "import torch, wandb, flash_attn, transformer_engine; print(torch.__version__)"
```

## Skipping the GPT-NeoX Fused Kernel Build

The Docker and Apptainer images build the GPT-NeoX fused kernels by default. Pass `BUILD_FUSED_KERNELS=false` to skip this step.

```bash
docker build --build-arg BUILD_FUSED_KERNELS=false \
  -f containers/docker/Dockerfile -t gpt-neox:no-fused-kernels .
apptainer build --build-arg BUILD_FUSED_KERNELS=false \
  gpt-neox-no-fused-kernels.sif containers/apptainer/gpt-neox.def
```

To avoid compiling the GPT-NeoX extensions at runtime, set `scaled_upper_triang_masked_softmax_fusion`, `scaled_masked_softmax_fusion` and `rope_fusion` to `false` in the model config.

## Running a Container

Set the host paths to mount into the container:

```bash
export NEOX_DATA_PATH=/path/to/data
export NEOX_CHECKPOINT_PATH=/path/to/checkpoints
export WANDB_API_KEY=your_wandb_key
```

Start an interactive shell:

```bash
docker run --rm -it \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  -e WANDB_API_KEY=$WANDB_API_KEY \
  -v $NEOX_DATA_PATH:/home/mchorse/data \
  -v $NEOX_CHECKPOINT_PATH:/home/mchorse/chk \
  -v $(pwd):/home/mchorse/gpt-neox \
  gpt-neox \
  bash
```

On hosts that use NVIDIA's Container Device Interface (CDI), use `--device=nvidia.com/gpu=0` in place of `--gpus all` to select one GPU.

## Apptainer

`containers/apptainer/gpt-neox.def` builds the same environment natively. To convert a Docker image instead, build from the local Docker daemon, or from a registry when Docker is not available on the target system:

```bash
apptainer build gpt-neox.sif docker-daemon://gpt-neox
apptainer build gpt-neox.sif docker://your-registry/gpt-neox
```

Run with `--nv` to enable NVIDIA GPU support:

```bash
apptainer exec --nv gpt-neox.sif \
  python -c "import torch, wandb, flash_attn, transformer_engine; print(torch.__version__)"
```
