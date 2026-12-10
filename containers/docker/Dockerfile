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

# NGC 26.11 ships CUDA 13, PyTorch, Transformer Engine 2.21 and FlashAttention 2,
# so one image covers Ampere, Hopper and Blackwell GPUs.
ARG PYTORCH_IMAGE=nvcr.io/nvidia/pytorch:26.11-py3@sha256:0d31ce7e80cda1b1f07357004530a2f41d6754a6ddae28af508134c63c59fe0b
FROM ${PYTORCH_IMAGE}
ARG PYTORCH_IMAGE

# The NGC base image adds https://pypi.ngc.nvidia.com as an extra package
# index. That endpoint is no longer resolvable on some clusters, causing pip
# installs to wait through repeated DNS retries. Ignore the inherited pip
# configuration and use public PyPI exclusively.
ENV PIP_CONFIG_FILE=/dev/null \
    PIP_INDEX_URL=https://pypi.org/simple \
    PIP_EXTRA_INDEX_URL="" \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DEBIAN_FRONTEND=noninteractive

LABEL org.opencontainers.image.version="3.0" \
      org.opencontainers.image.authors="contact@eleuther.ai" \
      org.opencontainers.image.source="https://www.github.com/eleutherai/gpt-neox" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.base.name="${PYTORCH_IMAGE}"

#### System packages
RUN apt-get update -y && \
    apt-get install -y \
    sudo pdsh htop tmux zstd software-properties-common \
    nfs-common cmake iftop iotop ssh openssh-server \
    iputils-ping net-tools libaio-dev libcupti-dev libmlx4-1 infiniband-diags ibutils \
    rdmacm-utils perftest rdma-core && \
    rm -rf /var/lib/apt/lists/* && \
    update-alternatives --install /usr/bin/python python /usr/bin/python3 1

### SSH
RUN mkdir -p /var/run/sshd && \
    # Prevent user being kicked off after login
    sed -i 's@session\s*required\s*pam_loginuid.so@session optional pam_loginuid.so@g' /etc/pam.d/sshd && \
    echo 'AuthorizedKeysFile     .ssh/authorized_keys' >> /etc/ssh/sshd_config && \
    echo 'PasswordAuthentication yes' >> /etc/ssh/sshd_config && \
    # FIX SUDO BUG: https://github.com/sudo-project/sudo/issues/42
    echo "Set disable_coredump false" >> /etc/sudo.conf

# Expose SSH port
EXPOSE 22

# Needs to be in docker PATH if compiling other items & bashrc PATH (later)
ENV PATH=/usr/local/mpi/bin:${PATH} \
    LD_LIBRARY_PATH=/usr/local/lib:/usr/local/mpi/lib:/usr/local/mpi/lib64:${LD_LIBRARY_PATH}

# Create a wrapper for OpenMPI to allow running as root by default
RUN mv /usr/local/mpi/bin/mpirun /usr/local/mpi/bin/mpirun.real && \
    echo '#!/bin/bash' > /usr/local/mpi/bin/mpirun && \
    echo 'mpirun.real --allow-run-as-root --prefix /usr/local/mpi "$@"' >> /usr/local/mpi/bin/mpirun && \
    chmod a+x /usr/local/mpi/bin/mpirun && \
    # Create and configure the user account
    # Prefer UID 1000 for bind mounts, but Ubuntu 24.04 images already use it.
    if getent passwd 1000 >/dev/null; then \
        useradd --create-home --shell /bin/bash mchorse; \
    else \
        useradd --create-home --shell /bin/bash --uid 1000 mchorse; \
    fi && \
    usermod -aG sudo mchorse && \
    echo "mchorse ALL=(ALL) NOPASSWD: ALL" >> /etc/sudoers && \
    # Set up SSH and the login shell
    mkdir -p /home/mchorse/.ssh /job && \
    echo 'Host *' > /home/mchorse/.ssh/config && \
    echo '    StrictHostKeyChecking no' >> /home/mchorse/.ssh/config && \
    echo 'export PDSH_RCMD_TYPE=ssh' >> /home/mchorse/.bashrc && \
    echo 'export PATH=/opt/neox-venv/bin:/home/mchorse/.local/bin:$PATH' >> /home/mchorse/.bashrc && \
    echo 'export PATH=/usr/local/mpi/bin:$PATH' >> /home/mchorse/.bashrc && \
    echo 'export LD_LIBRARY_PATH=/usr/local/lib:/usr/local/mpi/lib:/usr/local/mpi/lib64:$LD_LIBRARY_PATH' >> /home/mchorse/.bashrc

#### Python packages
# TorchTitan needs datasets 3+, and NVIDIA Resiliency's gRPC tools need protobuf 6+.
# NeoX pins datasets 2.x and an older protobuf, so remove them.
RUN python -m pip uninstall -y torchtitan nvidia-resiliency-ext grpcio-tools

# Keep NGC's torch and Transformer Engine, and install NeoX's pins in a venv that
# sees the system packages.
RUN python -m venv --system-site-packages /opt/neox-venv
ENV VIRTUAL_ENV=/opt/neox-venv \
    PATH=/opt/neox-venv/bin:${PATH} \
    PIP_CONSTRAINT=/opt/neox-venv/constraints.txt
RUN python -c "from importlib.metadata import version; print(*(p + '==' + version(p) for p in ('torch', 'transformer-engine')), sep='\n')" > "$PIP_CONSTRAINT" && \
    printf '#!/bin/sh\nexec /opt/neox-venv/bin/python -m torch.distributed.run "$@"\n' > "$VIRTUAL_ENV/bin/torchrun" && \
    chmod +x "$VIRTUAL_ENV/bin/torchrun"

COPY requirements/* /requirements/
RUN python -m pip install --no-cache-dir --no-build-isolation \
        -r /requirements/requirements.txt \
        -r /requirements/requirements-onebitadam.txt \
        -r /requirements/requirements-wandb.txt \
        'ml-dtypes==0.5.4' 'contourpy==1.3.3' 'googleapis-common-protos==1.72.0' && \
    # gpustat ships only as source, and its build needs setuptools-scm.
    python -m pip install --no-cache-dir gpustat && \
    python -m pip check

COPY megatron/fused_kernels/ /megatron/fused_kernels
WORKDIR /megatron/fused_kernels
ARG BUILD_FUSED_KERNELS=true
ARG TORCH_CUDA_ARCH_LIST="8.0 8.6 8.9 9.0 10.0+PTX"
RUN case "$BUILD_FUSED_KERNELS" in \
        true) TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" MAX_JOBS=4 \
            python -m pip install --no-cache-dir --no-build-isolation . ;; \
        false) ;; \
        *) echo "BUILD_FUSED_KERNELS must be true or false" >&2; exit 1 ;; \
    esac && \
    rm -rf /megatron/fused_kernels && \
    mkdir -p /tmp && chmod 0777 /tmp

#### SWITCH TO mchorse USER
USER mchorse
WORKDIR /home/mchorse
