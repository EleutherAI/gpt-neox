# Copyright (c) 2025, EleutherAI
# This file is based on code by the authors denoted below and has been modified from its original version.
#
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from typing import Optional

import torch
import torch.nn.functional as F

from megatron import mpu
from megatron.model.utils import mark_weight_decay_group

torch._C._jit_set_profiling_mode(False)
torch._C._jit_set_profiling_executor(False)
torch._C._jit_override_can_fuse_on_cpu(True)
torch._C._jit_override_can_fuse_on_gpu(True)


def get_activation(neox_args):
    """Retrieves the activation specified in neox_args and whether or not it is gated.

    Most activations are plain functions. An activation with learnable parameters
    (xielu) is returned as a new nn.Module on every call, so each layer that calls
    this owns its own parameters.
    """
    is_gated = False
    if neox_args.activation == "xielu":
        activation_func = XIELU(
            alpha_p_init=neox_args.xielu_alpha_p_init,
            alpha_n_init=neox_args.xielu_alpha_n_init,
            beta=neox_args.xielu_beta,
            eps=neox_args.xielu_eps,
            dtype=neox_args.params_dtype,
            all_reduce_grads=mpu.get_model_parallel_world_size() > 1,
            fused=neox_args.xielu_fusion,
        )
    elif neox_args.activation == "geglu":
        is_gated = True
        activation_func = F.gelu
    elif neox_args.activation == "gegelu":
        # ParallelMLP applies the full GeGeLU (clamping and the +1 on the
        # linear half) through GeGeLU_Activation; this is only the gate's
        # nonlinearity.
        is_gated = True
        activation_func = quick_gelu
    elif neox_args.activation == "reglu":
        is_gated = True
        activation_func = F.relu
    elif neox_args.activation == "bilinear":
        is_gated = True
        activation_func = lambda x: x
    elif neox_args.activation == "swiglu":
        is_gated = True
        activation_func = swish
    elif neox_args.activation == "glu":
        is_gated = True
        activation_func = F.sigmoid
    elif neox_args.activation == "gelu":
        if neox_args.onnx_safe and neox_args.bias_gelu_fusion:
            raise ValueError("onnx_safe + bias_gelu_fusion not compatible")
        if neox_args.onnx_safe:
            activation_func = erf_gelu
        elif neox_args.bias_gelu_fusion:
            activation_func = bias_gelu_impl
        else:
            activation_func = F.gelu
    elif neox_args.activation == "relu":
        activation_func = F.relu
    elif neox_args.activation == "softsign":
        activation_func = F.softsign
    elif neox_args.activation == "swish":
        activation_func = swish
    elif neox_args.activation == "mish":
        activation_func = mish
    elif neox_args.activation == "silu":
        activation_func = F.silu
    elif neox_args.activation == "squared_relu":
        activation_func = squared_relu
    else:
        raise ValueError(f"Activation function {neox_args.activation} not recognized")
    return activation_func, is_gated


###### BIAS GELU FUSION/ NO AUTOGRAD ################
# 1/sqrt(2*pi)-> 0.3989423
# 1/sqrt(2)   -> 0.70710678
# sqrt(2/pi)  -> 0.79788456
# this function is tanh approximation of gelu
# actual gelu is:
# x * 0.5 * (1.0 + torch.erf(x * 0.70710678))


@torch.jit.script
def bias_gelu(bias, y):
    x = bias + y
    return x * 0.5 * (1.0 + torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x)))


# gradient of tanh approximation of gelu
# gradient of actual gelu is:
# 0.5 * (1. + torch.erf(x * 0.70710678)) + 0.3989423 * x * torch.exp(-0.5 * x * x)
@torch.jit.script
def bias_gelu_back(g, bias, y):
    x = bias + y
    tanh_out = torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x))
    # sqrt(2/pi) * 3 * 0.044715 -> 0.1070322243
    ff = 0.5 * x * (
        (1 - tanh_out * tanh_out) * (0.79788456 + 0.1070322243 * x * x)
    ) + 0.5 * (1 + tanh_out)
    return ff * g


class GeLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, bias):
        ctx.save_for_backward(input, bias)
        return bias_gelu(bias, input)

    @staticmethod
    def backward(ctx, grad_output):
        input, bias = ctx.saved_tensors
        tmp = bias_gelu_back(grad_output, bias, input)
        return tmp, tmp


bias_gelu_impl = GeLUFunction.apply


# This is actually Python equivalent of torch.nn.functional.gelu(), also with type hints for ONNX exporter
@torch.jit.script
def erf_gelu(x):
    return (
        x
        * 0.5
        * (
            torch.erf(x / 1.41421).to(dtype=x.dtype)
            + torch.ones_like(x).to(dtype=x.dtype)
        )
    )


@torch.jit.script
def swish(x, beta: float = 1.0):
    return x * torch.sigmoid(beta * x)


# relu(x)^2, as in Primer (https://arxiv.org/abs/2109.08668) and Nemotron-4
@torch.jit.script
def squared_relu(x):
    return torch.square(F.relu(x))


@torch.jit.script
def mish(x):
    return x * torch.tanh(F.softplus(x))


@torch.jit.script
def quick_gelu(x):
    """Sigmoid approximation of GELU, x * sigmoid(1.702 * x)."""
    return x * torch.sigmoid(1.702 * x)


@torch.jit.script
def gegelu(x, gate, limit: Optional[float] = None):
    """Phi-3-small's GeGeLU: quick_gelu(gate) * (x + 1).

    With ``limit`` set, ``gate`` is clamped from above to ``limit`` and ``x``
    to ``[-limit, limit]``; infinite values are left unclamped, as in the
    reference implementation. ``x`` and ``gate`` are the two halves of the
    up-projection, already split by the caller.
    """
    if limit is not None:
        gate = torch.where(torch.isinf(gate), gate, gate.clamp(max=limit))
        x = torch.where(torch.isinf(x), x, x.clamp(min=-limit, max=limit))
    return quick_gelu(gate) * (x + 1)


def _inverse_softplus(value):
    """Returns r with softplus(r) == value, computed stably in float64."""
    value = torch.tensor(value, dtype=torch.float64)
    return value + torch.log(-torch.expm1(-value))


def xielu(x, alpha_p, alpha_n, beta: float, eps: float):
    """xIELU (Huang & Schlag 2024, https://arxiv.org/abs/2411.13010).

    `alpha_p` and `alpha_n` are the pre-softplus parameters. The operations are those
    of the Python path of Hugging Face's `XIELUActivation`, in the same order, so the
    outputs and gradients match it exactly in the same dtype.
    """
    alpha_p = F.softplus(alpha_p)
    alpha_n = beta + F.softplus(alpha_n)
    # a tensor, not clamp(max=eps), so that at x == eps the gradient is split
    # between the two arguments of torch.min as in Hugging Face
    eps = x.new_full((), eps)
    return torch.where(
        x > 0,
        alpha_p * x * x + beta * x,
        (torch.expm1(torch.min(x, eps)) - x) * alpha_n + beta * x,
    )


XIELU_KERNEL_URL = "https://github.com/nickjbrowning/XIELU"
_xielu_kernel = None


def xielu_kernel():
    """The fused xIELU CUDA kernel from nickjbrowning/XIELU, the one Hugging Face's
    XIELUActivation uses, loaded on first use. It is installed separately; see
    "xIELU Kernel" in the README."""
    global _xielu_kernel
    if _xielu_kernel is None:
        try:
            import xielu.ops  # noqa: F401 (registers torch.classes.xielu)
        except (ImportError, OSError) as e:
            raise ImportError(
                "`xielu_fusion: true` needs the xIELU CUDA kernel from "
                f"{XIELU_KERNEL_URL}, which could not be loaded ({e}). Install the "
                "version pinned in requirements/requirements-xielu.txt as described "
                'under "xIELU Kernel" in the README, or set `xielu_fusion: false`.'
            ) from e
        _xielu_kernel = torch.classes.xielu.XIELU()
    return _xielu_kernel


# The kernel counts elements in 32-bit ints.
XIELU_KERNEL_MAX_ELEMENTS = 2**31 - 1


def fused_xielu(x, alpha_p, alpha_n, beta: float, eps: float):
    """xIELU through the fused CUDA kernel, forward and backward.

    The kernel reads its input as a contiguous 3-D tensor whose last dimension is a
    multiple of 8, with parameters of the input's dtype, and only checks some of
    that, so this checks and arranges all of it.
    """
    width = x.shape[-1]
    if width % 8:
        raise ValueError(
            "The xIELU kernel (`xielu_fusion: true`) needs the activation's input "
            f"width to be a multiple of 8, but it is {width}: the MLP width on each "
            "tensor-parallel rank. Change the MLP width, or set `xielu_fusion: false`."
        )
    if x.numel() > XIELU_KERNEL_MAX_ELEMENTS:
        raise ValueError(
            "The xIELU kernel (`xielu_fusion: true`) counts elements in 32-bit "
            f"integers, so it takes at most {XIELU_KERNEL_MAX_ELEMENTS} of them, but "
            f"got {x.numel()}. Use a smaller micro batch, more tensor parallelism, "
            "or `xielu_fusion: false`."
        )
    shape = x.shape
    x = x.contiguous().view(-1, 1, width)
    if x.data_ptr() % 16:
        # its vectorized loads need aligned memory
        x = x.clone()
    output = xielu_kernel().forward(
        x,
        alpha_p.to(x.dtype),
        alpha_n.to(x.dtype),
        beta,
        eps,
        True,  # with_vector_loads, which the kernel's own module uses by default
    )
    return output.view(shape)


class XIELU(torch.nn.Module):
    """xIELU activation with learnable `alpha_p` and `alpha_n` (one of each per module).

    Both are stored before the softplus, as one-element tensors, like Hugging Face's
    `XIELUActivation`, and initialized so that `softplus(alpha_p) == alpha_p_init` and
    `beta + softplus(alpha_n) == alpha_n_init`. `beta` and `eps` are fixed.

    Under tensor parallelism every rank holds the same two scalars but applies them to
    its own shard of the MLP width, so each rank's gradients are partial sums. With
    `all_reduce_grads=True` they are summed across the model-parallel group in the
    backward pass, in one all-reduce for both scalars, so every rank steps with the
    full gradient and the copies stay identical.

    With `fused=True`, inputs on a CUDA device go through the fused kernel from
    nickjbrowning/XIELU (see `xielu_kernel`), which must then be installed. Inputs on
    other devices use the PyTorch implementation.
    """

    def __init__(
        self,
        alpha_p_init=0.8,
        alpha_n_init=0.8,
        beta=0.5,
        eps=-1e-6,
        dtype=None,
        all_reduce_grads=False,
        fused=False,
    ):
        super().__init__()
        if alpha_p_init <= 0:
            raise ValueError(f"xIELU needs alpha_p_init > 0, got {alpha_p_init}.")
        if alpha_n_init <= beta:
            raise ValueError(
                f"xIELU needs alpha_n_init > beta, got alpha_n_init={alpha_n_init} "
                f"and beta={beta}."
            )
        self.beta = float(beta)
        self.eps = float(eps)
        self.all_reduce_grads = all_reduce_grads
        self.alpha_p = torch.nn.Parameter(
            _inverse_softplus(alpha_p_init).reshape(1).to(dtype or torch.float)
        )
        self.alpha_n = torch.nn.Parameter(
            _inverse_softplus(alpha_n_init - beta).reshape(1).to(dtype or torch.float)
        )
        mark_weight_decay_group([self.alpha_p, self.alpha_n], "activations")
        self.fused = fused
        if fused:
            # fail while building the model, not in its first forward pass
            xielu_kernel()

    def forward(self, x):
        alpha_p, alpha_n = self.alpha_p, self.alpha_n
        if self.all_reduce_grads:
            # identity forward, all-reduce of the gradient in the backward pass
            alpha_p, alpha_n = mpu.copy_to_model_parallel_region(
                torch.cat((alpha_p, alpha_n))
            ).split(1)
        if self.fused and x.is_cuda:
            return fused_xielu(x, alpha_p, alpha_n, self.beta, self.eps)
        return xielu(x, alpha_p, alpha_n, self.beta, self.eps)

    def extra_repr(self):
        return f"beta={self.beta}, eps={self.eps}, fused={self.fused}"
