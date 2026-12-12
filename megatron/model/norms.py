# Copyright (c) 2025, EleutherAI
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

from functools import partial
import torch
from torch.nn import LayerNorm as LayerNorm


def get_norm(neox_args, norm_type=None, zero_centered_gamma=None):
    if zero_centered_gamma is None:
        # Apply zero_centered_gamma to transformer layer norms and final norm
        # (norm_type is None); QK/V norms pass an explicit norm_type and keep
        # standard 1-centered weights.
        zero_centered_gamma = (
            getattr(neox_args, "zero_centered_gamma", False)
            if norm_type is None
            else False
        )
    norm_type = norm_type or neox_args.norm
    if norm_type == "rmsnorm":
        eps = neox_args.rms_norm_epsilon
        if neox_args.rmsnorm_fusion:
            from .fused_layer_norm import MixedFusedRMSNorm

            norm = (
                partial(MixedFusedRMSNorm, apply_rmsnorm_1p=True)
                if zero_centered_gamma
                else MixedFusedRMSNorm
            )
        else:
            norm = (
                partial(RMSNorm, zero_centered_gamma=True)
                if zero_centered_gamma
                else RMSNorm
            )
    elif norm_type == "layernorm":
        eps = neox_args.layernorm_epsilon
        if neox_args.layernorm_fusion:
            from .fused_layer_norm import MixedFusedLayerNorm

            norm = (
                partial(MixedFusedLayerNorm, apply_layernorm_1p=True)
                if zero_centered_gamma
                else MixedFusedLayerNorm
            )
        else:
            ln_cls = LayerNorm1p if zero_centered_gamma else LayerNorm
            norm = (
                ln_cls
                if neox_args.use_bias_in_norms
                else partial(ln_cls, bias=False)
            )
    elif norm_type == "non_parametric_layernorm":
        eps = neox_args.layernorm_epsilon
        if neox_args.layernorm_fusion and norm_type == neox_args.norm:
            raise ValueError(
                f"neox_args.layernorm_fusion not supported for non_parametric_layernorm"
            )
        else:
            norm = NonParametricLayernorm
    elif norm_type == "non_parametric_rmsnorm":
        eps = neox_args.rms_norm_epsilon
        if neox_args.rmsnorm_fusion and norm_type == neox_args.norm:
            raise ValueError(
                "neox_args.rmsnorm_fusion not supported for non_parametric_rmsnorm"
            )
        else:
            norm = NonParametricRMSNorm
    elif norm_type == "scalenorm":
        eps = neox_args.scalenorm_epsilon
        norm = ScaleNorm
    elif norm_type == "te_rmsnorm":
        from .transformer_engine import TERMSNorm

        norm = (
            partial(TERMSNorm, zero_centered_gamma=True)
            if zero_centered_gamma
            else TERMSNorm
        )
        eps = neox_args.rms_norm_epsilon
    elif norm_type == "te_layernorm":
        from .transformer_engine import TELayerNorm

        norm = (
            partial(TELayerNorm, zero_centered_gamma=True)
            if zero_centered_gamma
            else TELayerNorm
        )
        eps = neox_args.layernorm_epsilon
    else:
        raise ValueError(f"norm {norm_type} not recognized")
    return norm, eps


class LayerNorm1p(LayerNorm):
    """LayerNorm with zero-centered gamma (weights stored as offset from 1)."""

    def reset_parameters(self):
        if self.elementwise_affine:
            torch.nn.init.zeros_(self.weight)
            if self.bias is not None:
                torch.nn.init.zeros_(self.bias)

    def forward(self, input):
        weight = self.weight + 1.0 if self.elementwise_affine else None
        return torch.nn.functional.layer_norm(
            input, self.normalized_shape, weight, self.bias, self.eps
        )


class RMSNorm(torch.nn.Module):
    def __init__(self, dim, p=-1.0, eps=1e-8, bias=False, zero_centered_gamma=False):
        """
            Root Mean Square Layer Normalization
        :param dim: model size
        :param p: partial RMSNorm, valid value [0, 1], default -1.0 (disabled)
        :param eps:  epsilon value, default 1e-8
        :param bias: whether use bias term for RMSNorm, disabled by
            default because RMSNorm doesn't enforce re-centering invariance.
        :param zero_centered_gamma: whether to store scale as an offset from 1
            (initialized to 0 and applied as ``1 + scale``).
        """
        super(RMSNorm, self).__init__()

        self.eps = eps
        self.d = dim
        self.p = p
        self.bias = bias
        self.zero_centered_gamma = zero_centered_gamma

        init_scale = torch.zeros(dim) if zero_centered_gamma else torch.ones(dim)
        self.scale = torch.nn.Parameter(init_scale)
        self.register_parameter("scale", self.scale)

        if self.bias:
            self.offset = torch.nn.Parameter(torch.zeros(dim))
            self.register_parameter("offset", self.offset)

    def forward(self, x):
        dtype = x.dtype
        if self.p >= 0.0 and self.p <= 1.0:
            partial_size = int(self.d * self.p)
            x, _ = torch.split(x, [partial_size, self.d - partial_size], dim=-1)

        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)

        scale = (
            self.scale.to(x_normed.dtype) + 1.0
            if self.zero_centered_gamma
            else self.scale
        )
        if self.bias:
            return scale * x_normed + self.offset

        return (scale * x_normed).to(dtype)


class ScaleNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.g = torch.nn.Parameter(torch.ones(1))
        self.eps = eps

    def forward(self, x):
        n = torch.norm(x, dim=-1, keepdim=True).clamp(min=self.eps)
        return x / n * self.g


class NonParametricLayernorm(torch.nn.LayerNorm):
    def __init__(self, dim, eps=1e-5):
        # elementwise_affine=False already drops the bias; `bias=` needs torch>=2.1.
        super().__init__(normalized_shape=dim, eps=eps, elementwise_affine=False)


class NonParametricRMSNorm(torch.nn.Module):
    """RMSNorm without a learned scale: x / sqrt(mean(x^2) + eps)."""

    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(variance + self.eps)).to(dtype)
