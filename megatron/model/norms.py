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


def get_norm(neox_args, norm_type=None):
    norm_type = norm_type or neox_args.norm
    if norm_type == "rmsnorm":
        eps = neox_args.rms_norm_epsilon
        if neox_args.rmsnorm_fusion:
            from .fused_layer_norm import MixedFusedRMSNorm

            norm = MixedFusedRMSNorm
        else:
            norm = RMSNorm
    elif norm_type == "layernorm":
        eps = neox_args.layernorm_epsilon
        if neox_args.layernorm_fusion:
            from .fused_layer_norm import MixedFusedLayerNorm

            norm = MixedFusedLayerNorm
        else:
            norm = (
                LayerNorm
                if neox_args.use_bias_in_norms
                else partial(LayerNorm, bias=False)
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

        norm = TERMSNorm
        eps = neox_args.rms_norm_epsilon
    elif norm_type == "te_layernorm":
        from .transformer_engine import TELayerNorm

        norm = TELayerNorm
        eps = neox_args.layernorm_epsilon
    else:
        raise ValueError(f"norm {norm_type} not recognized")
    return norm, eps


class RMSNorm(torch.nn.Module):
    def __init__(self, dim, p=-1.0, eps=1e-8, bias=False):
        """
            Root Mean Square Layer Normalization
        :param dim: model size
        :param p: partial RMSNorm, valid value [0, 1], default -1.0 (disabled)
        :param eps:  epsilon value, default 1e-8
        :param bias: whether use bias term for RMSNorm, disabled by
            default because RMSNorm doesn't enforce re-centering invariance.
        """
        super(RMSNorm, self).__init__()

        self.eps = eps
        self.d = dim
        self.p = p
        self.bias = bias

        self.scale = torch.nn.Parameter(torch.ones(dim))
        self.register_parameter("scale", self.scale)

        if self.bias:
            self.offset = torch.nn.Parameter(torch.zeros(dim))
            self.register_parameter("offset", self.offset)

    def forward(self, x):
        dtype = x.dtype
        x = x.to(torch.float32)
        # Estimate the RMS from a prefix, but normalize the entire input.
        # Use full RMS when the requested prefix would contain no elements.
        sample = x
        if 0.0 < self.p < 1.0:
            partial_size = int(x.shape[-1] * self.p)
            if partial_size > 0:
                sample = x[..., :partial_size]

        variance = sample.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)

        if self.bias:
            return (self.scale * x_normed + self.offset).to(dtype)

        return (self.scale * x_normed).to(dtype)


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
