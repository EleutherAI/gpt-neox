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


def get_norm(neox_args, norm_type=None, grouped=False):
    """
    Return the norm class and its epsilon.

    `grouped=True` applies `rmsnorm_num_groups`. Only the transformer layer's
    input/post-attention norms and the final norm ask for it; Q/K, gMLP and
    Mamba norms always normalize over their full width.
    """
    norm_type = norm_type or neox_args.norm
    if norm_type == "rmsnorm":
        eps = neox_args.rms_norm_epsilon
        if neox_args.rmsnorm_fusion:
            from .fused_layer_norm import MixedFusedRMSNorm

            norm = MixedFusedRMSNorm
        elif grouped and neox_args.rmsnorm_num_groups > 1:
            norm = partial(RMSNorm, num_groups=neox_args.rmsnorm_num_groups)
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
    def __init__(self, dim, p=-1.0, eps=1e-8, bias=False, num_groups=1):
        """
            Root Mean Square Layer Normalization
        :param dim: model size
        :param p: partial RMSNorm, valid value [0, 1], default -1.0 (disabled)
        :param eps:  epsilon value, default 1e-8
        :param bias: whether use bias term for RMSNorm, disabled by
            default because RMSNorm doesn't enforce re-centering invariance.
        :param num_groups: split the last dimension into this many contiguous
            groups and normalize each by its own RMS. The scale still has one
            value per channel. Default 1 (normalize over the full dimension).
        """
        super(RMSNorm, self).__init__()

        if num_groups != 1 and (num_groups < 1 or dim % num_groups != 0):
            raise ValueError(
                f"RMSNorm dim ({dim}) must be divisible by num_groups ({num_groups})"
            )
        if num_groups > 1 and 0.0 <= p <= 1.0:
            raise ValueError("Partial RMSNorm (p) does not support num_groups > 1")

        self.eps = eps
        self.d = dim
        self.p = p
        self.bias = bias
        self.num_groups = num_groups

        self.scale = torch.nn.Parameter(torch.ones(dim))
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
        if self.num_groups > 1:
            x = x.reshape(*x.shape[:-1], self.num_groups, -1)
        variance = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)
        if self.num_groups > 1:
            x_normed = x_normed.reshape(*x_normed.shape[:-2], -1)

        if self.bias:
            return self.scale * x_normed + self.offset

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
