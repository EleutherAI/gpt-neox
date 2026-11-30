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
        if self.p >= 0.0 and self.p <= 1.0:
            partial_size = int(self.d * self.p)
            x, _ = torch.split(x, [partial_size, self.d - partial_size], dim=-1)

        x = x.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)

        if self.bias:
            return self.scale * x_normed + self.offset

        return (self.scale * x_normed).to(dtype)


def get_per_head_norm(neox_args, norm_type=None):
    """Norm class and eps for Q/K norms with a separate weight for each head."""
    norm_type = norm_type or neox_args.norm
    if norm_type == "layernorm":
        norm = partial(PerHeadLayerNorm, bias=neox_args.use_bias_in_norms)
        return norm, neox_args.layernorm_epsilon
    if norm_type == "rmsnorm":
        return PerHeadRMSNorm, neox_args.rms_norm_epsilon
    raise ValueError(f"norm {norm_type} does not support per-head weights")


class PerHeadLayerNorm(torch.nn.Module):
    """LayerNorm over each head's dims, with a separate weight (and bias) per head.

    Takes [..., num_heads, head_dim] and normalizes over head_dim, like
    LayerNorm([head_dim]), but learns [num_heads, head_dim] weights, as HF's
    CohereLayerNorm does for Command R+. Computes in fp32 like CohereLayerNorm.
    """

    def __init__(self, num_heads, head_dim, eps=1e-5, bias=True):
        super().__init__()
        self.head_dim = head_dim
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(num_heads, head_dim))
        if bias:
            self.bias = torch.nn.Parameter(torch.zeros(num_heads, head_dim))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        dtype = x.dtype
        x = torch.nn.functional.layer_norm(x.float(), (self.head_dim,), eps=self.eps)
        x = x * self.weight.float()
        if self.bias is not None:
            x = x + self.bias.float()
        return x.to(dtype)


class PerHeadRMSNorm(torch.nn.Module):
    """RMSNorm over each head's dims, with a separate scale per head.

    Takes [..., num_heads, head_dim] and normalizes over head_dim, like
    RMSNorm(head_dim), but learns a [num_heads, head_dim] scale.
    """

    def __init__(self, num_heads, head_dim, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.scale = torch.nn.Parameter(torch.ones(num_heads, head_dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.to(torch.float32)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.scale * x).to(dtype)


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
