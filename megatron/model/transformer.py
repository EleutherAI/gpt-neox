# # Copyright (c) 2025, EleutherAI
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

"""Transformer."""

import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.distributed.nn.functional import (
    all_reduce as differentiable_all_reduce,
)
import packaging.version
from importlib.metadata import version

from .norms import get_norm
from megatron.neox_arguments.arguments import (
    _SANDWICH_NORM_PLACEMENTS,
    _validate_norm_placement_args,
)
from megatron import mpu
from megatron.model.fused_softmax import FusedScaleMaskSoftmax
from megatron.model.parameterization import output_multiplier, residual_multiplier
from megatron.model.activations import gegelu, get_activation
from megatron.model.utils import (
    exists,
    get_fusion_type,
    mark_weight_decay_group,
    reduce_weight_grads_from_model_parallel_region,
)
from megatron.model.positional_embeddings import (
    RotaryEmbedding,
    apply_rotary_pos_emb_torch,
    apply_rotary_pos_emb,
    AliBi,
)
from megatron.model.fused_rope import (
    FusedRoPEFunc,
    fused_apply_rotary_pos_emb_cached,
)
from megatron.model.fused_bias_dropout import (
    get_bias_dropout_add,
    bias_dropout_add_fused_train,
    bias_dropout_add_fused_inference,
)

try:
    from flash_attn.ops.activations import swiglu
except ImportError:
    swiglu = None

from .utils import get_parallel_linear

# flags required to enable jit fusion kernels
torch._C._jit_set_profiling_mode(False)
torch._C._jit_set_profiling_executor(False)
torch._C._jit_override_can_fuse_on_cpu(True)
torch._C._jit_override_can_fuse_on_gpu(True)

""" We use the following notation throughout this file:
     h: hidden size
     n: number of attention heads
     kv: number of key or value heads
     p: number of model parallel partitions
     np: n/p
     kvp: kv/p
     hp: h/p
     hn: h/n
     b: batch size
     s: sequence length
     l: number of layers
    Transformer takes input of size [s, b, h] and returns a
    tensor of the same size. We use the following arguments:
        hyperparameters: transformer hyperparameters
        attention_mask_func: a function that takes `unmasked-attention-scores`
            with size [b, np, s, s] and an `attention-mask` and will apply
            the masking. The function should return a masked score of the
            same size [b, np, s, s].
               masked-attention-scores = attention_mask_func(
                                     unmasked-attention-scores, attention-mask)
"""


def _norm_family(norm_type):
    if norm_type in ("rmsnorm", "non_parametric_rmsnorm"):
        return "rmsnorm"
    if norm_type in ("layernorm", "non_parametric_layernorm"):
        return "layernorm"
    if norm_type == "scalenorm":
        return "scalenorm"
    raise ValueError(f"norm {norm_type} not recognized")


def _configure_attn_norm_tp_grads(norms, norm_layout, norm_type, across_tp, world_size):
    """Set how each Q/K/V norm parameter's gradient is handled across TP ranks.

    `norm_layout` is the `qk_norm_type` / `v_norm_type` the norms were built for.
    A norm passed more than once (e.g. a Q/K norm shared by Q and K) is handled once.
    """
    # dict.fromkeys dedups by module identity while keeping order.
    parameters = [
        parameter for norm in dict.fromkeys(norms) for parameter in norm.parameters()
    ]
    for parameter in parameters:
        # Handled per mode below, so opt out of the generic sequence-parallel hook.
        parameter.skip_sequence_parallel_grad_sync = True
        if world_size == 1:
            continue
        if norm_layout == "per_head":
            # Replicated on every rank, but each rank only sees its own heads.
            parameter.register_hook(reduce_weight_grads_from_model_parallel_region)
        elif not (across_tp and norm_type == "scalenorm"):
            # Each rank owns a slice. (Cross-TP ScaleNorm's g is replicated and
            # already summed in _apply_norms_across_tp.)
            parameter.model_parallel = True
            parameter.partition_dim = 0
            parameter.partition_stride = 1


def _configure_qk_norm_tp_grads(
    q_norm, k_norm, qk_norm_type, norm_type, across_tp, world_size
):
    """Set how each Q/K norm parameter's gradient is handled across TP ranks."""
    _configure_attn_norm_tp_grads(
        (q_norm, k_norm), qk_norm_type, norm_type, across_tp, world_size
    )


def _clamped_l2_norm_from_sum_of_squares(sum_of_squares, eps):
    """Return ``max(sqrt(sum_of_squares), eps)`` with a zero gradient where the sum
    is zero, as ``torch.norm`` has, instead of the NaN from sqrt's infinite slope."""
    is_zero = sum_of_squares == 0
    safe_sum_of_squares = torch.where(
        is_zero, torch.ones_like(sum_of_squares), sum_of_squares
    )
    l2_norm = torch.where(
        is_zero, torch.zeros_like(sum_of_squares), safe_sum_of_squares.sqrt()
    )
    return l2_norm.clamp_min(eps)


def _apply_norms_across_tp(
    layers,
    norms,
    norm_type,
    model_parallel_world_size,
    model_parallel_group=None,
):
    """Normalize TP-sharded tensors with one packed statistics all-reduce.

    Each tensor in `layers` is normalized over its last dimension, as if that
    dimension were gathered from every TP rank, by the norm at the same index
    of `norms`. All of the tensors' statistics are packed into a single
    collective. The differentiable collective performs the corresponding packed
    reduction in backward so gradients include contributions from every TP shard.
    """
    if any(layer.shape[:-1] != layers[0].shape[:-1] for layer in layers[1:]):
        raise ValueError(
            "Tensors must have matching leading dimensions for cross-TP "
            "normalization."
        )

    norm_family = _norm_family(norm_type)
    floats = [layer.float() for layer in layers]
    stats = []
    for layer_float in floats:
        if norm_family == "layernorm":
            # LayerNorm needs both first and second moments. Raw moments allow
            # all statistics to use one standard SUM all-reduce.
            stats.append(layer_float.sum(dim=-1))
        # RMSNorm and ScaleNorm only need the second moment / squared L2 norm.
        stats.append(layer_float.pow(2).sum(dim=-1))
    packed_stats = torch.stack(stats, dim=-1)
    if model_parallel_world_size > 1:
        packed_stats = differentiable_all_reduce(
            packed_stats,
            op=torch.distributed.ReduceOp.SUM,
            group=model_parallel_group,
        )

    if norm_family == "scalenorm":
        # ScaleNorm's scalar g is replicated, unlike the vector affine
        # parameters of the other norms. Copy it through the TP autograd region
        # so its gradient is summed across ranks. Packing every tensor's g keeps
        # this to one additional backward-only reduction.
        scales = torch.stack([norm.g[0] for norm in norms])
        if model_parallel_world_size > 1:
            scales = mpu.copy_to_model_parallel_region(scales)

    outputs = []
    for i, (layer, layer_float, norm) in enumerate(zip(layers, floats, norms)):
        count = layer.size(-1) * model_parallel_world_size
        if norm_family == "layernorm":
            mean = packed_stats[..., 2 * i : 2 * i + 1] / count
            # Raw-moment variance can be slightly negative from floating-point cancellation.
            variance = (
                packed_stats[..., 2 * i + 1 : 2 * i + 2] / count - mean.pow(2)
            ).clamp_min(0.0)
            normed = (layer_float - mean) * torch.rsqrt(variance + norm.eps)
            if getattr(norm, "weight", None) is not None:
                normed = normed * norm.weight
            if getattr(norm, "bias", None) is not None:
                normed = normed + norm.bias
        elif norm_family == "rmsnorm":
            mean_square = packed_stats[..., i : i + 1] / count
            normed = layer_float * torch.rsqrt(mean_square + norm.eps)
            # Non-parametric RMSNorm has no scale.
            if getattr(norm, "scale", None) is not None:
                normed = normed * norm.scale
        else:
            l2_norm = _clamped_l2_norm_from_sum_of_squares(
                packed_stats[..., i : i + 1], norm.eps
            )
            normed = layer_float / l2_norm * scales[i]
        outputs.append(normed.to(layer.dtype))
    return outputs


def _apply_qk_norm_across_tp(
    query_layer,
    key_layer,
    q_layernorm,
    k_layernorm,
    norm_type,
    model_parallel_world_size,
    model_parallel_group=None,
):
    """Normalize TP-sharded Q and K with one packed statistics all-reduce."""
    if query_layer.shape[:-1] != key_layer.shape[:-1]:
        raise ValueError(
            "Query and key tensors must have matching leading dimensions for "
            "cross-TP QK normalization."
        )
    query_layer, key_layer = _apply_norms_across_tp(
        (query_layer, key_layer),
        (q_layernorm, k_layernorm),
        norm_type,
        model_parallel_world_size,
        model_parallel_group,
    )
    return query_layer, key_layer


class ParallelMLP(nn.Module):
    """MLP.

    MLP will take the input with h hidden state, project it to 4*h
    hidden dimension, perform nonlinear transformation, and project the
    state back into h hidden dimension. At the end, dropout is also
    applied.
    """

    def __init__(
        self,
        neox_args,
        init_method,
        output_layer_init_method,
        parallel_output=False,
        multiple_of=256,
    ):
        super().__init__()
        assert (
            neox_args.intermediate_size == None or neox_args.expansion_factor == None
        ), "Must pass either the absolute intermediate size or the relative expansion factor for the mamba projections"

        self.activation_func, self.is_gated = get_activation(neox_args)
        self.activation_type = neox_args.activation
        self.bias_gelu_fusion = neox_args.bias_gelu_fusion
        self.multiple_of = multiple_of

        ColumnParallelLinear, RowParallelLinear = get_parallel_linear(neox_args)

        if neox_args.intermediate_size:
            ffn_dim = neox_args.intermediate_size
        elif neox_args.expansion_factor:
            ffn_dim = int(neox_args.expansion_factor * neox_args.hidden_size)
        else:
            # 4h is default for ffn_dim
            ffn_dim = 4 * neox_args.hidden_size
        ffn_dim_in = ffn_dim
        if self.is_gated:
            # set activation function to be gated implementation
            self.activation_func = Gated_Activation(
                self.activation_func,
                (swiglu is not None)
                and (neox_args.activation == "swiglu")
                and neox_args.use_flashattn_swiglu,
                use_gegelu=neox_args.activation == "gegelu",
                gegelu_limit=neox_args.gegelu_limit,
            )
            # auto scale so gated activations has equal parameters
            ffn_dim = int(ffn_dim * 2 / 3)
            ffn_dim_in = ffn_dim // 2
        # set multiple
        ffn_dim = int(
            (2 * self.multiple_of)
            * ((ffn_dim + (2 * multiple_of) - 1) // (2 * multiple_of))
        )
        ffn_dim_in = int(
            self.multiple_of * ((ffn_dim_in + multiple_of - 1) // multiple_of)
        )
        self.linear1 = ColumnParallelLinear(
            neox_args=neox_args,
            input_size=neox_args.hidden_size,
            output_size=ffn_dim,
            gather_output=False,
            init_method=init_method,
            skip_bias_add=True,
            bias=neox_args.use_bias_in_mlp,
        )
        # Project back to h.
        self.linear2 = RowParallelLinear(
            neox_args=neox_args,
            input_size=ffn_dim_in,
            output_size=neox_args.hidden_size,
            input_is_parallel=True,
            init_method=output_layer_init_method,
            parallel_output=parallel_output,
            skip_bias_add=True,
            bias=neox_args.use_bias_in_mlp,
        )

    def forward(self, hidden_states):
        # [s, b, intermediate_size]
        intermediate_parallel, bias_parallel = self.linear1(hidden_states)
        if self.is_gated or (self.activation_type == "gelu" and self.bias_gelu_fusion):
            intermediate_parallel = self.activation_func(
                intermediate_parallel, bias_parallel
            )
        else:
            if bias_parallel is not None:
                intermediate_parallel = intermediate_parallel + bias_parallel
            intermediate_parallel = self.activation_func(intermediate_parallel)

        # [s, b, h]
        output, output_bias = self.linear2(intermediate_parallel)
        return output, output_bias


class Gated_Activation(torch.nn.Module):
    def __init__(
        self, activation_func, use_swiglu=False, use_gegelu=False, gegelu_limit=None
    ):
        super().__init__()
        self.activation_func = activation_func
        self.use_swiglu = use_swiglu
        self.use_gegelu = use_gegelu
        self.gegelu_limit = gegelu_limit

    def forward(self, x, bias=None):
        x, gate = x.chunk(2, dim=-1)
        if bias is not None:
            bias_1, bias_2 = bias.chunk(2, dim=-1)
            x = x + bias_1
            gate = gate + bias_2
        if self.use_gegelu:
            # Phi-3-small interleaves the halves in its up_proj (gate on even
            # rows, x on odd rows); converters must move them into this layout.
            return gegelu(x, gate, self.gegelu_limit)
        if not self.use_swiglu:
            intermediate_parallel = self.activation_func(gate)
            return intermediate_parallel * x
        else:
            return swiglu(gate, x)


class ParallelLinear(nn.Module):
    """
    A Parallel Linear Layer transforming the transformer outputs from hidden_size -> vocab_size
    """

    def __init__(
        self,
        neox_args,
        parallel_output=True,
        init_method=nn.init.xavier_normal_,
    ):
        super().__init__()

        ColumnParallelLinear, RowParallelLinear = get_parallel_linear(neox_args)

        self.is_rm = neox_args.train_impl == "rm"
        self.output_multiplier = output_multiplier(neox_args)
        parallelism = neox_args.output_layer_parallelism if not self.is_rm else "row"
        if parallelism == "column":
            self.final_linear = ColumnParallelLinear(
                neox_args=neox_args,
                input_size=neox_args.hidden_size,
                output_size=neox_args.padded_vocab_size,
                # Under mup / completep the bias is added after output_multiplier
                # scales the input in forward(), so it is not scaled with width.
                bias=neox_args.use_bias_in_output_layer,
                init_method=init_method,
                gather_output=not parallel_output,
                skip_bias_add=False,
                seq_dim=1,  # important: must mark that this layer receives shape [b, s, h] not [s, b, h] and so Seq. Parallel comms must gather along dim=1 rather than dim=0
            )
        else:
            if not self.is_rm:
                print(
                    'ERROR: Output layer parallelism over the hidden dim is currently broken (https://github.com/EleutherAI/gpt-neox/issues/905). Please run with output_layer_parallelism = "column" until this issue is fixed.'
                )
                exit()
                # self.final_linear = mpu.RowParallelLinear(
                #     neox_args=neox_args,
                #     input_size=neox_args.hidden_size,
                #     output_size=neox_args.padded_vocab_size,
                #     bias=False,
                #     input_is_parallel=False,
                #     init_method=init_method,
                #     parallel_output=parallel_output,
                #     skip_bias_add=False,
                # )
            else:  # Not using cross entropy loss for RMs
                self.rm_linear = RowParallelLinear(
                    neox_args=neox_args,
                    input_size=neox_args.hidden_size,
                    output_size=1,
                    bias=False,
                    input_is_parallel=False,
                    init_method=init_method,
                    parallel_output=False,
                    skip_bias_add=False,
                )

        # the untied output projection (or the reward-model head)
        mark_weight_decay_group(self.parameters(), "output_layer")

    def forward(self, hidden_states):
        if self.output_multiplier != 1.0:
            hidden_states = hidden_states * self.output_multiplier
        if not self.is_rm:
            return self.final_linear(hidden_states)
        else:
            return self.rm_linear(hidden_states)


def _get_attention_scaling(
    hidden_size_per_attention_head,
    layer_number,
    apply_query_key_layer_scaling,
    mup,
    mup_attn_temp,
):
    coeff = None
    norm_factor = math.sqrt(hidden_size_per_attention_head)

    if apply_query_key_layer_scaling:
        coeff = max(1, layer_number)
        norm_factor *= coeff

    if mup:
        # μP uses 1 / head_dim attention scaling.
        norm_factor = hidden_size_per_attention_head
        if coeff is not None:
            norm_factor *= coeff
        if mup_attn_temp != 1.0:
            coeff = (coeff if coeff is not None else 1.0) / mup_attn_temp

    return norm_factor, coeff


class ParallelSelfAttention(nn.Module):
    """Parallel self-attention layer abstract class.

    Self-attention layer takes input with size [b, s, h]
    and returns output of the same size.
    """

    def __init__(
        self,
        neox_args,
        attention_mask_func,
        init_method,
        output_layer_init_method,
        layer_number,
        rpe=None,
        rotary=False,
        use_cache=False,
        parallel_output=False,
    ):
        super().__init__()

        ColumnParallelLinear, RowParallelLinear = get_parallel_linear(neox_args)

        self.fp16 = neox_args.precision == "fp16"
        self.bf16 = neox_args.precision == "bfloat16"
        self.attention_mask_func = attention_mask_func
        self.apply_query_key_layer_scaling = neox_args.apply_query_key_layer_scaling
        self.use_cache = use_cache
        self.attention_softmax_in_fp32 = neox_args.attention_softmax_in_fp32
        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True
        if neox_args.parameterization != "sp" and neox_args.mup_attn_temp != 1.0:
            # FusedScaleMaskSoftmax requires fp32 softmax when a scale is set.
            self.attention_softmax_in_fp32 = True
        self.layer_number = layer_number
        # Per attention head and per partition values.
        world_size = mpu.get_model_parallel_world_size()
        self.hidden_size_per_partition = mpu.divide(neox_args.hidden_size, world_size)
        self.hidden_size_per_attention_head = mpu.divide(
            neox_args.hidden_size, neox_args.num_attention_heads
        )
        self.num_attention_heads_per_partition = mpu.divide(
            neox_args.num_attention_heads, world_size
        )
        self.pos_emb = neox_args.pos_emb

        self.use_qk_norm = neox_args.use_qk_norm
        self.qk_norm_type = neox_args.qk_norm_type
        self.qk_norm_across_tp = neox_args.qk_norm_across_tp
        self.qk_norm_model_parallel_world_size = world_size
        self.qk_norm_name = neox_args.qk_norm or neox_args.norm

        self.use_v_norm = neox_args.use_v_norm
        self.v_norm_type = neox_args.v_norm_type
        self.v_norm_across_tp = neox_args.v_norm_across_tp
        self.v_norm_model_parallel_world_size = world_size
        self.v_norm_name = neox_args.v_norm or neox_args.norm

        self.sliding_window_width = neox_args.sliding_window_width

        if (
            not neox_args.num_kv_heads
            or neox_args.num_kv_heads == neox_args.num_attention_heads
        ):
            self.gqa = False
        else:
            self.gqa = True
        if self.gqa:
            self.num_kv_heads_per_partition = mpu.divide(
                neox_args.num_kv_heads, world_size
            )  # we do not yet clone KV heads in MQA across TP ranks...
            self.kv_hidden_size = (
                neox_args.num_kv_heads * self.hidden_size_per_attention_head
            )  # how large the total hidden dim for each of K and V is
        else:
            self.num_kv_heads_per_partition = self.num_attention_heads_per_partition
            self.kv_hidden_size = neox_args.hidden_size

        # QK Normalization https://arxiv.org/abs/2302.05442
        if self.use_qk_norm:
            norm, eps = get_norm(neox_args, self.qk_norm_name)
            # All neox norms reduce over the *last* dimension, so the normalized
            # size is expressed as a 1-D shape

            if self.qk_norm_type == "per_head":
                # "per_head": normalize over [*, H]
                q_norm_size = self.hidden_size_per_attention_head
                k_norm_size = self.hidden_size_per_attention_head

            elif self.qk_norm_type == "across_heads":
                # "across_heads": normalize over [*, N * H]
                # With GQA the query and key have different head counts, so the
                # two norm sizes differ. Without GQA q_norm_size == k_norm_size
                q_norm_size = (
                    self.num_attention_heads_per_partition
                    * self.hidden_size_per_attention_head
                )
                k_norm_size = (
                    self.num_kv_heads_per_partition
                    * self.hidden_size_per_attention_head
                )

            else:
                raise ValueError(
                    f"Invalid qk_norm_type {self.qk_norm_type!r}; "
                    "expected 'per_head' or 'across_heads'."
                )

            self.qk_norm_separate = neox_args.qk_norm_separate
            self.q_layernorm = norm([q_norm_size], eps=eps)
            if self.qk_norm_separate:
                self.k_layernorm = norm([k_norm_size], eps=eps)
            else:
                # Shared: checkpoints store the same tensors under both names.
                self.k_layernorm = self.q_layernorm
            _configure_qk_norm_tp_grads(
                self.q_layernorm,
                self.k_layernorm,
                self.qk_norm_type,
                self.qk_norm_name,
                self.qk_norm_across_tp,
                world_size,
            )

        # V Normalization (e.g. Gemma 4)
        if self.use_v_norm:
            norm, eps = get_norm(neox_args, self.v_norm_name)
            if self.v_norm_type == "per_head":
                # "per_head": normalize over [*, H], one norm shared by all heads
                v_norm_size = self.hidden_size_per_attention_head
            elif self.v_norm_type == "across_heads":
                # "across_heads": normalize over this rank's KV heads, [*, N_kv * H]
                v_norm_size = (
                    self.num_kv_heads_per_partition
                    * self.hidden_size_per_attention_head
                )
            else:
                raise ValueError(
                    f"Invalid v_norm_type {self.v_norm_type!r}; "
                    "expected 'per_head' or 'across_heads'."
                )
            self.v_layernorm = norm([v_norm_size], eps=eps)
            _configure_attn_norm_tp_grads(
                (self.v_layernorm,),
                self.v_norm_type,
                self.v_norm_name,
                self.v_norm_across_tp,
                world_size,
            )

        # (Q/K/V projection bias, output projection bias)
        qkv_bias, dense_bias = {
            "all": (True, True),
            "none": (False, False),
            "qkv": (True, False),
        }[neox_args.use_bias_in_attn_linear]

        if not self.gqa:
            # Strided linear layer.
            self.query_key_value = ColumnParallelLinear(
                neox_args=neox_args,
                input_size=neox_args.hidden_size,
                output_size=3 * neox_args.hidden_size,
                gather_output=False,
                init_method=init_method,
                bias=qkv_bias,
            )
        else:
            # QKV proj is smaller if we are using GQA / MQA
            self.query_key_value = ColumnParallelLinear(
                neox_args=neox_args,
                input_size=neox_args.hidden_size,
                output_size=neox_args.hidden_size + 2 * self.kv_hidden_size,
                gather_output=False,
                init_method=init_method,
                bias=qkv_bias,
            )

        self.norm_factor, coeff = _get_attention_scaling(
            hidden_size_per_attention_head=self.hidden_size_per_attention_head,
            layer_number=self.layer_number,
            apply_query_key_layer_scaling=self.apply_query_key_layer_scaling,
            mup=neox_args.parameterization != "sp",
            mup_attn_temp=neox_args.mup_attn_temp,
        )
        # Flash Attention applies one score scale, which defaults to 1/sqrt(head_dim).
        # μP and CompleteP use 1/(head_dim * mup_attn_temp) instead.
        self.flash_softmax_scale = (
            None
            if neox_args.parameterization == "sp"
            else (coeff if coeff is not None else 1.0) / self.norm_factor
        )

        self.rpe = rpe

        if self.pos_emb == "alibi":
            self.alibi_embed = AliBi(
                neox_args.num_attention_heads,
                neox_args.model_parallel_size,
                mpu.get_model_parallel_rank(),
            )

        # TODO: this arg shouldn't need to be passed in - get from neox_args
        if rotary:
            if neox_args.rotary_pct == 1:
                self.rotary_ndims = None
            else:
                assert neox_args.rotary_pct < 1
                self.rotary_ndims = int(
                    self.hidden_size_per_attention_head * neox_args.rotary_pct
                )
            dim = (
                self.rotary_ndims
                if self.rotary_ndims is not None
                else self.hidden_size_per_attention_head
            )
            self.rotary_emb = RotaryEmbedding(
                dim,
                base=neox_args.rotary_emb_base,
                max_seq_len=neox_args.seq_length,
                precision=neox_args.params_dtype,
                save_inv_freqs=neox_args.rotary_save_freqs_buffer,
                rope_scaling=neox_args.rope_scaling,
                frequency_dim=(
                    self.hidden_size_per_attention_head
                    if neox_args.rotary_proportional
                    else dim
                ),
            )
        else:
            self.rotary_emb = None

        self.rope_fusion = neox_args.rope_fusion
        self.attention_type = neox_args.attention_config[layer_number]
        self.use_flash_attention = self.attention_type == "flash"
        self.use_triton = (
            self.use_flash_attention
            and self.pos_emb == "alibi"
            and (
                not packaging.version.Version(version("flash-attn"))
                >= packaging.version.Version("2.4.0.post1")
            )
        )
        if self.use_flash_attention:
            # we now use Flash Attention 2's provided interface.
            # TODO: we no longer need to use flash_triton_fn since flash cuda supports alibi.
            # consider adding OpenAI's more recent Flash-2 Triton kernel in future
            # from https://github.com/openai/triton/blob/main/python/tutorials/06-fused-attention.py
            from flash_attn.flash_attn_interface import (
                flash_attn_func,
                flash_attn_varlen_func,
            )
            from flash_attn.flash_attn_triton import (
                flash_attn_func as flash_attn_unpadded_unpacked_func_triton,
            )

            if self.rotary_emb is not None:
                from flash_attn.layers.rotary import apply_rotary_emb

                self.flash_apply_rotary_fn = apply_rotary_emb

            self.flash_triton_fn = flash_attn_unpadded_unpacked_func_triton
            self.flash_qkv_fn = flash_attn_func
            self.flash_varlen_qkv_fn = flash_attn_varlen_func
        else:
            self.scale_mask_softmax = FusedScaleMaskSoftmax(
                input_in_fp16=self.fp16,
                input_in_bf16=self.bf16,
                fusion_type=get_fusion_type(neox_args),
                mask_func=self.attention_mask_func,
                softmax_in_fp32=self.attention_softmax_in_fp32,
                scale=coeff,
                soft_clip=neox_args.attn_softmax_clipping,
                soft_clip_zeta=neox_args.attn_softmax_clipping_zeta,
                soft_clip_gamma=neox_args.attn_softmax_clipping_gamma,
            )

        # Dropout. Note that for a single iteration, this layer will generate
        # different outputs on different number of parallel partitions but
        # on average it should not be partition dependent.
        self.dropout_p = neox_args.attention_dropout
        self.attention_dropout = nn.Dropout(self.dropout_p)

        # Output.
        self.dense = RowParallelLinear(
            neox_args=neox_args,
            input_size=neox_args.hidden_size,
            output_size=neox_args.hidden_size,
            input_is_parallel=True,
            init_method=output_layer_init_method,
            skip_bias_add=True,
            parallel_output=parallel_output,
            bias=dense_bias,
        )

    def attention(
        self, query_layer, key_layer, value_layer, layer_past, attention_mask
    ):
        # ===================================
        # Raw attention scores. [b, np, s, s]
        # ===================================

        # [b, np, sq, sk]
        output_size = (
            query_layer.size(1),
            query_layer.size(2),
            query_layer.size(0),
            key_layer.size(0),
        )
        # [sq, b, np, hn] -> [sq, b * np, hn]
        query_layer = query_layer.view(
            output_size[2], output_size[0] * output_size[1], -1
        )
        key_layer = key_layer.view(output_size[3], output_size[0] * output_size[1], -1)
        # preallocating result tensor: [b * np, sq, sk]
        matmul_result = torch.empty(
            output_size[0] * output_size[1],
            output_size[2],
            output_size[3],
            dtype=query_layer.dtype,
            device=query_layer.device,
        )

        # Raw attention scores. [b * np, sq, sk]
        matmul_result = torch.baddbmm(
            matmul_result,
            query_layer.transpose(0, 1),  # [b * np, sq, hn]
            key_layer.transpose(0, 1).transpose(1, 2),  # [b * np, hn, sk]
            beta=0.0,
            alpha=(1.0 / self.norm_factor),
        )

        # change view to [b, np, sq, sk]
        attention_scores = matmul_result.view(*output_size)
        # ==================================================
        # Update attention mask for inference. [b, np, sq, sk]
        # ==================================================

        if self.use_cache:
            with torch.no_grad():
                attention_mask = attention_mask[
                    ..., : attention_scores.size(3), : attention_scores.size(3)
                ]

        # ===========================
        # Attention probs and dropout
        # ===========================

        if exists(self.rpe):
            rpe = self.rpe(query_layer.size(0), key_layer.size(0))
            attention_scores += rpe  # [1, np, sq, sk]

        if self.pos_emb == "alibi":
            attention_scores = self.alibi_embed(attention_scores)

        # attention scores and attention mask [b, np, sq, sk]
        attention_probs = self.scale_mask_softmax(attention_scores, attention_mask)

        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        with mpu.get_cuda_rng_tracker().fork():
            attention_probs = self.attention_dropout(attention_probs)

        # =========================
        # Context layer. [sq, b, hp]
        # =========================

        # value_layer -> context layer.
        # [sk, b, np, hn] --> [b, np, sq, hn]

        # context layer shape: [b, np, sq, hn]
        output_size = (
            value_layer.size(1),
            value_layer.size(2),
            query_layer.size(0),
            value_layer.size(3),
        )

        # change view [sk, b * np, hn]
        value_layer = value_layer.view(
            value_layer.size(0), output_size[0] * output_size[1], -1
        )

        # change view [b * np, sq, sk]
        attention_probs = attention_probs.view(
            output_size[0] * output_size[1], output_size[2], -1
        )

        # matmul: [b * np, sq, hn]
        context_layer = torch.bmm(attention_probs, value_layer.transpose(0, 1))

        # change view [b, np, sq, hn]
        context_layer = context_layer.view(*output_size)
        return context_layer

    def _flash_attention_kwargs(self, device):
        extra_kwargs = (
            {"window_size": (self.sliding_window_width, -1)}
            if self.sliding_window_width is not None
            else {}
        )
        if self.pos_emb == "alibi":
            extra_kwargs["alibi_slopes"] = self.alibi_embed.slopes.to(
                device=device, dtype=torch.float32
            )
        return extra_kwargs

    def _flash_attention_packed(
        self,
        query_layer,
        key_layer,
        value_layer,
        cu_seqlens,
        max_seqlen,
    ):
        query_layer = query_layer.squeeze(1).contiguous()
        key_layer = key_layer.squeeze(1).contiguous()
        value_layer = value_layer.squeeze(1).contiguous()
        output = self.flash_varlen_qkv_fn(
            query_layer,
            key_layer,
            value_layer,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p=self.dropout_p if self.training else 0.0,
            softmax_scale=self.flash_softmax_scale,
            causal=True,
            **self._flash_attention_kwargs(query_layer.device),
        )
        return output.transpose(0, 1).unsqueeze(0)

    def flash_attention(
        self,
        query_layer,
        key_layer,
        value_layer,
        cu_seqlens=None,
        max_seqlen=None,
    ):
        if cu_seqlens is not None:
            return self._flash_attention_packed(
                query_layer,
                key_layer,
                value_layer,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )

        # [b, np, sq, sk]
        output_size = (
            query_layer.size(1),
            query_layer.size(2),
            query_layer.size(0),
            key_layer.size(0),
        )

        if self.use_flash_attention and not self.use_triton:

            # [sk, b, np, hn] -> [b, sk, np, hn] -> [b * sk, 1, np, hn]
            key_layer = key_layer.transpose(0, 1).reshape(
                output_size[0], output_size[3], self.num_kv_heads_per_partition, -1
            )
            value_layer = value_layer.transpose(0, 1).reshape(
                output_size[0], output_size[3], self.num_kv_heads_per_partition, -1
            )

            # [sq, b, np, hn] -> [b, sq, np, hn]
            query_layer = query_layer.transpose(0, 1).reshape(
                output_size[0], output_size[2], output_size[1], -1
            )

            # only pass in window_size or alibi_slopes kwarg
            # if we use Sliding Window Attention / AliBi.
            # Flash attn defaults to (-1,-1), or
            # does not have this kwarg prior to v2.3.0
            extra_kwargs = self._flash_attention_kwargs(query_layer.device)

            if not self.training:
                batch_size = output_size[0]
                max_seqlen_q = output_size[2]
                max_seqlen_k = output_size[3]

                cu_seqlens_q = torch.arange(
                    0,
                    (batch_size + 1) * max_seqlen_q,
                    step=max_seqlen_q,
                    dtype=torch.int32,
                    device=query_layer.device,
                )

                cu_seqlens_k = torch.arange(
                    0,
                    (batch_size + 1) * max_seqlen_k,
                    step=max_seqlen_k,
                    dtype=torch.int32,
                    device=key_layer.device,
                )

                q_shape = query_layer.shape
                k_shape = key_layer.shape
                v_shape = value_layer.shape
                is_causal = max_seqlen_q == max_seqlen_k
                output = self.flash_varlen_qkv_fn(
                    query_layer.reshape(
                        (q_shape[0] * q_shape[1], q_shape[2], q_shape[3])
                    ),
                    key_layer.reshape(
                        (k_shape[0] * k_shape[1], k_shape[2], k_shape[3])
                    ),
                    value_layer.reshape(
                        (v_shape[0] * v_shape[1], v_shape[2], v_shape[3])
                    ),
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_seqlen_q,
                    max_seqlen_k,
                    softmax_scale=self.flash_softmax_scale,
                    causal=is_causal,
                    **extra_kwargs,
                )
                output = output.reshape(q_shape)
            else:
                output = self.flash_qkv_fn(
                    query_layer,
                    key_layer,
                    value_layer,
                    self.dropout_p if self.training else 0.0,
                    softmax_scale=self.flash_softmax_scale,
                    causal=True,
                    **extra_kwargs,
                )

            matmul_result = output
            # [b, sq, np, hn] -> [b, np, sq, hn]
            matmul_result = matmul_result.transpose(1, 2)

        else:
            # we still use Triton if using AliBi with flash-attn<2.4.0.post1.

            # [sq, b, np, hn] -> [b, sq, np, hn]
            sq = query_layer.size(0)
            b = query_layer.size(1)
            sk = key_layer.size(0)

            query_layer = query_layer.transpose(0, 1)
            key_layer = key_layer.transpose(0, 1)
            value_layer = value_layer.transpose(0, 1)

            bias = self.alibi_embed.bias(sq, sk, query_layer.device, query_layer.dtype)
            bias = bias.unsqueeze(0).tile((b, 1, 1, 1))

            matmul_result = self.flash_triton_fn(
                query_layer,
                key_layer,
                value_layer,
                bias=bias,
                causal=True,
                softmax_scale=self.flash_softmax_scale,
            )
            matmul_result = matmul_result.transpose(1, 2)

        return matmul_result

    def qk_norm(self, query_layer, key_layer):
        # [sq, b, np, hn], [sq, b, kvp, hn]
        if not self.use_qk_norm:
            return query_layer, key_layer
        if self.qk_norm_type == "per_head":
            query_layer = self.q_layernorm(query_layer)
            key_layer = self.k_layernorm(key_layer)
        elif self.qk_norm_type == "across_heads":
            # Flatten heads into the last dim so the norm reduces over [*, N * H]
            q_shape, k_shape = query_layer.shape, key_layer.shape
            query_layer = query_layer.reshape(*q_shape[:-2], -1)
            key_layer = key_layer.reshape(*k_shape[:-2], -1)
            if self.qk_norm_across_tp:
                model_parallel_group = (
                    mpu.get_model_parallel_group()
                    if self.qk_norm_model_parallel_world_size > 1
                    else None
                )
                query_layer, key_layer = _apply_qk_norm_across_tp(
                    query_layer,
                    key_layer,
                    self.q_layernorm,
                    self.k_layernorm,
                    self.qk_norm_name,
                    self.qk_norm_model_parallel_world_size,
                    model_parallel_group,
                )
            else:
                query_layer = self.q_layernorm(query_layer)
                key_layer = self.k_layernorm(key_layer)
            query_layer = query_layer.view(*q_shape)
            key_layer = key_layer.view(*k_shape)
        else:
            raise ValueError(
                f"Invalid qk_norm_type {self.qk_norm_type!r}; "
                "expected 'per_head' or 'across_heads'."
            )
        return query_layer, key_layer

    def v_norm(self, value_layer):
        # [sq, b, kvp, hn]
        if not self.use_v_norm:
            return value_layer
        if self.v_norm_type == "per_head":
            return self.v_layernorm(value_layer)
        if self.v_norm_type == "across_heads":
            # Flatten heads into the last dim so the norm reduces over [*, N_kv * H]
            v_shape = value_layer.shape
            value_layer = value_layer.reshape(*v_shape[:-2], -1)
            if self.v_norm_across_tp:
                model_parallel_group = (
                    mpu.get_model_parallel_group()
                    if self.v_norm_model_parallel_world_size > 1
                    else None
                )
                (value_layer,) = _apply_norms_across_tp(
                    (value_layer,),
                    (self.v_layernorm,),
                    self.v_norm_name,
                    self.v_norm_model_parallel_world_size,
                    model_parallel_group,
                )
            else:
                value_layer = self.v_layernorm(value_layer)
            return value_layer.view(*v_shape)
        raise ValueError(
            f"Invalid v_norm_type {self.v_norm_type!r}; "
            "expected 'per_head' or 'across_heads'."
        )

    def gqa_project(self, hidden_states, attention_mask, layer_past=None):
        # QKV projection and separation into separate Q/K/V layers for GQA,
        # where KV projections may be smaller than Q projection.
        # the logic for this is explained in comments of this function
        # detailing the intermediate sizes of tensors at each reshape.

        # pass through projection: [sq, b, h] --> [sq, b, ((np + 2 * kvp) * hn)]
        mixed_x_layer, _ = self.query_key_value(hidden_states)

        # split the last dim, so that the first (q head * head dim) dimensions go to Q,
        # the last smaller 2 * (kv head * head dim) each divided between K and V separately
        split_sizes = (
            self.num_attention_heads_per_partition
            * self.hidden_size_per_attention_head,
            self.num_kv_heads_per_partition * self.hidden_size_per_attention_head,
            self.num_kv_heads_per_partition * self.hidden_size_per_attention_head,
        )

        # [sq, b, ((np + 2 * kvp) * hn)] --> 1 x [sq, b, np * hn] , 2 x [sq, b, kvp * hn]
        (query_layer, key_layer, value_layer) = [
            x.contiguous()
            for x in torch.split(
                mixed_x_layer,
                split_sizes,
                dim=mixed_x_layer.dim() - 1,
            )
        ]

        # reshape Q to proper output shape (last dim = correct full "real" head size again)
        # [sq, b, np * hn] --> [sq, b, np, hn]
        new_query_shape = (
            query_layer.size(0),
            query_layer.size(1),
            self.num_attention_heads_per_partition,
            self.hidden_size_per_attention_head,
        )

        query_layer = query_layer.view(*new_query_shape)

        # reshape K/V to proper output shape (last dim = correct full "real" head size again)
        # 2 x [sq, b, np, (hn * (kvp / np))] --> 2 x [sq, b, kvp, hn]
        new_kv_shape = (
            key_layer.size(0),
            key_layer.size(1),
            self.num_kv_heads_per_partition,
            self.hidden_size_per_attention_head,
        )

        key_layer = key_layer.view(*new_kv_shape)

        value_layer = value_layer.view(*new_kv_shape)

        # QK norm and V norm before repeating KV heads
        query_layer, key_layer = self.qk_norm(query_layer, key_layer)
        value_layer = self.v_norm(value_layer)

        # if not using Flash attention, we repeat K/V heads to match Q head counts
        if not self.use_flash_attention:
            key_layer = torch.repeat_interleave(
                key_layer,
                repeats=int(
                    self.num_attention_heads_per_partition
                    // self.num_kv_heads_per_partition
                ),
                dim=2,
            )
            value_layer = torch.repeat_interleave(
                value_layer,
                repeats=int(
                    self.num_attention_heads_per_partition
                    // self.num_kv_heads_per_partition
                ),
                dim=2,
            )

        return query_layer, key_layer, value_layer

    def forward(
        self,
        hidden_states,
        attention_mask,
        layer_past=None,
        *,
        cu_seqlens=None,
        num_documents=None,
        max_seqlen=None,
    ):
        is_packed = cu_seqlens is not None
        if is_packed:
            assert not self.use_cache, "packed sequences do not support use_cache"
            cu_seqlens = cu_seqlens[: int(num_documents.item()) + 1]
            max_seqlen = int(max_seqlen.item())

        # hidden_states: [sq, b, h]

        # =====================
        # Query, Key, and Value
        # =====================
        if not self.gqa:
            # QKV projection for MHA.

            # Attention heads [sq, b, h] --> [sq, b, (np * 3 * hn)]
            mixed_x_layer, _ = self.query_key_value(hidden_states)
            # [sq, b, (np * 3 * hn)] --> [sq, b, np, 3 * hn]
            new_tensor_shape = mixed_x_layer.size()[:-1] + (
                self.num_attention_heads_per_partition,
                3 * self.hidden_size_per_attention_head,
            )
            mixed_x_layer = mixed_x_layer.view(*new_tensor_shape)

            # [sq, b, np, 3 * hn] --> 3 [sq, b, np, hn]
            (query_layer, key_layer, value_layer) = mpu.split_tensor_along_last_dim(
                mixed_x_layer, 3
            )
            query_layer, key_layer = self.qk_norm(query_layer, key_layer)
            value_layer = self.v_norm(value_layer)
        else:
            # Grouped Query Attention (GQA) - specific logic for performing QKV proj
            # and separating out Q, K, and V outputs.

            # gqa_project does qk layernorm and v layernorm inside
            # output shapes: 1 x [sq, b, np, hn], 2 x [sq, b, kvp, hn] if using flash
            query_layer, key_layer, value_layer = self.gqa_project(
                hidden_states, attention_mask, layer_past=layer_past
            )

        if exists(self.rotary_emb):
            if exists(self.rotary_ndims):
                # partial rotary
                query_rot, query_pass = (
                    query_layer[..., : self.rotary_ndims],
                    query_layer[..., self.rotary_ndims :],
                )
                key_rot, key_pass = (
                    key_layer[..., : self.rotary_ndims],
                    key_layer[..., self.rotary_ndims :],
                )
            else:
                # full rotary
                query_rot, key_rot = query_layer, key_layer

            if is_packed:
                # Rotary positions restart at every document boundary in cu_seqlens.
                cos, sin = self.rotary_emb(value_layer, seq_len=max_seqlen)
                rotary_dim = cos.size(-1)
                flash_cos = cos[:, 0, 0, : rotary_dim // 2].contiguous()
                flash_sin = sin[:, 0, 0, : rotary_dim // 2].contiguous()
                query_layer, key_layer = (
                    self.flash_apply_rotary_fn(
                        rot.squeeze(1).contiguous(),
                        flash_cos,
                        flash_sin,
                        cu_seqlens=cu_seqlens,
                        max_seqlen=max_seqlen,
                    ).unsqueeze(1)
                    for rot in (query_rot, key_rot)
                )
            else:
                seq_len = key_layer.shape[0]
                offset = 0
                if exists(layer_past) and layer_past.numel() > 0:
                    offset = layer_past[0].shape[0]
                    seq_len += offset
                cos, sin = self.rotary_emb(value_layer, seq_len=seq_len)
                if self.rope_fusion:
                    query_layer, key_layer = (
                        fused_apply_rotary_pos_emb_cached(rot, cos, sin)
                        for rot in [query_rot, key_rot]
                    )
                else:
                    if self.bf16:
                        apply_rotary_fn = apply_rotary_pos_emb_torch
                    else:
                        apply_rotary_fn = apply_rotary_pos_emb
                    query_layer, key_layer = apply_rotary_fn(
                        query_rot, key_rot, cos, sin, offset=offset
                    )

            if exists(self.rotary_ndims):
                query_layer = torch.cat((query_layer, query_pass), dim=-1)
                key_layer = torch.cat((key_layer, key_pass), dim=-1)

        # ==================================
        # Cache key and value for inference
        # ==================================

        if exists(layer_past) and layer_past.numel() > 0:
            past_key, past_value = layer_past
            key_layer = torch.cat((past_key.type_as(key_layer), key_layer), dim=0)
            value_layer = torch.cat(
                (past_value.type_as(value_layer), value_layer), dim=0
            )

        if self.use_cache:
            present = torch.stack((key_layer, value_layer))

        if self.use_flash_attention:
            context_layer = self.flash_attention(
                query_layer,
                key_layer,
                value_layer,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
            )
        else:
            context_layer = self.attention(
                query_layer, key_layer, value_layer, layer_past, attention_mask
            )

        # [b, np, sq, hn] --> [sq, b, np, hn]
        context_layer = context_layer.permute(2, 0, 1, 3).contiguous()

        # [sq, b, np, hn] --> [sq, b, hp]
        new_context_layer_shape = context_layer.size()[:-2] + (
            self.hidden_size_per_partition,
        )
        context_layer = context_layer.view(*new_context_layer_shape)

        # =================
        # Output. [sq, b, h]
        # =================

        output, bias = self.dense(context_layer)

        if self.use_cache:
            output = [output, present]

        return output, bias


def _scale_branch(output, bias, multiplier):
    if multiplier == 1.0:
        return output, bias
    return output * multiplier, None if bias is None else bias * multiplier


def _scale_stream(residual, multiplier):
    if multiplier == 1.0:
        return residual
    return residual * multiplier


def is_moe_layer(neox_args, layer_number):
    """Whether the decoder layer at zero-based global index `layer_number` uses MoE.

    An explicit `moe_layer_indices` list overrides `moe_expert_interval`.
    """
    if neox_args.moe_num_experts <= 1:
        return False
    if neox_args.moe_layer_indices is not None:
        return layer_number in neox_args.moe_layer_indices
    return layer_number % neox_args.moe_expert_interval == 0


class ParallelTransformerLayer(nn.Module):
    """A single transformer layer.

    Transformer layer takes input with size [b, s, h] and returns an
    output of the same size.
    """

    def __init__(
        self,
        neox_args,
        attention_mask_func,
        init_method,
        output_layer_init_method,
        layer_number,
        rpe=None,
        rotary=False,
        use_cache=False,
    ):

        super().__init__()
        self.layer_number = layer_number
        self.neox_args = neox_args
        _validate_norm_placement_args(neox_args)
        self.norm_placement = neox_args.norm_placement
        self.sandwich_norm = self.norm_placement in _SANDWICH_NORM_PLACEMENTS

        norm, eps = get_norm(neox_args)

        # Keep existing parameter names for pre-/post-norm checkpoint layouts.
        self.input_layernorm = norm(neox_args.hidden_size, eps=eps)
        self.use_cache = use_cache

        self.hidden_dropout = neox_args.hidden_dropout
        self.bias_dropout_fusion = neox_args.bias_dropout_fusion
        self.gpt_j_residual = neox_args.gpt_j_residual
        self.gpt_j_tied = neox_args.gpt_j_tied
        self.residual_multiplier = residual_multiplier(neox_args)
        self.residual_stream_multiplier = neox_args.residual_stream_multiplier
        self.activation = neox_args.activation
        self.num_experts = (
            neox_args.moe_num_experts if is_moe_layer(neox_args, layer_number) else 1
        )

        if self.num_experts > 1:
            from megatron.model.moe import ParallelDroplessMoE

        # Nonlinear output norms must see the complete branch (including bias).
        # MoE already assembles its expert outputs before returning them.
        parallel_output = self.gpt_j_residual and self.norm_placement == "pre_norm"
        if parallel_output:
            # GPT-J style layers allow us to defer the reduction of results across TP ranks until the end of the two sublayers.
            # the reduction we use is a simple allreduce for pure Tensor Parallel,
            # but needs to be a reduce-scatter when using Megatron-style Sequence Parallel (LN sharding.)
            self.reduce = (
                mpu.mappings.reduce_from_model_parallel_region
                if not neox_args.sequence_parallel
                else mpu.mappings.reduce_scatter_to_sequence_parallel_region
            )

        # Self attention.
        if neox_args.te_mha or neox_args.te_fp8_mha:
            from megatron.model.transformer_engine import TEMultiheadAttention

            self.attention = TEMultiheadAttention(
                neox_args=neox_args,
                attention_mask_func=attention_mask_func,
                init_method=init_method,
                output_layer_init_method=output_layer_init_method,
                layer_number=layer_number,
                rpe=rpe,
                use_cache=self.use_cache,
                rotary=rotary,
                parallel_output=parallel_output,
            )

        else:
            self.attention = ParallelSelfAttention(
                neox_args=neox_args,
                attention_mask_func=attention_mask_func,
                init_method=init_method,
                output_layer_init_method=output_layer_init_method,
                layer_number=layer_number,
                rpe=rpe,
                use_cache=self.use_cache,
                rotary=rotary,
                parallel_output=parallel_output,
            )

        # TE's LayerNormMLP applies the post-attention norm itself. MoE layers
        # don't use it, so they keep a separate norm.
        self.mlp_applies_norm = neox_args.te_layernorm_mlp and self.num_experts <= 1

        # Layernorm on the output of the attention layer.
        # If GPT-J residuals are used, this is surpurfulous but leaving it in
        # leads to cleaner code
        if not self.mlp_applies_norm:
            self.post_attention_layernorm = norm(neox_args.hidden_size, eps=eps)

        if self.sandwich_norm:
            self.attention_output_layernorm = norm(neox_args.hidden_size, eps=eps)
            self.mlp_output_layernorm = norm(neox_args.hidden_size, eps=eps)
            if neox_args.sandwich_norm_depth_init is not None:
                depth_scale = math.sqrt(neox_args.num_layers)
                with torch.no_grad():
                    self.attention_output_layernorm.scale.fill_(
                        neox_args.sandwich_norm_depth_init["attention"] / depth_scale
                    )
                    self.mlp_output_layernorm.scale.fill_(
                        neox_args.sandwich_norm_depth_init["mlp"] / depth_scale
                    )

        # MLP
        def get_mlp(**kw):
            return ParallelMLP(
                neox_args=neox_args,
                init_method=init_method,
                output_layer_init_method=output_layer_init_method,
                parallel_output=parallel_output,
                multiple_of=neox_args.mlp_multiple_of,
                **kw,
            )

        # TE MLP+LN
        def get_te_lnmlp(**kw):
            from megatron.model.transformer_engine import TELayerNormMLP

            return TELayerNormMLP(
                neox_args=neox_args,
                init_method=init_method,
                output_layer_init_method=output_layer_init_method,
                parallel_output=parallel_output,
                multiple_of=neox_args.mlp_multiple_of,
                **kw,
            )

        if self.num_experts <= 1:
            if self.mlp_applies_norm:
                self.mlp = get_te_lnmlp()
            else:
                self.mlp = get_mlp()
        else:
            self.mlp = ParallelDroplessMoE(
                neox_args=neox_args,
                init_method=init_method,
                output_layer_init_method=output_layer_init_method,
            )

        # Native row-parallel biases are replicated but are added to sequence-
        # sharded outputs in these paths, so sum their gradients across TP ranks.
        if self.norm_placement != "pre_norm" and neox_args.sequence_parallel:
            for module in self.modules():
                if isinstance(module, mpu.RowParallelLinear) and module.bias is not None:
                    module.bias.register_hook(
                        reduce_weight_grads_from_model_parallel_region
                    )

        self.layer_past = None  # used to cache k/v pairs in inference

    def _get_bias_dropout(self):
        if self.bias_dropout_fusion:
            fn = (
                bias_dropout_add_fused_train
                if self.training
                else bias_dropout_add_fused_inference
            )
        else:
            fn = get_bias_dropout_add(self.training)
        return fn

    def _output_norm_residual(self, output, bias, residual, norm):
        """Apply bias, output normalization, branch scaling, dropout and add."""
        inside = self.norm_placement in (
            "post_norm_inside_residual",
            "sandwich_norm_inside_residual",
        )
        if inside:
            if bias is not None:
                output = output + bias
            output = norm(output)
            bias = None

        output, bias = _scale_branch(output, bias, self.residual_multiplier)
        if bias is None:
            output = residual + F.dropout(
                output, p=self.hidden_dropout, training=self.training
            )
        else:
            output = self._get_bias_dropout()(
                output,
                bias=bias.expand_as(residual),
                residual=residual,
                prob=self.hidden_dropout,
            )

        if self.norm_placement in (
            "post_norm_outside_residual",
            "sandwich_norm_outside_residual",
        ):
            output = norm(output)
        return output

    def _forward_output_norm(self, x, attention_mask, layer_past, **attention_kwargs):
        """Sequential or parallel residuals with output-side normalization."""
        attention_input = self.input_layernorm(x) if self.sandwich_norm else x
        if self.gpt_j_residual:
            if not self.sandwich_norm:
                mlp_input = x
            elif self.gpt_j_tied:
                mlp_input = attention_input
            else:
                mlp_input = self.post_attention_layernorm(x)

        attention_output, attention_bias = self.attention(
            attention_input, attention_mask, layer_past=layer_past, **attention_kwargs
        )
        if self.use_cache:
            attention_output, self.layer_past = attention_output

        attention_norm = (
            self.attention_output_layernorm
            if self.sandwich_norm
            else self.input_layernorm
        )
        residual = self._output_norm_residual(
            attention_output,
            attention_bias,
            _scale_stream(x, self.residual_stream_multiplier),
            attention_norm,
        )
        if not self.gpt_j_residual:
            mlp_input = (
                self.post_attention_layernorm(residual) if self.sandwich_norm else residual
            )
            residual = _scale_stream(residual, self.residual_stream_multiplier)

        mlp_output, mlp_bias = self.mlp(mlp_input)
        mlp_norm = (
            self.mlp_output_layernorm
            if self.sandwich_norm
            else self.post_attention_layernorm
        )
        return self._output_norm_residual(mlp_output, mlp_bias, residual, mlp_norm)

    def forward(
        self,
        x,
        attention_mask,
        layer_past=None,
        *,
        cu_seqlens=None,
        num_documents=None,
        max_seqlen=None,
    ):
        layer_past = layer_past if layer_past is not None else self.layer_past
        bias_dropout_fn = self._get_bias_dropout()

        # x: [b, s, h]

        # Enable delayedscaling if TransformerEngine's FP8 is used for MHA layer.
        if self.neox_args.te_fp8_mha:
            from megatron.model.transformer_engine import TEDelayedScaling

            fp8_recipe = TEDelayedScaling(neox_args=self.neox_args)
            fp8_context = fp8_recipe.get_context()
        else:
            from contextlib import nullcontext

            fp8_context = nullcontext()

        with fp8_context:
            if self.norm_placement != "pre_norm":
                output = self._forward_output_norm(
                    x,
                    attention_mask,
                    layer_past,
                    cu_seqlens=cu_seqlens,
                    num_documents=num_documents,
                    max_seqlen=max_seqlen,
                )
            elif self.gpt_j_residual:
                # pseudocode:
                # x = x + attn(ln(x)) + mlp(ln(x))
                # this means we can avoid doing the allreduce in the attn / mlp outputs
                # to save communication time (we can do a single allreduce after we add mlp / attn outputs).
                # due to a bug, the two layernorms are not tied in GPT-NeoX-20B. This is non-desirable, but
                # we preserve the functionality for backwards compatibility

                residual = x
                # applies the correct normalization depending on if the norms are tied
                if self.gpt_j_tied and not self.mlp_applies_norm:
                    x = self.input_layernorm(x)
                    x1, x2 = x, x
                elif self.gpt_j_tied and self.mlp_applies_norm:
                    x2 = x
                    x = self.input_layernorm(x)
                    x1 = x
                elif self.mlp_applies_norm:
                    x1, x2 = self.input_layernorm(x), x
                else:
                    x1, x2 = self.input_layernorm(x), self.post_attention_layernorm(x)

                # attention operator
                attention_output, attention_bias = self.attention(
                    x1,
                    attention_mask,
                    layer_past=layer_past,
                    cu_seqlens=cu_seqlens,
                    num_documents=num_documents,
                    max_seqlen=max_seqlen,
                )
                if self.use_cache:
                    attention_output, presents = attention_output
                    self.layer_past = presents
                attention_output, attention_bias = _scale_branch(
                    attention_output, attention_bias, self.residual_multiplier
                )

                if attention_bias is not None:
                    with torch.enable_grad() if not self.eval else nullcontext():
                        attention_output = bias_dropout_fn(
                            attention_output,
                            bias=attention_bias.expand_as(attention_output),
                            residual=None,
                            prob=self.hidden_dropout,
                        )
                else:
                    attention_output = F.dropout(
                        attention_output, p=self.hidden_dropout, training=self.training
                    )

                # mlp operator
                mlp_output, mlp_bias = self.mlp(x2)
                mlp_output, mlp_bias = _scale_branch(
                    mlp_output, mlp_bias, self.residual_multiplier
                )
                if mlp_bias is not None:
                    with torch.enable_grad() if not self.eval else nullcontext():
                        output = bias_dropout_fn(
                            mlp_output,
                            bias=mlp_bias.expand_as(mlp_output),
                            residual=attention_output,
                            prob=self.hidden_dropout,
                        )
                else:
                    output = attention_output + F.dropout(
                        mlp_output, p=self.hidden_dropout, training=self.training
                    )

                # output = (x + attn(ln(x)) + mlp(ln(x))
                # Each TP rank added its row-parallel biases above, so with TP the stored
                # biases are per-rank shares of the layer's bias (the HF converters split
                # and sum them)
                output = _scale_stream(
                    residual, self.residual_stream_multiplier
                ) + self.reduce(output)
            else:
                # pseudocode:
                # x = x + attn(ln1(x))
                # x = x + mlp(ln2(x))

                residual = _scale_stream(x, self.residual_stream_multiplier)

                # x = x + attn(ln1(x))
                attention_output, attention_bias = self.attention(
                    self.input_layernorm(x),
                    attention_mask,
                    layer_past=layer_past,
                    cu_seqlens=cu_seqlens,
                    num_documents=num_documents,
                    max_seqlen=max_seqlen,
                )

                if self.use_cache:
                    attention_output, presents = attention_output
                    self.layer_past = presents
                attention_output, attention_bias = _scale_branch(
                    attention_output, attention_bias, self.residual_multiplier
                )
                with torch.enable_grad() if not self.eval else nullcontext():
                    if attention_bias is not None:
                        # Use special bias_dropout_fn if we have a bias term from the above attention layer
                        attention_output = bias_dropout_fn(
                            attention_output,
                            bias=attention_bias.expand_as(residual),
                            residual=residual,
                            prob=self.hidden_dropout,
                        )
                    else:
                        # Otherwise just apply dropout + residual
                        attention_output = (
                            torch.nn.functional.dropout(
                                attention_output,
                                p=self.hidden_dropout,
                                training=self.training,
                            )
                            + residual
                        )

                # output = x + mlp(ln2(x))
                if self.mlp_applies_norm:
                    layernorm_output = attention_output
                else:
                    layernorm_output = self.post_attention_layernorm(attention_output)
                mlp_bias = torch.tensor(
                    0.0, device=layernorm_output.device, dtype=layernorm_output.dtype
                )

                # call signatures of both dense and MoE are the same
                mlp_output, mlp_bias = self.mlp(layernorm_output)
                mlp_output, mlp_bias = _scale_branch(
                    mlp_output, mlp_bias, self.residual_multiplier
                )
                residual = _scale_stream(
                    attention_output, self.residual_stream_multiplier
                )

                with torch.enable_grad() if not self.eval else nullcontext():
                    if mlp_bias == None or (self.num_experts > 1):
                        # No dropout either
                        assert mlp_bias is None
                        output = mlp_output + residual
                    else:
                        output = bias_dropout_fn(
                            mlp_output,
                            bias=mlp_bias.expand_as(residual),
                            residual=residual,
                            prob=self.hidden_dropout,
                        )

            return output


class ParallelTransformerLayerPipe(ParallelTransformerLayer):
    """Extends ParallelTransformerLayer to forward attention_mask through the pipeline."""

    def forward(self, args):
        hidden_states, *packed_metadata, attention_mask = args
        cu_seqlens, num_documents, max_seqlen = packed_metadata or (None, None, None)
        output = super().forward(
            hidden_states,
            attention_mask,
            cu_seqlens=cu_seqlens,
            num_documents=num_documents,
            max_seqlen=max_seqlen,
        )
        return (output, *packed_metadata, attention_mask)


class ParallelLinearPipe(ParallelLinear):
    """Another helper class to pass presents through to the output when doing inference with a Pipe Parallel model"""

    def forward(self, args):
        assert isinstance(
            args, torch.Tensor
        ), "ParallelLinearPipe expects a single argument - hidden_states"
        hidden_state = args
        logits, bias = super().forward(hidden_state)
        return logits


class NormPipe(nn.Module):
    """Just a helper class to pass presents through to the output when doing inference with a Pipe Parallel model"""

    def __init__(self, norm_class, hidden_size, eps):
        super().__init__()
        self.norm = norm_class(hidden_size, eps=eps)

    def forward(self, args):
        assert not isinstance(
            args, tuple
        ), "NormPipe should only receive a single tensor as input"
        return self.norm(args)


def parallel_lm_logits(
    input_,
    word_embeddings_weight,
    parallel_output,
    seq_parallel=False,
    seq_dim=1,
    bias=None,
):
    """LM logits using word embedding weights."""
    # Parallel logits.
    if seq_parallel:
        # if using Sequence Parallelism, our logits are sharded along the sequence dimension.
        # gather them here. (backward pass: reduce-scatter)
        input_parallel = mpu.gather_from_sequence_parallel_region(
            input_, seq_dim=seq_dim
        )
    else:
        # Set up backprop all-reduce.
        input_parallel = mpu.copy_to_model_parallel_region(input_)

    # Matrix multiply.
    if bias is None:
        logits_parallel = F.linear(input_parallel, word_embeddings_weight)
    else:
        logits_parallel = F.linear(input_parallel, word_embeddings_weight, bias)

    # Gather if needed.
    if parallel_output:
        return logits_parallel

    return mpu.gather_from_model_parallel_region(logits_parallel)
