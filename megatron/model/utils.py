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

"""Utilities for models."""

import torch
from megatron.model.fused_softmax import SoftmaxFusionTypes
from megatron import mpu
from types import GeneratorType
import torch.distributed as dist

import importlib
from typing import Any, Dict, Iterable


NORM_MODULES = (
    "GroupNorm",
    "LayerNorm",
    "RMSNorm",
    "ScaleNorm",
    "TELayerNorm",
    "TERMSNorm",
    "MixedFusedLayerNorm",
    "MixedFusedRMSNorm",
)


def mark_weight_decay_group(params: Iterable[torch.nn.Parameter], *groups: str):
    """Assign parameter roles for optimizer grouping, including both roles of tied weights."""
    for param in params:
        param._weight_decay_groups = groups


def get_param_shape(param):
    # ZeRO-3 partitions parameters as they are built and keeps the full shape in ds_shape
    return getattr(param, "ds_shape", param.shape)


def _is_weight_decay_exempt(module_, name, param, exclude):
    if getattr(param, "_no_weight_decay", False):
        return True
    if any(g in exclude for g in getattr(param, "_weight_decay_groups", ())):
        return True
    is_norm = type(module_).__name__ in NORM_MODULES
    # Transformer Engine's fused layers own their normalization and projection parameters.
    if "norms" in exclude and (
        is_norm or name in ("layer_norm_weight", "layer_norm_bias")
    ):
        return True
    if "biases" in exclude and (
        name == "bias" or name.endswith("_bias") or (is_norm and name == "offset")
    ):
        return True
    return "non_matrix" in exclude and len(get_param_shape(param)) < 2


def get_params_for_weight_decay_optimization(module: Any, neox_args: Any):
    """Group parameters for the optimizer in model registration order."""
    weight_decay_params = {
        "params": [],
        "weight_decay": neox_args.weight_decay,
        "name": "weight_decay_params",
    }
    no_weight_decay_params = {
        "params": [],
        "weight_decay": 0.0,
        "name": "no_weight_decay_params",
    }

    if neox_args.weight_decay == 0.0:
        no_weight_decay_params["params"] = list(module.parameters())
        # Only return a single param group to minimize calls to compressed_allreduce with onebitadam
        return [no_weight_decay_params]

    exclude = set(neox_args.weight_decay_exclude)
    for full_name, param in module.named_parameters():
        owner, _, name = full_name.rpartition(".")
        if _is_weight_decay_exempt(module.get_submodule(owner), name, param, exclude):
            no_weight_decay_params["params"].append(param)
        else:
            weight_decay_params["params"].append(param)
    return weight_decay_params, no_weight_decay_params


def exists(x):
    return x is not None


def get_attention_head_dim(neox_args):
    """Return the configured attention head width or its legacy default."""
    head_dim = getattr(neox_args, "head_dim", None)
    if head_dim is not None:
        return head_dim
    return mpu.divide(neox_args.hidden_size, neox_args.num_attention_heads)


class Lambda(torch.nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)


class SequentialWrapper(torch.nn.Module):
    """
    Used to convert a deepspeed PipelineModule to an nn.Sequential like model whilst retaining
    activation checkpointing.
    """

    def __init__(
        self,
        layers,
        activation_checkpoint_interval,
        activation_checkpoint_func,
        parent_class_name=None,
    ):
        super().__init__()
        self.sequential = torch.nn.Sequential(*layers)
        self.activation_checkpoint_interval = activation_checkpoint_interval
        self.parent_class_name = parent_class_name
        self.activation_checkpoint_func = activation_checkpoint_func
        self.batch_fn = None

    def _is_checkpointable(self, funcs):
        if self.parent_class_name == "GPT2ModelPipe":
            return all(
                "ParallelTransformerLayerPipe" in f.__class__.__name__ for f in funcs
            )
        params = [f.parameters() for f in funcs if isinstance(f, torch.nn.Module)]
        return any(len(list(p)) > 0 for p in params)

    def set_batch_fn(self, fn):
        """Execute a post-processing function on input data.

        Args:
            fn (function): The function to run.
        """
        self.batch_fn = fn

    def inference_mode(self, use_cache=True):
        """
        Sets up the model for inference by turning on k/v caching (if specified) and setting `parallel output` of the final layer to false,
        so logits are gathered across model parallel ranks.

        :param cache: (bool) True if you want to use caching during inference, False otherwise
        """
        _set_use_cache(self.sequential, use_cache)
        recursive_setattr(self.sequential, "training", False)

    def train_mode(self):
        """
        Sets up the model for training by turning off k/v caching.
        """
        _set_use_cache(self.sequential, False)
        recursive_setattr(self.sequential, "training", True)

    def forward(
        self,
        forward_input,
        curriculum_seqlen=None,
        labels=None,
        neox_args=None,
        return_moe_losses=False,
    ):

        if self.batch_fn:
            forward_input = self.batch_fn(forward_input)

        if (
            curriculum_seqlen is not None
            and isinstance(forward_input, tuple)
            and len(forward_input) == 3
        ):
            neox_args.update_value("curriculum_seqlen", curriculum_seqlen)
            tokens = forward_input[0]
            input_ids = forward_input[1]
            attention_mask = forward_input[2]
            if curriculum_seqlen < input_ids.size()[1]:
                # seqlen-based curriculum learning
                # input_ids, position_ids, labels have size [batch size, seqlen]
                input_ids = input_ids[:, :curriculum_seqlen].contiguous()
                tokens = tokens[:, :curriculum_seqlen].contiguous()
                # position_ids = position_ids[:, :curriculum_seqlen].contiguous()
                if labels is not None:
                    labels = labels[:, :curriculum_seqlen].contiguous()
                # attention_mask has size [1, 1, seqlen, seqlen]
                attention_mask = attention_mask[
                    :, :, :curriculum_seqlen, :curriculum_seqlen
                ].contiguous()
            forward_input = (tokens, input_ids, attention_mask)

        moe_losses = []

        def exec_range_func(start, end):
            """Helper function to be used with checkpoint()
            Adapted from torch.utils.checkpoint:checkpoint_sequential()
            """

            def exec_func(*inputs):
                # Single tensor inputs need to be unwrapped
                if len(inputs) == 1:
                    inputs = inputs[0]
                for idx, layer in enumerate(self.sequential[start:end]):
                    inputs = layer(inputs)
                    if hasattr(layer, "last_moe_loss"):
                        moe_losses.append(layer.last_moe_loss)
                return inputs

            return exec_func

        if self.activation_checkpoint_interval == 0:
            func = exec_range_func(0, len(self.sequential))
            x = func(forward_input)
        else:
            num_layers = len(self.sequential)
            x = forward_input
            for start_idx in range(0, num_layers, self.activation_checkpoint_interval):
                end_idx = min(
                    start_idx + self.activation_checkpoint_interval, num_layers
                )

                funcs = self.sequential[start_idx:end_idx]
                # Since we either pass tensors or tuples of tensors without unpacking, we
                # need to be careful not to double-wrap tensors with tuple.
                if not isinstance(x, tuple):
                    x = (x,)

                if self._is_checkpointable(funcs):
                    x = self.activation_checkpoint_func(
                        exec_range_func(start_idx, end_idx), *x
                    )
                else:
                    x = exec_range_func(start_idx, end_idx)(*x)
        if return_moe_losses:
            return x, moe_losses
        else:
            return x

    def clear_cache(self):
        """
        Recursively clears the kv cache on all layers
        """
        recursive_setattr(self.sequential, "layer_past", None)


def recursive_setattr(m, attr, value, assert_type=None, type_filter=None):
    """
    Recursively set attributes on a pytorch module or an iterable of modules.
    If an assert_type is provided, it will assert that the type of the value is the same as the assert_type.
    If a type_filter is provided, it will only set attributes on modules that match that type.
    """
    if assert_type is not None:
        assert isinstance(value, assert_type), "Value is not the correct type."

    # if m is a list or a generator, iterate over the elements
    if isinstance(m, (list, GeneratorType)):
        for i in m:
            recursive_setattr(i, attr, value, assert_type, type_filter)
    elif isinstance(m, torch.nn.Module):
        if hasattr(m, attr):
            if type_filter is None or isinstance(m, type_filter):
                setattr(m, attr, value)
        if hasattr(m, "children"):
            recursive_setattr(m.children(), attr, value, assert_type, type_filter)


def _set_use_cache(modules, value: bool):
    """
    Recursively sets an use_cache to `value` on a list of pytorch modules, if they have a use_cache attribute.
    use_cache is used to decide whether we cache past key value activations or not in inference.
    """
    recursive_setattr(modules, "use_cache", value, assert_type=bool)


def get_fusion_type(neox_args):
    fusion_type = SoftmaxFusionTypes.none
    if neox_args.scaled_upper_triang_masked_softmax_fusion:
        fusion_type = SoftmaxFusionTypes.upper_triang
    elif neox_args.scaled_masked_softmax_fusion:
        fusion_type = SoftmaxFusionTypes.general
    return fusion_type


def reduce_weight_grads_from_model_parallel_region(input_):
    """A hook that can be applied to any weight tensor via .register_hook().
    Allreduces grads for e.g. LN weights across the model parallel group.
    Needed to keep LNs in sync, despite them getting diff data -> diff gradients when using sequence parallel.
    """
    # Bypass the function if no TP -> no comm needed.
    if mpu.get_model_parallel_world_size() == 1:
        return input_

    # Upcast to fp32 if using fp32 allreduce.
    dt = input_.dtype
    if mpu.get_fp32_allreduce():
        input_ = input_.float()

    # All-reduce.
    dist.all_reduce(input_, group=mpu.get_model_parallel_group())

    # Restore the original gradient dtype.
    if mpu.get_fp32_allreduce():
        input_ = input_.to(dt)

    return input_


def mark_norms_for_sequence_parallel_grad_sync(module, neox_args):
    """Iterate through the modules in our model, and for any "...Norm" classnames,
    register a hook on each of that module's parameters which will allreduce norms' weights' grads across
    the model (sequence) parallel region. RowParallelLinear biases get the same hook.
    """

    if not neox_args.sequence_parallel:
        # if we aren't using sequence parallelism, this is a no-op
        return

    # A normalization wrapper and its child can both expose the same parameter.
    registered_parameters = set()
    for module_ in module.modules():
        if (
            isinstance(module_, mpu.RowParallelLinear)
            and module_.bias is not None
            and module_.bias.requires_grad
            and not module_.parallel_output
        ):
            # The bias is replicated but added after the reduce-scatter, to this rank's
            # part of the sequence only, so its gradient is partial on each rank.
            module_.bias.register_hook(reduce_weight_grads_from_model_parallel_region)
        if "norm" in type(module_).__name__.lower():
            # this is a norm, we want to allreduce its weight grads across sequence parallel region
            for param in module_.parameters():
                # Q/K/V norms set up their own TP grad handling; embedding norms run before SP scatter.
                if getattr(param, "skip_sequence_parallel_grad_sync", False):
                    continue
                if param.requires_grad and id(param) not in registered_parameters:
                    param.register_hook(reduce_weight_grads_from_model_parallel_region)
                    registered_parameters.add(id(param))


def get_parallel_linear(neox_args):
    if neox_args.te_columnparallel:
        from megatron.model.transformer_engine import (
            TEColumnParallelLinear as ColumnParallelLinear,
        )
    else:
        from megatron.mpu import ColumnParallelLinear
    if neox_args.te_rowparallel:
        from megatron.model.transformer_engine import (
            TERowParallelLinear as RowParallelLinear,
        )
    else:
        from megatron.mpu import RowParallelLinear

    return ColumnParallelLinear, RowParallelLinear
