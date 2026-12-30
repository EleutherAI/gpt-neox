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

import copy
import os

import deepspeed
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology

import pytest
import torch
import torch.nn.functional as F

from megatron import mpu
import megatron.model.transformer as transformer
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.neox_arguments import NeoXArgs

OUTSIDE = "post_norm_outside_residual"
INSIDE = "post_norm_inside_residual"
SANDWICH_INSIDE = "sandwich_norm_inside_residual"
SANDWICH_OUTSIDE = "sandwich_norm_outside_residual"
SANDWICH_PLACEMENTS = (SANDWICH_INSIDE, SANDWICH_OUTSIDE)


def arg_config(**overrides):
    config = dict(
        num_layers=1,
        hidden_size=4,
        num_attention_heads=2,
        max_position_embeddings=16,
        seq_length=8,
        train_micro_batch_size_per_gpu=1,
        lr=1.0e-3,
        global_num_gpus=1,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        pos_emb="none",
        use_cpu_initialization=True,
        mlp_multiple_of=4,
    )
    config.update(overrides)
    return config


@pytest.fixture(scope="module")
def single_rank():
    """Initialize the native attention RNG, collectives and pipeline on one rank."""
    device = (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )
    backend = "nccl" if device.type == "cuda" else "gloo"
    previous_rank = os.environ.get("LOCAL_RANK")
    os.environ["LOCAL_RANK"] = "0"
    torch.distributed.init_process_group(
        backend, store=torch.distributed.HashStore(), rank=0, world_size=1
    )
    try:
        deepspeed.init_distributed(dist_backend=backend, auto_mpi_discovery=False)
        topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
        mpu.initialize_model_parallel(1, topology=topology)
        deepspeed.checkpointing.configure(mpu)
        mpu.model_parallel_cuda_manual_seed(31)
        yield device, topology
    finally:
        mpu.destroy_model_parallel()
        torch.distributed.destroy_process_group()
        if previous_rank is None:
            del os.environ["LOCAL_RANK"]
        else:
            os.environ["LOCAL_RANK"] = previous_rank


def make_layer(device, placement, norm="layernorm", **overrides):
    args = NeoXArgs.from_dict(
        arg_config(norm=norm, norm_placement=placement, **overrides)
    )
    init = torch.nn.init.xavier_uniform_
    return transformer.ParallelTransformerLayer(
        args, gpt2_attention_mask_func, init, init, 0
    ).to(device)


def assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def reference_forward(layer, x, mask):
    """Independent residual equations, with explicit scaling, bias and dropout."""
    placement = layer.norm_placement
    pre = placement in ("pre_norm", *SANDWICH_PLACEMENTS)
    inside = placement in (INSIDE, SANDWICH_INSIDE)
    outside = placement in (OUTSIDE, SANDWICH_OUTSIDE)
    stream = layer.neox_args.residual_stream_multiplier
    branch = layer.neox_args.residual_branch_multiplier
    attention_norm = layer.input_layernorm
    mlp_norm = layer.post_attention_layernorm

    def update(output, bias, norm):
        if bias is not None:
            output = output + bias
        if inside:
            output = norm(output)
        return F.dropout(branch * output, layer.hidden_dropout, layer.training)

    attention_input = attention_norm(x) if pre else x
    a, ab = layer.attention(attention_input, mask)
    a_norm = (
        layer.attention_output_layernorm
        if placement in SANDWICH_PLACEMENTS
        else attention_norm
    )
    residual = stream * x + update(a, ab, a_norm)
    if outside:
        residual = a_norm(residual)

    if layer.gpt_j_residual:
        mlp_input = x
        if pre:
            mlp_input = attention_input if layer.gpt_j_tied else mlp_norm(x)
    else:
        mlp_input = mlp_norm(residual) if pre else residual
        residual = stream * residual

    m, mb = layer.mlp(mlp_input)
    m_norm = (
        layer.mlp_output_layernorm if placement in SANDWICH_PLACEMENTS else mlp_norm
    )
    output = residual + update(m, mb, m_norm)
    return m_norm(output) if outside else output


# Each placement, with biases, fused and unfused dropout, train and eval, and
# sequential, parallel and tied residuals.
@pytest.mark.parametrize(
    "placement,norm,residual,biases,fused,training",
    [
        ("pre_norm", "layernorm", "seq", (False, True), False, True),
        (OUTSIDE, "layernorm", "seq", (True, True), True, True),
        (INSIDE, "rmsnorm", "seq", (False, True), True, False),
        (INSIDE, "rmsnorm", "parallel", (True, True), False, True),
        (SANDWICH_INSIDE, "rmsnorm", "tied", (False, True), True, False),
        (SANDWICH_INSIDE, "layernorm", "parallel", (True, True), True, True),
        (SANDWICH_OUTSIDE, "rmsnorm", "seq", (True, False), False, True),
    ],
)
@pytest.mark.cpu
@pytest.mark.unforked
def test_norm_placement_forward_backward(
    single_rank, placement, norm, residual, biases, fused, training
):
    device, _ = single_rank
    torch.manual_seed(61)
    layer = make_layer(
        device,
        placement,
        norm=norm,
        gpt_j_residual=residual != "seq",
        gpt_j_tied=residual == "tied",
        use_bias_in_attn_linear=biases[0],
        use_bias_in_mlp=biases[1],
        bias_dropout_fusion=fused,
        hidden_dropout=0.35,
        residual_stream_multiplier=1.3,
        residual_branch_multiplier=0.4,
    ).train(training)
    # Nonzero projection biases and distinct gains expose misplaced additions and norms.
    with torch.no_grad():
        for projection in (layer.attention.dense, layer.mlp.linear2):
            if projection.bias is not None:
                projection.bias.copy_(torch.linspace(-0.2, 0.3, 4, device=device))
    norms = [layer.input_layernorm, layer.post_attention_layernorm]
    if placement in SANDWICH_PLACEMENTS:
        norms += [layer.attention_output_layernorm, layer.mlp_output_layernorm]
    gain_attr = {"rmsnorm": "scale", "scalenorm": "g", "layernorm": "weight"}.get(
        norm, "weight"
    )
    with torch.no_grad():
        for i, module in enumerate(norms):
            gain = getattr(module, gain_attr, None)
            if gain is None:
                assert not list(module.parameters())
                continue
            assert_close(gain, torch.ones_like(gain))
            gain.copy_(
                torch.linspace(0.7, 1.3, gain.numel(), device=device).reshape_as(gain)
                + i * 0.2
            )

    reference = copy.deepcopy(layer)
    x = torch.randn(3, 2, 4, device=device, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    mask = torch.ones(1, 1, 3, 3, dtype=torch.bool, device=device).triu(1)
    torch.manual_seed(31)
    actual = layer(x, mask)
    torch.manual_seed(31)
    expected = reference_forward(reference, y, mask)
    assert_close(actual, expected)

    coeff = torch.linspace(0.2, 1.1, x.numel(), device=device).view_as(x)
    (actual * coeff).sum().backward()
    (expected * coeff).sum().backward()
    assert_close(x.grad, y.grad)
    for param, ref in zip(layer.parameters(), reference.parameters()):
        if ref.grad is None:
            assert param.grad is None
        else:
            assert_close(param.grad, ref.grad)
