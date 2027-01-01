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

import pytest
import torch
import torch.nn.functional as F

from megatron import mpu
from megatron.model.transformer import ParallelMLP
from megatron.neox_arguments import NeoXArgs


@pytest.mark.cpu
@pytest.mark.unforked
def test_bias_free_unfused_gelu_forward_and_backward(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        max_position_embeddings=4,
        activation="gelu",
        bias_gelu_fusion=False,
        use_bias_in_mlp=False,
    )
    mlp = ParallelMLP(
        args,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        multiple_of=args.mlp_multiple_of,
    )
    x = torch.randn(4, 2, args.hidden_size, requires_grad=True)

    output, output_bias = mlp(x)
    assert output_bias is None
    projected, projection_bias = mlp.linear1(x)
    assert projection_bias is None
    expected, _ = mlp.linear2(F.gelu(projected))
    torch.testing.assert_close(output, expected)

    inputs = (x, mlp.linear1.weight, mlp.linear2.weight)
    grad_output = torch.randn_like(output)
    torch.testing.assert_close(
        torch.autograd.grad(output, inputs, grad_output),
        torch.autograd.grad(expected, inputs, grad_output),
    )


def _mlp(monkeypatch, **overrides):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        max_position_embeddings=4,
        **overrides,
    )
    return ParallelMLP(
        args,
        init_method=torch.nn.init.normal_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        multiple_of=args.mlp_multiple_of,
    )


@pytest.mark.cpu
@pytest.mark.parametrize("gegelu_limit", [None, 0.5])
def test_gegelu_mlp_matches_phi3_small(monkeypatch, gegelu_limit):
    torch.manual_seed(0)
    mlp = _mlp(
        monkeypatch,
        intermediate_size=24,
        activation="gegelu",
        gegelu_limit=gegelu_limit,
    )
    with torch.no_grad():
        mlp.linear1.bias.normal_()
    x = 3 * torch.randn(4, 2, 8)

    output, _ = mlp(x)

    # Phi-3-small's gegelu (modeling_phi3_small.py). Its up_proj interleaves the
    # two halves that NeoX keeps as [x, gate] chunks: gate rows even, x rows odd.
    def interleave(t):
        x_half, gate_half = t.chunk(2, dim=0)
        return torch.stack((gate_half, x_half), dim=1).reshape(t.shape)

    h = F.linear(x, interleave(mlp.linear1.weight), interleave(mlp.linear1.bias))
    a_gelu, a_linear = h[..., ::2], h[..., 1::2]
    if gegelu_limit is not None:
        assert (h.abs() > gegelu_limit).any()
        a_gelu = a_gelu.clamp(max=gegelu_limit)
        a_linear = a_linear.clamp(-gegelu_limit, gegelu_limit)
    expected = F.linear(
        a_gelu * torch.sigmoid(1.702 * a_gelu) * (a_linear + 1), mlp.linear2.weight
    )
    torch.testing.assert_close(output, expected)


@pytest.mark.cpu
def test_squared_relu_mlp_matches_hf_nemotron(monkeypatch):
    from transformers import NemotronConfig
    from transformers.models.nemotron.modeling_nemotron import NemotronMLP

    torch.manual_seed(0)
    mlp = _mlp(
        monkeypatch,
        intermediate_size=16,
        activation="squared_relu",
        use_bias_in_mlp=False,
    )
    hf_mlp = NemotronMLP(
        NemotronConfig(
            hidden_size=8, intermediate_size=16, hidden_act="relu2", mlp_bias=False
        )
    )
    with torch.no_grad():
        hf_mlp.up_proj.weight.copy_(mlp.linear1.weight)
        hf_mlp.down_proj.weight.copy_(mlp.linear2.weight)
    x = torch.randn(4, 2, 8)

    output, _ = mlp(x)

    torch.testing.assert_close(output, hf_mlp(x))
