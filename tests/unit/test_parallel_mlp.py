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


def _build_mlp(**overrides):
    args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        max_position_embeddings=4,
        **overrides,
    )
    return ParallelMLP(
        args,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        multiple_of=args.mlp_multiple_of,
    )


@pytest.mark.cpu
@pytest.mark.parametrize("use_bias_in_mlp", [True, False])
def test_gelu_tanh_is_tanh_approximate_gelu(monkeypatch, use_bias_in_mlp):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    mlp = _build_mlp(activation="gelu_tanh", use_bias_in_mlp=use_bias_in_mlp)
    if use_bias_in_mlp:
        torch.nn.init.normal_(mlp.linear1.bias)
    x = torch.randn(4, 2, 8, requires_grad=True)

    output, _ = mlp(x)
    projected, projection_bias = mlp.linear1(x)
    if use_bias_in_mlp:
        projected = projected + projection_bias
    expected, _ = mlp.linear2(F.gelu(projected, approximate="tanh"))
    torch.testing.assert_close(output, expected)
    # Not the exact GELU
    erf_output, _ = mlp.linear2(F.gelu(projected))
    assert not torch.allclose(output, erf_output)


@pytest.mark.cpu
def test_gelu_tanh_matches_bias_gelu_fusion(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    unfused = _build_mlp(activation="gelu_tanh", use_bias_in_mlp=True)
    fused = _build_mlp(activation="gelu", bias_gelu_fusion=True, use_bias_in_mlp=True)
    torch.nn.init.normal_(unfused.linear1.bias)
    fused.load_state_dict(unfused.state_dict())
    x = torch.randn(4, 2, 8)
    x_unfused = x.clone().requires_grad_(True)
    x_fused = x.clone().requires_grad_(True)

    output_unfused, _ = unfused(x_unfused)
    output_fused, _ = fused(x_fused)
    torch.testing.assert_close(output_unfused, output_fused)

    grad_output = torch.randn_like(output_unfused)
    grads_unfused = torch.autograd.grad(
        output_unfused,
        (x_unfused, unfused.linear1.weight, unfused.linear1.bias),
        grad_output,
    )
    grads_fused = torch.autograd.grad(
        output_fused,
        (x_fused, fused.linear1.weight, fused.linear1.bias),
        grad_output,
    )
    torch.testing.assert_close(grads_unfused, grads_fused)


@pytest.mark.cpu
def test_hf_export_maps_gelu_tanh_to_gelu_pytorch_tanh():
    from transformers.activations import ACT2FN

    from megatron.model.activations import gelu_tanh
    from tools.ckpts import convert_neox_to_hf

    config = {
        "num-layers": 1,
        "hidden-size": 8,
        "num-attention-heads": 2,
        "max-position-embeddings": 16,
        "model-parallel-size": 1,
        "tokenizer-type": "CharLevelTokenizer",
        "activation": "gelu_tanh",
    }
    hf_config = convert_neox_to_hf.create_config(config, architecture="neox")
    assert hf_config.hidden_act == "gelu_pytorch_tanh"
    x = torch.randn(64)
    torch.testing.assert_close(ACT2FN[hf_config.hidden_act](x), gelu_tanh(x))


@pytest.mark.cpu
@pytest.mark.parametrize("architecture", ["llama", "mistral"])
def test_hf_export_rejects_gelu_tanh_for_gated_mlps(architecture):
    from tools.ckpts import convert_neox_to_hf

    config = {"activation": "gelu_tanh"}
    if architecture == "mistral":
        config["use-bias-in-attn-linear"] = "none"
    with pytest.raises(NotImplementedError, match="gelu_tanh"):
        convert_neox_to_hf.create_config(config, architecture=architecture)
