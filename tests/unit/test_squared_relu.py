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
from megatron.model.activations import get_activation
from megatron.model.transformer import ParallelMLP
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_hf

HIDDEN = 8
FFN = 16


def make_args(**overrides):
    values = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=HIDDEN,
        intermediate_size=FFN,
        num_attention_heads=2,
        max_position_embeddings=4,
        activation="squared_relu",
    )
    values.update(overrides)
    return NeoXArgs(**values)


def make_mlp(monkeypatch, **overrides):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    args = make_args(**overrides)
    return ParallelMLP(
        args,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        multiple_of=args.mlp_multiple_of,
    )


@pytest.mark.cpu
def test_squared_relu_forward_and_backward():
    activation_func, is_gated = get_activation(make_args())
    assert not is_gated

    x = torch.tensor(
        [-2.0, -0.5, 0.0, 0.5, 3.0], dtype=torch.float64, requires_grad=True
    )
    y = activation_func(x)
    torch.testing.assert_close(y, F.relu(x) ** 2)
    (grad,) = torch.autograd.grad(y.sum(), x)
    torch.testing.assert_close(grad, 2 * F.relu(x.detach()))


@pytest.mark.cpu
def test_squared_relu_mlp_width(monkeypatch):
    # Non-gated, so intermediate_size is used as is
    mlp = make_mlp(monkeypatch)
    assert mlp.linear1.weight.shape == (FFN, HIDDEN)
    assert mlp.linear2.weight.shape == (HIDDEN, FFN)


@pytest.mark.cpu
@pytest.mark.parametrize("bias", [False, True])
def test_squared_relu_mlp_matches_hf_nemotron(monkeypatch, bias):
    transformers = pytest.importorskip("transformers")
    from transformers.models.nemotron.modeling_nemotron import NemotronMLP

    torch.manual_seed(0)
    mlp = make_mlp(monkeypatch, use_bias_in_mlp=bias)
    hf_mlp = NemotronMLP(
        transformers.NemotronConfig(
            hidden_size=HIDDEN,
            intermediate_size=FFN,
            hidden_act="relu2",
            mlp_bias=bias,
        )
    )
    with torch.no_grad():
        hf_mlp.up_proj.weight.copy_(mlp.linear1.weight)
        hf_mlp.down_proj.weight.copy_(mlp.linear2.weight)
        if bias:
            # NeoX initializes biases to zero, so randomize them first
            mlp.linear1.bias.normal_()
            mlp.linear2.bias.normal_()
            hf_mlp.up_proj.bias.copy_(mlp.linear1.bias)
            hf_mlp.down_proj.bias.copy_(mlp.linear2.bias)

    x = torch.randn(4, 2, HIDDEN)
    output, output_bias = mlp(x)
    if output_bias is not None:
        output = output + output_bias
    torch.testing.assert_close(output, hf_mlp(x))


def export_config(**overrides):
    config = {
        "num-layers": 1,
        "hidden-size": HIDDEN,
        "intermediate-size": FFN,
        "num-attention-heads": 2,
        "max-position-embeddings": 16,
        "model-parallel-size": 1,
        "pipe-parallel-size": 1,
        "tokenizer-type": "CharLevelTokenizer",
        "norm": "layernorm",
        "activation": "squared_relu",
    }
    config.update(overrides)
    return config


@pytest.mark.cpu
def test_squared_relu_exports_to_gpt_neox_as_relu2():
    transformers = pytest.importorskip("transformers")

    hf_config = convert_neox_to_hf.create_config(export_config(), architecture="neox")
    assert hf_config.hidden_act == "relu2"
    hf_model = transformers.GPTNeoXForCausalLM(hf_config)
    act = hf_model.gpt_neox.layers[0].mlp.act
    x = torch.randn(3, HIDDEN)
    torch.testing.assert_close(act(x), F.relu(x) ** 2)


@pytest.mark.cpu
@pytest.mark.parametrize("architecture", ["llama", "mistral"])
def test_squared_relu_rejects_gated_hf_architectures(architecture):
    config = export_config(norm="rmsnorm", use_bias_in_attn_linear=False)
    with pytest.raises(NotImplementedError, match="squared_relu"):
        convert_neox_to_hf.create_config(config, architecture=architecture)
