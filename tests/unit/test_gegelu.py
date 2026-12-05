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

from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from megatron import mpu
from megatron.model.activations import gegelu
from megatron.model.transformer import ParallelMLP
from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG
from tools.ckpts import convert_neox_to_hf

INF = float("inf")


def phi3_small_gegelu(input, limit=None):
    """Phi-3-small's gegelu (modeling_phi3_small.py), on its interleaved layout."""
    a_gelu, a_linear = input[..., ::2], input[..., 1::2]
    if limit is not None:
        a_gelu = torch.where(
            torch.isinf(a_gelu), a_gelu, a_gelu.clamp(min=None, max=limit)
        )
        a_linear = torch.where(
            torch.isinf(a_linear), a_linear, a_linear.clamp(min=-limit, max=limit)
        )
    out_gelu = a_gelu * torch.sigmoid(1.702 * a_gelu)
    return out_gelu * (a_linear + 1)


def chunked_to_interleaved(t):
    """NeoX's [x, gate] rows -> Phi-3-small's up_proj rows (gate even, x odd)."""
    x, gate = t.chunk(2, dim=0)
    return torch.stack((gate, x), dim=1).reshape(t.shape)


def make_mlp(monkeypatch, gegelu_limit, use_bias_in_mlp=True):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=8,
        intermediate_size=24,
        num_attention_heads=2,
        max_position_embeddings=4,
        activation="gegelu",
        gegelu_limit=gegelu_limit,
        use_bias_in_mlp=use_bias_in_mlp,
    )
    mlp = ParallelMLP(
        args,
        init_method=torch.nn.init.normal_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        multiple_of=args.mlp_multiple_of,
    )
    if use_bias_in_mlp:
        with torch.no_grad():
            mlp.linear1.bias.normal_()
    return mlp


@pytest.mark.cpu
@pytest.mark.parametrize("gegelu_limit", [None, 0.5])
@pytest.mark.parametrize("use_bias_in_mlp", [True, False])
def test_parallel_mlp_matches_phi3_small(monkeypatch, gegelu_limit, use_bias_in_mlp):
    mlp = make_mlp(monkeypatch, gegelu_limit, use_bias_in_mlp)
    assert mlp.activation_func.use_gegelu
    assert mlp.activation_func.gegelu_limit == gegelu_limit
    assert mlp.linear1.weight.shape[0] == 2 * mlp.linear2.weight.shape[1]

    # Phi-3-small's MLP, with NeoX's chunked weights moved to its layout.
    up_weight = chunked_to_interleaved(mlp.linear1.weight)
    up_bias = chunked_to_interleaved(mlp.linear1.bias) if use_bias_in_mlp else None

    x = 3 * torch.randn(4, 2, 8, requires_grad=True)
    output, output_bias = mlp(x)
    expected = F.linear(
        phi3_small_gegelu(F.linear(x, up_weight, up_bias), gegelu_limit),
        mlp.linear2.weight,
    )
    torch.testing.assert_close(output, expected)
    if use_bias_in_mlp:
        assert output_bias is mlp.linear2.bias
    else:
        assert output_bias is None

    if gegelu_limit is not None:
        # The test only exercises clamping if some inputs exceed the limit.
        projected, _ = mlp.linear1(x)
        assert (projected.abs() > gegelu_limit).any()

    params = [mlp.linear1.weight, mlp.linear2.weight]
    if use_bias_in_mlp:
        params.append(mlp.linear1.bias)
    inputs = (x, *params)
    grad_output = torch.randn_like(output)
    torch.testing.assert_close(
        torch.autograd.grad(output, inputs, grad_output),
        torch.autograd.grad(expected, inputs, grad_output),
    )


@pytest.mark.cpu
@pytest.mark.parametrize("limit", [None, 20.0])
def test_gegelu_matches_phi3_small_at_extremes(limit):
    values = torch.tensor([-INF, -100.0, -20.5, -1.0, 0.0, 1.0, 20.5, 100.0, INF])
    gate, x = torch.meshgrid(values, values, indexing="ij")
    interleaved = torch.stack((gate.flatten(), x.flatten()), dim=-1).flatten()

    torch.testing.assert_close(
        gegelu(x.flatten(), gate.flatten(), limit),
        phi3_small_gegelu(interleaved, limit),
        equal_nan=True,
    )


@pytest.mark.cpu
def test_gegelu_limit_clamps_each_half():
    # The gate is clamped from above only; the linear half on both sides.
    def quick_gelu(v):
        v = torch.tensor(v)
        return v * torch.sigmoid(1.702 * v)

    x = torch.tensor([30.0, -30.0, 30.0])
    gate = torch.tensor([30.0, 30.0, -30.0])
    expected = torch.stack(
        [
            quick_gelu(20.0) * (20 + 1),
            quick_gelu(20.0) * (-20 + 1),
            quick_gelu(-30.0) * (20 + 1),
        ]
    )
    torch.testing.assert_close(gegelu(x, gate, 20.0), expected)


def gegelu_arg_config(**overrides):
    config = deepcopy(BASE_CONFIG)
    config["global_num_gpus"] = 1
    config.update(overrides)
    return config


@pytest.mark.cpu
def test_gegelu_limit_accepts_int():
    args = NeoXArgs.from_dict(gegelu_arg_config(activation="gegelu", gegelu_limit=20))
    assert args.gegelu_limit == 20


@pytest.mark.cpu
def test_gegelu_limit_requires_gegelu():
    with pytest.raises(ValueError, match="only used by activation='gegelu'"):
        NeoXArgs.from_dict(gegelu_arg_config(activation="geglu", gegelu_limit=20.0))


@pytest.mark.cpu
@pytest.mark.parametrize("gegelu_limit", [0.0, -20.0])
def test_gegelu_limit_must_be_positive(gegelu_limit):
    with pytest.raises(ValueError, match="must be positive"):
        NeoXArgs.from_dict(
            gegelu_arg_config(activation="gegelu", gegelu_limit=gegelu_limit)
        )


@pytest.mark.cpu
def test_gegelu_rejects_moe():
    with pytest.raises(ValueError, match="not supported with MoE"):
        NeoXArgs.from_dict(gegelu_arg_config(activation="gegelu", moe_num_experts=2))


@pytest.mark.cpu
def test_hf_export_rejects_gegelu(tmp_path):
    config = {"activation": "gegelu", "norm": "rmsnorm"}
    with pytest.raises(NotImplementedError, match="gegelu"):
        convert_neox_to_hf.convert(
            str(tmp_path), config, str(tmp_path / "hf"), architecture="llama"
        )
