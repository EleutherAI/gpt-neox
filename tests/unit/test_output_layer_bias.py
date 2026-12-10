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

from megatron import mpu
from megatron.model.parameterization import get_param_groups, output_multiplier
from megatron.model.transformer import ParallelLinear
from megatron.neox_arguments import NeoXArgs

HIDDEN = 8
VOCAB = 32


def make_args(**overrides):
    config = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=2,
        max_position_embeddings=4,
        padded_vocab_size=VOCAB,
        no_weight_tying=True,
    )
    config.update(overrides)
    return NeoXArgs(**config)


def make_output_layer(monkeypatch, args, tp_size=1, tp_rank=0):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", tp_size)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", tp_rank)
    # Every rank builds the same full weight on CPU and keeps its own vocab slice
    torch.manual_seed(0)
    return ParallelLinear(args, parallel_output=True, init_method=torch.nn.init.normal_)


@pytest.mark.cpu
def test_output_layer_bias_is_added_to_logits(monkeypatch):
    layer = make_output_layer(monkeypatch, make_args(use_bias_in_output_layer=True))
    linear = layer.final_linear
    assert linear.bias.shape == (VOCAB,)
    assert not linear.bias.any()
    assert linear.bias.model_parallel and linear.bias.partition_dim == 0

    with torch.no_grad():
        linear.bias.normal_()
    x = torch.randn(2, 3, HIDDEN)
    logits, output_bias = layer(x)
    assert output_bias is None
    torch.testing.assert_close(logits, x @ linear.weight.T + linear.bias)


@pytest.mark.cpu
def test_tensor_parallel_output_layer_bias_matches_one_rank(monkeypatch):
    args = make_args(use_bias_in_output_layer=True)
    full = make_output_layer(monkeypatch, args)
    with torch.no_grad():
        full.final_linear.bias.normal_()
    x = torch.randn(2, 3, HIDDEN)
    grad = torch.randn(2, 3, VOCAB)
    logits, _ = full(x)
    logits.backward(grad)

    shard_logits = []
    for rank in range(2):
        shard = make_output_layer(monkeypatch, args, tp_size=2, tp_rank=rank)
        linear = shard.final_linear
        assert linear.bias.shape == (VOCAB // 2,)
        torch.testing.assert_close(
            linear.weight, full.final_linear.weight.chunk(2)[rank]
        )
        with torch.no_grad():
            linear.bias.copy_(full.final_linear.bias.chunk(2)[rank])
        out, _ = shard(x)
        out.backward(grad.chunk(2, dim=-1)[rank])
        torch.testing.assert_close(
            linear.bias.grad, full.final_linear.bias.grad.chunk(2)[rank]
        )
        shard_logits.append(out.detach())
    torch.testing.assert_close(torch.cat(shard_logits, dim=-1), logits.detach())


@pytest.mark.cpu
@pytest.mark.parametrize("parameterization", ["mup", "completep"])
def test_output_layer_bias_is_not_scaled_with_width(monkeypatch, parameterization):
    args = make_args(
        use_bias_in_output_layer=True,
        parameterization=parameterization,
        mup_base_hidden_size=HIDDEN // 2,
        mup_base_num_layers=1,
        optimizer={"type": "adam", "params": {"lr": 1e-3}},
    )
    layer = make_output_layer(monkeypatch, args)
    linear = layer.final_linear
    multiplier = output_multiplier(args)
    assert multiplier != 1.0

    with torch.no_grad():
        linear.bias.normal_()
    x = torch.randn(2, 3, HIDDEN)
    logits, _ = layer(x)
    torch.testing.assert_close(logits, (x * multiplier) @ linear.weight.T + linear.bias)

    (group,) = [
        g
        for g in get_param_groups(layer, args)
        if any(p is linear.bias for p in g["params"])
    ]
    assert group["lr_scale"] == 1.0
