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

import sys
import types
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelTransformerLayer, is_moe_layer
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import _validate_moe_layer_indices
from tests.common import BASE_CONFIG

pytestmark = pytest.mark.cpu


def _moe_layers(num_layers, **overrides):
    args = {
        "moe_num_experts": 8,
        "moe_expert_interval": 1,
        "moe_layer_indices": None,
    }
    args.update(overrides)
    neox_args = SimpleNamespace(**args)
    return [i for i in range(num_layers) if is_moe_layer(neox_args, i)]


def test_null_moe_layer_indices_uses_expert_interval():
    assert _moe_layers(6) == [0, 1, 2, 3, 4, 5]
    assert _moe_layers(6, moe_expert_interval=2) == [0, 2, 4]
    assert _moe_layers(6, moe_expert_interval=3) == [0, 3]


def test_moe_layer_indices_overrides_expert_interval():
    assert _moe_layers(6, moe_expert_interval=2, moe_layer_indices=[1, 4]) == [1, 4]
    # Order in the config does not matter.
    assert _moe_layers(6, moe_layer_indices=[5, 0]) == [0, 5]


def test_no_moe_layers_when_moe_is_disabled():
    assert _moe_layers(6, moe_num_experts=1) == []
    assert _moe_layers(6, moe_num_experts=1, moe_layer_indices=[1, 4]) == []


def _make_neox_args(**updates):
    config = deepcopy(BASE_CONFIG)
    config["global_num_gpus"] = 1
    config.update(updates)
    return NeoXArgs.from_dict(config)


def test_neox_args_accept_valid_moe_layer_indices():
    neox_args = _make_neox_args(
        num_layers=4, moe_num_experts=8, moe_layer_indices=[3, 1]
    )
    assert neox_args.moe_layer_indices == [3, 1]
    assert [i for i in range(4) if is_moe_layer(neox_args, i)] == [1, 3]


def test_neox_args_default_moe_layer_indices_is_null():
    neox_args = _make_neox_args(num_layers=4, moe_num_experts=8)
    assert neox_args.moe_layer_indices is None


@pytest.mark.parametrize(
    ("moe_layer_indices", "message"),
    [
        ([], "is empty"),
        ([4], "entry 4 is out of range.*from 0 to 3 for num_layers=4"),
        ([-1], "entry -1 is out of range"),
        ([1, 3, 1], r"more than once: \[1\]"),
        ([True], "must contain integers; got True"),
        ([1.0], "must contain integers; got 1.0"),
        (["1"], "must contain integers; got '1'"),
    ],
)
def test_neox_args_reject_invalid_moe_layer_indices(moe_layer_indices, message):
    with pytest.raises(ValueError, match=message):
        _make_neox_args(
            num_layers=4, moe_num_experts=8, moe_layer_indices=moe_layer_indices
        )


def test_neox_args_ignore_moe_layer_indices_when_moe_is_disabled():
    neox_args = _make_neox_args(num_layers=4, moe_num_experts=1, moe_layer_indices=[9])
    assert not any(is_moe_layer(neox_args, i) for i in range(4))


def test_moe_layer_indices_reject_layers_without_an_mlp_to_replace():
    attention_config = ["global", "mamba", "rwkv", "gmlp", "amlp", "flash"]
    _validate_moe_layer_indices([0, 5], 6, attention_config)
    with pytest.raises(ValueError, match=r"cannot use MoE: 1 \(mamba\), 3 \(gmlp\)"):
        _validate_moe_layer_indices([0, 1, 3], 6, attention_config)


class _FakeDroplessMoE(torch.nn.Module):
    def __init__(self, neox_args, init_method, output_layer_init_method):
        super().__init__()


def test_transformer_layers_use_moe_only_at_listed_indices(monkeypatch):
    # megablocks is not needed to check which layers get an MoE block.
    fake_moe = types.ModuleType("megatron.model.moe")
    fake_moe.ParallelDroplessMoE = _FakeDroplessMoE
    monkeypatch.setitem(sys.modules, "megatron.model.moe", fake_moe)
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    neox_args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=4,
        hidden_size=32,
        num_attention_heads=4,
        seq_length=4,
        max_position_embeddings=4,
        moe_num_experts=4,
        moe_expert_interval=2,
        moe_layer_indices=[1, 2],
    )

    layers = [
        ParallelTransformerLayer(
            neox_args,
            attention_mask_func=gpt2_attention_mask_func,
            init_method=torch.nn.init.xavier_uniform_,
            output_layer_init_method=torch.nn.init.xavier_uniform_,
            layer_number=i,
        )
        for i in range(neox_args.num_layers)
    ]

    assert [layer.num_experts for layer in layers] == [1, 4, 4, 1]
    assert [isinstance(layer.mlp, _FakeDroplessMoE) for layer in layers] == [
        False,
        True,
        True,
        False,
    ]
