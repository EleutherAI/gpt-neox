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

import importlib
import sys
import types
import typing

import pytest
import torch

from megatron import mpu
from megatron.model.norms import NonParametricLayernorm
from megatron.model.transformer import ParallelTransformerLayer
from megatron.neox_arguments import NeoXArgs

pytestmark = pytest.mark.cpu

NORMS = typing.get_args(typing.get_type_hints(NeoXArgs)["norm"])


class _RecordingMultiheadAttention(torch.nn.Module):
    """Stands in for te.pytorch.MultiheadAttention and keeps its arguments."""

    def __init__(self, **kwargs):
        super().__init__()
        self.te_kwargs = kwargs


class _FakeTENorm(torch.nn.Module):
    """Stands in for te.pytorch.LayerNorm and te.pytorch.RMSNorm."""

    def __init__(self, hidden_size, eps, **kwargs):
        super().__init__()


def _fake_transformer_engine():
    te = types.ModuleType("transformer_engine")
    te.pytorch = types.SimpleNamespace(
        MultiheadAttention=_RecordingMultiheadAttention,
        Linear=torch.nn.Module,
        LayerNormMLP=torch.nn.Module,
        LayerNorm=_FakeTENorm,
        RMSNorm=_FakeTENorm,
    )
    te.common = types.SimpleNamespace(
        recipe=types.SimpleNamespace(DelayedScaling=object)
    )
    return te


@pytest.fixture
def te_wrapper(monkeypatch):
    """Import megatron.model.transformer_engine against a fake Transformer Engine."""
    import megatron.model

    name = "megatron.model.transformer_engine"
    monkeypatch.setitem(sys.modules, "transformer_engine", _fake_transformer_engine())
    # Record the current entries so they are restored after the test, then
    # import the wrapper afresh so it subclasses the fake classes.
    monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(megatron.model, "transformer_engine", None, raising=False)
    del sys.modules[name]
    monkeypatch.setenv("NVTE_TORCH_COMPILE", "0")
    module = importlib.import_module(name)

    monkeypatch.setattr(module, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    return module


def _build_te_layer(**overrides):
    args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        max_position_embeddings=4,
        te_mha=True,
        te_layernorm_mlp=False,
        layernorm_fusion=False,
        use_qk_norm=False,
        **overrides,
    )
    layer = ParallelTransformerLayer(
        args,
        attention_mask_func=None,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
    )
    return args, layer


@pytest.mark.parametrize("norm", NORMS)
def test_te_attention_builds_with_every_norm(te_wrapper, norm):
    _, layer = _build_te_layer(norm=norm)

    assert isinstance(layer.attention, te_wrapper.TEMultiheadAttention)
    # NeoX applies the norm before attention, so TE must not add one.
    te_kwargs = layer.attention.te_kwargs
    assert te_kwargs["input_layernorm"] is False
    assert te_kwargs["normalization"] in ("LayerNorm", "RMSNorm")


def test_te_attention_with_non_parametric_layernorm(te_wrapper):
    args, layer = _build_te_layer(
        norm="non_parametric_layernorm", layernorm_epsilon=1.0e-6
    )

    # NeoX applies the norm itself, without a learnable scale or bias...
    assert isinstance(layer.input_layernorm, NonParametricLayernorm)
    assert layer.input_layernorm.eps == args.layernorm_epsilon
    assert list(layer.input_layernorm.parameters()) == []
    # ...so TE must not build a LayerNorm with learnable weights in front of QKV.
    te_kwargs = layer.attention.te_kwargs
    assert te_kwargs["input_layernorm"] is False
    assert te_kwargs["normalization"] == "LayerNorm"
    assert te_kwargs["layernorm_epsilon"] == args.layernorm_epsilon
