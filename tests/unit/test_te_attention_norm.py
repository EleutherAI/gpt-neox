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

import megatron.model
from megatron import mpu
from megatron.model.transformer import ParallelTransformerLayer
from megatron.neox_arguments import NeoXArgs


class _RecordingMultiheadAttention(torch.nn.Module):
    """Stands in for te.pytorch.MultiheadAttention and keeps its arguments."""

    def __init__(self, **kwargs):
        super().__init__()
        self.te_kwargs = kwargs


@pytest.fixture
def fake_te(monkeypatch):
    """Import megatron.model.transformer_engine against a fake Transformer Engine."""
    te = types.ModuleType("transformer_engine")
    te.pytorch = types.SimpleNamespace(
        MultiheadAttention=_RecordingMultiheadAttention,
        Linear=torch.nn.Module,
        LayerNormMLP=torch.nn.Module,
        LayerNorm=torch.nn.Identity,
        RMSNorm=torch.nn.Identity,
    )
    te.common = types.SimpleNamespace(
        recipe=types.SimpleNamespace(DelayedScaling=object)
    )
    monkeypatch.setitem(sys.modules, "transformer_engine", te)

    # Record the current entries so they are restored after the test, then
    # import the wrapper afresh so it subclasses the fake classes.
    name = "megatron.model.transformer_engine"
    monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setattr(megatron.model, "transformer_engine", None, raising=False)
    del sys.modules[name]
    monkeypatch.setenv("NVTE_TORCH_COMPILE", "0")
    wrapper = importlib.import_module(name)

    monkeypatch.setattr(wrapper, "get_tensor_model_parallel_group", lambda: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "norm", typing.get_args(typing.get_type_hints(NeoXArgs)["norm"])
)
def test_te_attention_builds_with_every_norm(fake_te, norm):
    args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        max_position_embeddings=4,
        te_mha=True,
        norm=norm,
    )
    layer = ParallelTransformerLayer(
        args,
        attention_mask_func=None,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
    )

    # NeoX applies the norm before attention, so TE must not add its own.
    assert layer.attention.te_kwargs["input_layernorm"] is False
