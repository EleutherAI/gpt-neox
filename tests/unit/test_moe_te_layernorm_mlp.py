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

"""MoE layers must apply the post-attention norm when te_layernorm_mlp is set.

Transformer Engine's LayerNormMLP normalizes its own input, so dense layers
pass it the raw residual. ParallelDroplessMoE has no norm of its own, so its
router and experts must get the normalized residual. Megablocks and
Transformer Engine need CUDA, so both blocks are replaced with stubs that
record the tensor the layer hands them.
"""

import logging
import sys
import types
from contextlib import nullcontext

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelTransformerLayer
from megatron.neox_arguments import NeoXArgs

pytestmark = pytest.mark.cpu

MOE_LAYER = 2
DENSE_LAYER = 1


class _RecordingBlock(torch.nn.Module):
    """Stands in for an MLP block and records the input it receives."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x.clone())
        return torch.zeros_like(x), None


class _StubMoE(_RecordingBlock):
    pass


class _StubTELayerNormMLP(_RecordingBlock):
    pass


def _make_layer(monkeypatch, layer_number, te_layernorm_mlp, residual):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so the CPU test needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    monkeypatch.setitem(
        sys.modules,
        "megatron.model.moe",
        types.SimpleNamespace(ParallelDroplessMoE=_StubMoE),
    )
    monkeypatch.setitem(
        sys.modules,
        "megatron.model.transformer_engine",
        types.SimpleNamespace(TELayerNormMLP=_StubTELayerNormMLP),
    )
    args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=4,
        hidden_size=32,
        num_attention_heads=4,
        seq_length=4,
        max_position_embeddings=4,
        norm="layernorm",
        moe_num_experts=2,
        moe_expert_interval=2,
        te_layernorm_mlp=te_layernorm_mlp,
        gpt_j_residual=residual != "sequential",
        gpt_j_tied=residual == "gpt_j_tied",
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    layer = ParallelTransformerLayer(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=layer_number,
    ).eval()
    # Give each norm its own affine parameters so that a swapped or
    # skipped norm changes the result.
    for module in (
        layer.input_layernorm,
        getattr(layer, "post_attention_layernorm", None),
    ):
        if module is not None:
            torch.nn.init.normal_(module.weight, mean=1.0, std=0.5)
            torch.nn.init.normal_(module.bias, std=0.5)
    x = 3 * torch.randn(args.seq_length, 1, args.hidden_size) + 1
    mask = torch.ones(args.seq_length, args.seq_length, dtype=torch.bool).triu(1)
    return layer, x, mask


def _mlp_residual(layer, x, mask, residual):
    """The unnormalized tensor the layer's MLP branch is computed from."""
    if residual != "sequential":
        return x
    attention, bias = layer.attention(layer.input_layernorm(x), mask)
    return x + attention + bias


RESIDUALS = ["sequential", "gpt_j", "gpt_j_tied"]


@pytest.mark.parametrize("te_layernorm_mlp", [True, False])
@pytest.mark.parametrize("residual", RESIDUALS)
@torch.no_grad()
def test_moe_receives_normalized_residual(monkeypatch, residual, te_layernorm_mlp):
    layer, x, mask = _make_layer(monkeypatch, MOE_LAYER, te_layernorm_mlp, residual)
    assert isinstance(layer.mlp, _StubMoE)

    layer(x, mask)

    raw = _mlp_residual(layer, x, mask, residual)
    if residual == "gpt_j_tied":
        expected = layer.input_layernorm(raw)
    else:
        expected = layer.post_attention_layernorm(raw)
    (received,) = layer.mlp.inputs
    assert not torch.allclose(expected, raw)
    torch.testing.assert_close(received, expected)


@pytest.mark.parametrize("residual", RESIDUALS)
@torch.no_grad()
def test_dense_te_layernorm_mlp_receives_raw_residual(monkeypatch, residual):
    layer, x, mask = _make_layer(monkeypatch, DENSE_LAYER, True, residual)
    assert isinstance(layer.mlp, _StubTELayerNormMLP)
    assert not hasattr(layer, "post_attention_layernorm")

    layer(x, mask)

    (received,) = layer.mlp.inputs
    torch.testing.assert_close(received, _mlp_residual(layer, x, mask, residual))


@pytest.mark.parametrize(
    "moe_num_experts, te_layernorm_mlp, warns",
    [(2, True, True), (2, False, False), (1, True, False)],
)
def test_warns_that_moe_layers_skip_te_layernorm_mlp(
    caplog, moe_num_experts, te_layernorm_mlp, warns
):
    with caplog.at_level(logging.WARNING):
        NeoXArgs(
            global_num_gpus=1,
            train_micro_batch_size_per_gpu=1,
            num_layers=4,
            hidden_size=32,
            num_attention_heads=4,
            seq_length=4,
            max_position_embeddings=4,
            moe_num_experts=moe_num_experts,
            moe_expert_interval=2,
            te_layernorm_mlp=te_layernorm_mlp,
        )
    messages = [record.getMessage() for record in caplog.records]
    assert any("te_layernorm_mlp only applies" in m for m in messages) == warns
