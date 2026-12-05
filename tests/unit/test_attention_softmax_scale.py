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

import math
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelSelfAttention, _get_attention_scaling
from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG
from tools.ckpts import convert_neox_to_hf

HIDDEN = 32
NUM_HEADS = 4
HEAD_DIM = HIDDEN // NUM_HEADS
SEQ = 5


def _make_neox_args(**updates):
    config = deepcopy(BASE_CONFIG)
    config["global_num_gpus"] = 1
    config.update(updates)
    return NeoXArgs.from_dict(config)


def _make_attention(monkeypatch, layer_number=0, **updates):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so the CPU test needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=4,
        hidden_size=HIDDEN,
        num_attention_heads=NUM_HEADS,
        seq_length=SEQ,
        max_position_embeddings=SEQ,
        attention_dropout=0.0,
        **updates,
    )
    return ParallelSelfAttention(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=layer_number,
    )


def _reference_attention(query, key, value, mask, scale):
    # [sq, b, np, hn] x [sk, b, np, hn] -> [b, np, sq, sk]
    scores = torch.einsum("qbnh,kbnh->bnqk", query, key) * scale
    probs = torch.softmax(scores.masked_fill(mask, -10000.0), dim=-1)
    # -> [b, np, sq, hn]
    return torch.einsum("bnqk,kbnh->bnqh", probs, value)


@pytest.mark.cpu
@pytest.mark.parametrize("scale", [1 / 12, 0.5, 1.0])
@pytest.mark.parametrize("layer_scaling", [False, True])
def test_get_attention_scaling_uses_configured_scale(scale, layer_scaling):
    layer_number = 3
    norm_factor, coeff = _get_attention_scaling(
        hidden_size_per_attention_head=128,
        layer_number=layer_number,
        apply_query_key_layer_scaling=layer_scaling,
        mup=False,
        mup_attn_temp=1.0,
        attention_softmax_scale=scale,
    )

    if layer_scaling:
        assert coeff == layer_number
        assert math.isclose(norm_factor, layer_number / scale)
    else:
        assert coeff is None
        assert math.isclose(norm_factor, 1 / scale)
    # The scores are divided by norm_factor and the softmax multiplies them by coeff.
    assert math.isclose((coeff or 1.0) / norm_factor, scale)


@pytest.mark.cpu
def test_get_attention_scaling_is_unchanged_by_default():
    assert _get_attention_scaling(128, 3, False, False, 1.0) == (math.sqrt(128), None)
    assert _get_attention_scaling(128, 3, True, False, 1.0) == (
        3 * math.sqrt(128),
        3,
    )


@pytest.mark.cpu
def test_get_attention_scaling_rejects_mup():
    with pytest.raises(ValueError, match="not supported with mup"):
        _get_attention_scaling(128, 1, False, True, 1.0, attention_softmax_scale=1.0)


@pytest.mark.cpu
@torch.no_grad()
@pytest.mark.parametrize(
    "scale, layer_scaling",
    [(None, False), (1 / 12, False), (1, False), (1 / 12, True), (1.0, True)],
)
def test_global_attention_applies_configured_scale(monkeypatch, scale, layer_scaling):
    torch.manual_seed(1234)
    attention = _make_attention(
        monkeypatch,
        layer_number=2,
        attention_softmax_scale=scale,
        apply_query_key_layer_scaling=layer_scaling,
    )
    expected_scale = HEAD_DIM**-0.5 if scale is None else scale
    if scale is None:
        assert attention.flash_softmax_scale is None
    else:
        assert isinstance(attention.flash_softmax_scale, float)
        assert attention.flash_softmax_scale == scale

    query, key, value = (torch.randn(SEQ, 2, NUM_HEADS, HEAD_DIM) for _ in range(3))
    mask = torch.ones(SEQ, SEQ, dtype=torch.bool).triu(1)

    actual = attention.attention(query, key, value, None, mask)
    expected = _reference_attention(query, key, value, mask, expected_scale)
    torch.testing.assert_close(actual, expected)


@pytest.mark.cpu
def test_attention_softmax_scale_accepts_an_int():
    neox_args = _make_neox_args(attention_softmax_scale=1)
    assert neox_args.attention_softmax_scale == 1


@pytest.mark.cpu
@pytest.mark.parametrize("scale", [0, -0.1, float("inf"), float("nan")])
def test_attention_softmax_scale_must_be_positive(scale):
    with pytest.raises(ValueError, match="finite number greater than zero"):
        _make_neox_args(attention_softmax_scale=scale)


@pytest.mark.cpu
@pytest.mark.parametrize("parameterization", ["mup", "completep"])
def test_attention_softmax_scale_rejects_mup(parameterization):
    with pytest.raises(ValueError, match="not supported with `parameterization"):
        _make_neox_args(
            attention_softmax_scale=1.0,
            parameterization=parameterization,
            mup_base_hidden_size=64,
            mup_base_num_layers=2,
        )


def _export_config(**updates):
    config = {
        "num-layers": 1,
        "hidden-size": 8,
        "num-attention-heads": 2,
        "max-position-embeddings": 16,
        "model-parallel-size": 1,
        "tokenizer-type": "CharLevelTokenizer",
        "norm": "layernorm",
    }
    config.update(updates)
    return config


@pytest.mark.cpu
@pytest.mark.parametrize("architecture", ["neox", "llama", "mistral"])
def test_export_rejects_a_non_default_scale(architecture):
    config = _export_config(attention_softmax_scale=1.0)
    if architecture != "neox":
        config["use_bias_in_attn_linear"] = "none"
    with pytest.raises(NotImplementedError, match="attention_softmax_scale=1.0"):
        convert_neox_to_hf.create_config(config, architecture=architecture)


@pytest.mark.cpu
def test_export_accepts_the_default_scale():
    # head_dim = 8 / 2 = 4, so the default scale is 0.5.
    hf_config = convert_neox_to_hf.create_config(
        _export_config(attention_softmax_scale=0.5)
    )
    assert hf_config.num_attention_heads == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_te_softmax_scale_matches_dot_product_attention_init():
    pytest.importorskip("transformer_engine")
    from megatron.model.transformer_engine import _set_te_softmax_scale, te

    scale = 1 / 12
    kwargs = dict(
        num_attention_heads=NUM_HEADS,
        kv_channels=64,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="causal",
    )
    expected_attention = te.pytorch.DotProductAttention(softmax_scale=scale, **kwargs)
    default_attention = te.pytorch.DotProductAttention(**kwargs)
    attention = te.pytorch.DotProductAttention(**kwargs)
    _set_te_softmax_scale(attention, scale)

    torch.manual_seed(1234)
    query, key, value = (
        torch.randn(SEQ, 2, NUM_HEADS, 64, device="cuda", dtype=torch.bfloat16)
        for _ in range(3)
    )
    actual = attention(query, key, value)
    expected = expected_attention(query, key, value)
    torch.testing.assert_close(actual, expected)
    assert not torch.allclose(actual, default_attention(query, key, value))


def test_te_softmax_scale_rejects_unknown_attention_layout():
    pytest.importorskip("transformer_engine")
    from megatron.model.transformer_engine import _set_te_softmax_scale

    with pytest.raises(NotImplementedError, match="Transformer Engine version"):
        _set_te_softmax_scale(SimpleNamespace(flash_attention=None), 1.0)
