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

from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.norms import PerHeadLayerNorm, PerHeadRMSNorm, RMSNorm
from megatron.model.parameterization import get_param_groups
from megatron.model.transformer import (
    ParallelTransformerLayer,
    _configure_qk_norm_tp_grads,
)
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import _validate_qk_norm_args
from tests.common import BASE_CONFIG

pytestmark = pytest.mark.cpu

# A tiny Cohere-like model: GQA, so Q and K norms have different head counts.
HIDDEN_SIZE = 64
NUM_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS
HF_INTERMEDIATE_SIZE = 48
SEQ_LENGTH = 16


def _hf_cohere():
    """transformers' Cohere classes, or None (requirements.txt pins a version without Cohere)."""
    try:
        from transformers import CohereConfig, CohereForCausalLM
        from transformers.models.cohere.modeling_cohere import CohereLayerNorm
    except ImportError:
        return None
    if "use_qk_norm" not in CohereConfig().to_dict():
        return None
    return SimpleNamespace(
        config=CohereConfig, model=CohereForCausalLM, layer_norm=CohereLayerNorm
    )


requires_hf_cohere = pytest.mark.skipif(
    _hf_cohere() is None, reason="transformers has no Cohere model with use_qk_norm"
)


# --- Argument validation ------------------------------------------------------------


def validate_qk_args(**overrides):
    args = {
        "use_qk_norm": True,
        "qk_norm": "layernorm",
        "qk_norm_type": "per_head",
        "qk_norm_separate": True,
        "qk_norm_across_tp": False,
        "norm": "layernorm",
        "layernorm_fusion": False,
        "rmsnorm_fusion": False,
        "hidden_size": 256,
        "num_attention_heads": 8,
        "num_kv_heads": 2,
        "model_parallel_size": 2,
        "qk_norm_weight_per_head": True,
    }
    args.update(overrides)
    _validate_qk_norm_args(**args)


@pytest.mark.parametrize("qk_norm", ["layernorm", "rmsnorm", None])
@pytest.mark.parametrize("num_kv_heads", [None, 2])
def test_per_head_weights_accept_layernorm_and_rmsnorm(qk_norm, num_kv_heads):
    validate_qk_args(qk_norm=qk_norm, num_kv_heads=num_kv_heads)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"use_qk_norm": False, "qk_norm": None}, "use_qk_norm=True"),
        ({"qk_norm_type": "across_heads"}, "qk_norm_type='per_head'"),
        ({"qk_norm_separate": False}, "qk_norm_separate=True"),
        ({"qk_norm": "non_parametric_layernorm"}, "'non_parametric_layernorm'"),
        ({"qk_norm": "scalenorm"}, "'scalenorm'"),
        ({"qk_norm": "te_layernorm"}, "'te_layernorm'"),
        ({"qk_norm": None, "norm": "te_rmsnorm"}, "'te_rmsnorm'"),
        ({"layernorm_fusion": True}, "layernorm_fusion=False"),
        ({"qk_norm": "rmsnorm", "rmsnorm_fusion": True}, "rmsnorm_fusion=False"),
    ],
)
def test_per_head_weights_reject_incompatible_options(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_qk_args(**overrides)


def test_fusion_of_the_other_norm_is_allowed():
    validate_qk_args(qk_norm="layernorm", norm="rmsnorm", rmsnorm_fusion=True)


def test_neox_args_validate_the_flag():
    def neox_args(**updates):
        return NeoXArgs.from_dict(
            {**deepcopy(BASE_CONFIG), "global_num_gpus": 1, **updates}
        )

    assert neox_args().qk_norm_weight_per_head is False
    with pytest.raises(ValueError, match="qk_norm_separate=True"):
        neox_args(use_qk_norm=True, qk_norm_weight_per_head=True)


# --- The per-head norms ---------------------------------------------------------------


def _random_per_head_norm(norm_class, num_heads, head_dim, **kwargs):
    norm = norm_class(num_heads, head_dim, **kwargs)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in norm.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator))
    return norm


@pytest.mark.parametrize("bias", [False, True])
def test_per_head_layernorm_normalizes_each_head_with_its_own_weight(bias):
    x = torch.randn(2, 5, 3, 8) * 4 + 1  # [b, s, heads, head_dim]
    norm = _random_per_head_norm(PerHeadLayerNorm, 3, 8, eps=1e-5, bias=bias)

    mean = x.mean(-1, keepdim=True)
    variance = (x - mean).pow(2).mean(-1, keepdim=True)
    expected = (x - mean) / torch.sqrt(variance + 1e-5) * norm.weight
    if bias:
        expected = expected + norm.bias
    torch.testing.assert_close(norm(x), expected)


@torch.no_grad()
def test_per_head_layernorm_matches_shared_layernorm_per_head():
    x = torch.randn(4, 3, 8)
    norm = _random_per_head_norm(PerHeadLayerNorm, 3, 8, eps=1e-6)
    for head in range(3):
        shared = torch.nn.LayerNorm(8, eps=1e-6)
        shared.weight.copy_(norm.weight[head])
        shared.bias.copy_(norm.bias[head])
        torch.testing.assert_close(norm(x)[:, head], shared(x[:, head]))


@requires_hf_cohere
@torch.no_grad()
@pytest.mark.parametrize("num_heads", [NUM_HEADS, NUM_KV_HEADS])
def test_per_head_layernorm_matches_hf_cohere_layernorm(num_heads):
    hf_norm = _hf_cohere().layer_norm(hidden_size=(num_heads, HEAD_DIM), eps=1e-5)
    norm = _random_per_head_norm(PerHeadLayerNorm, num_heads, HEAD_DIM, bias=False)
    hf_norm.weight.copy_(norm.weight)
    for dtype in (torch.float32, torch.bfloat16):
        x = (torch.randn(2, 7, num_heads, HEAD_DIM) * 3 + 0.5).to(dtype)
        assert norm(x).dtype == dtype
        torch.testing.assert_close(norm(x), hf_norm(x))


@torch.no_grad()
def test_per_head_rmsnorm_matches_rmsnorm_per_head():
    x = torch.randn(4, 3, 8)
    norm = _random_per_head_norm(PerHeadRMSNorm, 3, 8, eps=1e-6)
    for head in range(3):
        shared = RMSNorm(8, eps=1e-6)
        shared.scale.copy_(norm.scale[head])
        torch.testing.assert_close(norm(x)[:, head], shared(x[:, head]))


def test_per_head_norms_keep_the_input_dtype():
    x = torch.randn(2, 3, 8, dtype=torch.bfloat16)
    for norm in (PerHeadLayerNorm(3, 8), PerHeadRMSNorm(3, 8)):
        assert norm(x).dtype == torch.bfloat16


# --- Attention layers -------------------------------------------------------------------


def _layer_args(**updates):
    config = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        precision="fp32",
        num_layers=1,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=3 * HF_INTERMEDIATE_SIZE,
        num_attention_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        seq_length=SEQ_LENGTH,
        max_position_embeddings=SEQ_LENGTH,
        activation="swiglu",
        pos_emb="rotary",
        norm="layernorm",
        use_bias_in_norms=False,
        use_qk_norm=True,
        qk_norm_separate=True,
        qk_norm_weight_per_head=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        optimizer={"type": "adam", "params": {"lr": 1e-3}},
        weight_decay=0.1,
    )
    config.update(updates)
    return NeoXArgs(**config)


def _make_layer(monkeypatch, **updates):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so the CPU test needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    args = _layer_args(**updates)
    torch.manual_seed(0)
    layer = ParallelTransformerLayer(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
    )
    return layer, args


@pytest.mark.parametrize(
    ("qk_norm", "norm_class", "names"),
    [
        ("layernorm", PerHeadLayerNorm, {"weight"}),
        ("rmsnorm", PerHeadRMSNorm, {"scale"}),
    ],
)
def test_attention_learns_a_weight_per_query_and_key_head(
    monkeypatch, qk_norm, norm_class, names
):
    layer, _ = _make_layer(monkeypatch, qk_norm=qk_norm)
    attention = layer.attention
    for norm, heads in (
        (attention.q_layernorm, NUM_HEADS),
        (attention.k_layernorm, NUM_KV_HEADS),
    ):
        assert isinstance(norm, norm_class)
        shapes = {name: tuple(p.shape) for name, p in norm.named_parameters()}
        assert shapes == {name: (heads, HEAD_DIM) for name in names}


def test_per_head_layernorm_bias_follows_use_bias_in_norms(monkeypatch):
    layer, _ = _make_layer(monkeypatch, use_bias_in_norms=True)
    assert layer.attention.k_layernorm.bias.shape == (NUM_KV_HEADS, HEAD_DIM)


def test_per_head_weights_add_the_missing_parameters(monkeypatch):
    per_head, _ = _make_layer(monkeypatch)
    shared, _ = _make_layer(monkeypatch, qk_norm_weight_per_head=False)

    def count(layer):
        return sum(p.numel() for p in layer.parameters())

    # One extra [head_dim] weight for every Q and K head but the first.
    assert count(per_head) - count(shared) == (NUM_HEADS + NUM_KV_HEADS - 2) * HEAD_DIM
    # Command R+'s 64 layers, 96 query heads, 8 key heads and head_dim 128.
    assert 64 * (96 + 8 - 2) * 128 == 835_584


@torch.no_grad()
def test_flag_off_is_unchanged_and_equals_identical_head_weights(monkeypatch):
    shared, args = _make_layer(monkeypatch, qk_norm_weight_per_head=False)
    q_norm, k_norm = shared.attention.q_layernorm, shared.attention.k_layernorm
    # Flag off: one [head_dim] LayerNorm weight shared by every head, as before.
    assert type(q_norm) is torch.nn.LayerNorm and type(k_norm) is torch.nn.LayerNorm
    assert q_norm.weight.shape == k_norm.weight.shape == (HEAD_DIM,)
    q_norm.weight.normal_()
    k_norm.weight.normal_()

    # Per-head weights that repeat the shared weight compute the same layer.
    per_head, _ = _make_layer(monkeypatch)
    state = shared.state_dict()
    state["attention.q_layernorm.weight"] = q_norm.weight.expand(NUM_HEADS, -1)
    state["attention.k_layernorm.weight"] = k_norm.weight.expand(NUM_KV_HEADS, -1)
    per_head.load_state_dict(state)

    x = torch.randn(SEQ_LENGTH, 2, HIDDEN_SIZE)
    mask = torch.ones(SEQ_LENGTH, SEQ_LENGTH, dtype=torch.bool).triu(1)
    torch.testing.assert_close(per_head(x, mask), shared(x, mask))


@pytest.mark.parametrize("world_size", [1, 2])
def test_per_head_weights_are_sharded_not_hooked(world_size):
    q_norm, k_norm = PerHeadLayerNorm(2, 8), PerHeadLayerNorm(1, 8)
    _configure_qk_norm_tp_grads(
        q_norm, k_norm, "per_head", "layernorm", False, world_size, True
    )
    for parameter in [*q_norm.parameters(), *k_norm.parameters()]:
        assert parameter.skip_sequence_parallel_grad_sync
        assert not parameter._backward_hooks
        sharded = world_size > 1
        assert getattr(parameter, "model_parallel", False) == sharded
        if sharded:
            assert parameter.partition_dim == 0 and parameter.partition_stride == 1


@pytest.mark.parametrize("parameterization", ["sp", "mup"])
def test_per_head_weights_are_optimized_like_norm_weights(
    monkeypatch, parameterization
):
    layer, args = _make_layer(
        monkeypatch, parameterization=parameterization, mup_base_hidden_size=32
    )
    groups = get_param_groups(layer, args)

    def group_of(parameter):
        (group,) = [g for g in groups if any(p is parameter for p in g["params"])]
        return group

    norm_group = group_of(layer.input_layernorm.weight)
    assert norm_group.get("weight_decay") == 0.0
    for parameter in (
        layer.attention.q_layernorm.weight,
        layer.attention.k_layernorm.weight,
    ):
        # No weight decay, and under mup the vector (not the matrix) learning rate.
        assert group_of(parameter) is norm_group
    if parameterization == "mup":
        dense_group = group_of(layer.attention.dense.weight)
        assert dense_group["lr_scale"] != norm_group["lr_scale"]
