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

"""QK normalization after RoPE, as in Llama 4 Scout (issue #1527)."""

from contextlib import nullcontext

import pytest
import torch
import torch.nn.functional as F

import megatron.model.transformer as transformer
from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelSelfAttention
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import _validate_qk_norm_args

pytestmark = pytest.mark.cpu

SCOUT_EPS = 1.0e-5
HIDDEN_SIZE = 64
NUM_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS
SEQ_LENGTH = 6


def llama4_rmsnorm(x, eps):
    """Meta's reference, models/llama4/model.py in meta-llama/llama-models."""

    def _norm(y):
        return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)

    return _norm(x.float()).type_as(x)


def head_rms(x):
    return x.float().pow(2).mean(-1).sqrt()


def assert_head_rms(x, expected=1.0):
    # eps shrinks the RMS by about eps / (2 * mean(x^2)), hence the tolerance.
    rms = head_rms(x)
    torch.testing.assert_close(rms, torch.full_like(rms, expected), rtol=1e-4, atol=0)


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


def validate_qk_args(**overrides):
    args = {
        "use_qk_norm": True,
        "qk_norm": "rmsnorm",
        "qk_norm_type": "per_head",
        "qk_norm_separate": False,
        "qk_norm_across_tp": False,
        "norm": "rmsnorm",
        "layernorm_fusion": False,
        "rmsnorm_fusion": False,
        "hidden_size": HIDDEN_SIZE,
        "num_attention_heads": NUM_HEADS,
        "num_kv_heads": NUM_KV_HEADS,
        "model_parallel_size": 1,
        "qk_norm_position": "post_rope",
    }
    args.update(overrides)
    _validate_qk_norm_args(**args)


def test_post_rope_validation_accepts_per_head_settings():
    validate_qk_args()
    validate_qk_args(num_kv_heads=None)
    validate_qk_args(qk_norm_separate=True)
    validate_qk_args(rmsnorm_fusion=True)
    validate_qk_args(qk_norm="layernorm")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"use_qk_norm": False, "qk_norm": None}, "use_qk_norm=True"),
        ({"qk_norm_type": "across_heads"}, "qk_norm_type='per_head'"),
        ({"qk_norm_position": "after_attention"}, "Invalid qk_norm_position"),
    ],
)
def test_post_rope_validation_rejects_unsupported_settings(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_qk_args(**overrides)


def test_pre_rope_validation_is_unchanged():
    validate_qk_args(qk_norm_position="pre_rope")
    validate_qk_args(use_qk_norm=False, qk_norm=None, qk_norm_position="pre_rope")
    validate_qk_args(
        qk_norm_position="pre_rope",
        qk_norm_type="across_heads",
        qk_norm_separate=True,
        qk_norm_across_tp=True,
        model_parallel_size=2,
    )


def _neox_config(**overrides):
    config = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        seq_length=SEQ_LENGTH,
        max_position_embeddings=SEQ_LENGTH,
        pos_emb="rotary",
        norm="rmsnorm",
        rms_norm_epsilon=SCOUT_EPS,
        attention_dropout=0.0,
        use_bias_in_attn_linear="none",
        use_qk_norm=True,
        qk_norm="rmsnorm",
        qk_norm_position="post_rope",
    )
    config.update(overrides)
    return config


def _neox_args(**overrides):
    return NeoXArgs(**_neox_config(**overrides))


def test_neox_args_defaults_to_pre_rope_and_accepts_post_rope():
    config = _neox_config()
    del config["qk_norm_position"]
    assert NeoXArgs(**config).qk_norm_position == "pre_rope"
    assert _neox_args().qk_norm_position == "post_rope"


def test_neox_args_rejects_post_rope_across_heads():
    with pytest.raises(ValueError, match="qk_norm_type='per_head'"):
        _neox_args(qk_norm_type="across_heads", qk_norm_separate=True)


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


@pytest.fixture
def cpu_model_parallel(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so the CPU test needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)


def _make_attention(use_cache=False, **overrides):
    torch.manual_seed(0)
    args = _neox_args(**overrides)
    attention = ParallelSelfAttention(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_normal_,
        output_layer_init_method=torch.nn.init.xavier_normal_,
        layer_number=0,
        rotary=args.pos_emb == "rotary",
        use_cache=use_cache,
    )
    attention.eval()
    return attention


def _causal_mask(seq_length):
    mask = torch.ones(seq_length, seq_length, dtype=torch.bool).triu(1)
    return mask.view(1, 1, seq_length, seq_length)


def _capture_attention_inputs(monkeypatch, attention):
    captured = {}
    original = attention.attention

    def capture(query_layer, key_layer, value_layer, *args):
        captured["query"], captured["key"] = query_layer, key_layer
        return original(query_layer, key_layer, value_layer, *args)

    monkeypatch.setattr(attention, "attention", capture)
    return captured


def _scaled_rotary(monkeypatch, factor):
    """Wrap NeoX RoPE with a rescale so RoPE no longer preserves Q/K norms."""
    rotary = transformer.apply_rotary_pos_emb

    def scaled(q, k, cos, sin, offset=0):
        q, k = rotary(q, k, cos, sin, offset=offset)
        return q * factor, k * factor

    monkeypatch.setattr(transformer, "apply_rotary_pos_emb", scaled)


def _llama4_attention(attention, hidden_states, scale):
    """Llama 4 attention with NeoX's half-split RoPE layout: QKV, RoPE, QK RMSNorm
    on each head (times `scale`), causal softmax attention, output projection."""
    s, b, _ = hidden_states.shape
    q, k, v = (hidden_states @ attention.query_key_value.weight.t()).split(
        [NUM_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM], -1
    )
    q = q.view(s, b, NUM_HEADS, HEAD_DIM)
    k = k.view(s, b, NUM_KV_HEADS, HEAD_DIM)
    v = v.view(s, b, NUM_KV_HEADS, HEAD_DIM)

    inv_freq = 1.0 / (10000 ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
    angles = torch.outer(torch.arange(s).float(), inv_freq)
    angles = torch.cat((angles, angles), -1)[:, None, None, :]

    def rope(x):
        x1, x2 = x.chunk(2, dim=-1)
        return x * angles.cos() + torch.cat((-x2, x1), -1) * angles.sin()

    q = llama4_rmsnorm(rope(q), SCOUT_EPS) * scale
    k = llama4_rmsnorm(rope(k), SCOUT_EPS) * scale

    # [s, b, n, d] -> [b, n, s, d]; each KV head serves a contiguous Q group.
    q = q.permute(1, 2, 0, 3)
    k = k.permute(1, 2, 0, 3).repeat_interleave(NUM_HEADS // NUM_KV_HEADS, dim=1)
    v = v.permute(1, 2, 0, 3).repeat_interleave(NUM_HEADS // NUM_KV_HEADS, dim=1)
    context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    context = context.permute(2, 0, 1, 3).reshape(s, b, HIDDEN_SIZE)
    return context @ attention.dense.weight.t()


@pytest.mark.parametrize("learned_scale", [False, True])
@torch.no_grad()
def test_post_rope_qk_norm_matches_llama4_reference(cpu_model_parallel, learned_scale):
    # At its initial all-ones scale, NeoX's RMSNorm computes Meta's weightless
    # QK norm exactly. A learned scale does not commute with RoPE, so it also
    # pins the norm after RoPE.
    attention = _make_attention()
    scale = attention.q_layernorm.scale
    assert attention.k_layernorm is attention.q_layernorm
    if learned_scale:
        scale.copy_(torch.linspace(0.5, 2.0, HEAD_DIM))
    hidden_states = torch.randn(SEQ_LENGTH, 2, HIDDEN_SIZE) * 3.0

    output, bias = attention(hidden_states, _causal_mask(SEQ_LENGTH))

    assert bias is None
    torch.testing.assert_close(
        output,
        _llama4_attention(attention, hidden_states, scale),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("num_kv_heads", [NUM_KV_HEADS, NUM_HEADS])
@torch.no_grad()
def test_post_rope_qk_norm_runs_after_rope(
    cpu_model_parallel, monkeypatch, num_kv_heads
):
    # RoPE scaled by 3 makes the placement observable: normalized after RoPE,
    # the Q/K that reach attention have unit RMS on every head.
    _scaled_rotary(monkeypatch, 3.0)
    attention = _make_attention(num_kv_heads=num_kv_heads)
    captured = _capture_attention_inputs(monkeypatch, attention)

    attention(torch.randn(SEQ_LENGTH, 2, HIDDEN_SIZE), _causal_mask(SEQ_LENGTH))

    assert captured["query"].shape[-2] == NUM_HEADS
    for name in ("query", "key"):
        assert_head_rms(captured[name])


@torch.no_grad()
def test_pre_rope_qk_norm_is_unchanged(cpu_model_parallel, monkeypatch):
    _scaled_rotary(monkeypatch, 3.0)
    attention = _make_attention(qk_norm_position="pre_rope")
    captured = _capture_attention_inputs(monkeypatch, attention)

    attention(torch.randn(SEQ_LENGTH, 2, HIDDEN_SIZE), _causal_mask(SEQ_LENGTH))

    for name in ("query", "key"):
        assert_head_rms(captured[name], expected=3.0)


@torch.no_grad()
def test_post_rope_qk_norm_with_partial_rotary_normalizes_full_head(
    cpu_model_parallel, monkeypatch
):
    _scaled_rotary(monkeypatch, 3.0)
    attention = _make_attention(rotary_pct=0.5)
    captured = _capture_attention_inputs(monkeypatch, attention)

    attention(torch.randn(SEQ_LENGTH, 1, HIDDEN_SIZE), _causal_mask(SEQ_LENGTH))

    for name in ("query", "key"):
        assert captured[name].shape[-1] == HEAD_DIM
        assert_head_rms(captured[name])


@torch.no_grad()
def test_post_rope_qk_norm_preserves_input_dtype(cpu_model_parallel, monkeypatch):
    attention = _make_attention(precision="bfloat16")
    captured = _capture_attention_inputs(monkeypatch, attention)

    attention(
        torch.randn(SEQ_LENGTH, 1, HIDDEN_SIZE, dtype=torch.bfloat16),
        _causal_mask(SEQ_LENGTH),
    )

    for name in ("query", "key"):
        assert captured[name].dtype == torch.bfloat16
        rms = head_rms(captured[name])
        torch.testing.assert_close(rms, torch.ones_like(rms), rtol=0, atol=1e-2)


@torch.no_grad()
def test_post_rope_qk_norm_kv_cache_matches_full_sequence(cpu_model_parallel):
    attention = _make_attention(use_cache=True)
    hidden_states = torch.randn(SEQ_LENGTH, 1, HIDDEN_SIZE)
    mask = _causal_mask(SEQ_LENGTH)

    full_output, present = attention(hidden_states, mask)[0]
    _, prefix_present = attention(hidden_states[:-1], mask[..., :-1, :-1])[0]
    last_output, last_present = attention(
        hidden_states[-1:], mask[..., -1:, :], layer_past=prefix_present
    )[0]

    torch.testing.assert_close(last_output, full_output[-1:])
    torch.testing.assert_close(last_present, present)
    # Cached keys are post-RoPE and normalized once.
    assert_head_rms(present[0])


def test_post_rope_qk_norm_backward(cpu_model_parallel):
    attention = _make_attention()
    hidden_states = torch.randn(SEQ_LENGTH, 2, HIDDEN_SIZE, requires_grad=True)

    output, _ = attention(hidden_states, _causal_mask(SEQ_LENGTH))
    output.square().sum().backward()

    assert torch.isfinite(hidden_states.grad).all()
    assert hidden_states.grad.abs().sum() > 0
    assert torch.isfinite(attention.query_key_value.weight.grad).all()
    assert attention.q_layernorm.scale.grad.abs().sum() > 0
