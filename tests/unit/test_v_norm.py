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
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

import megatron.model.transformer as transformer
from megatron import mpu
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.norms import NonParametricRMSNorm, RMSNorm, ScaleNorm, get_norm
from megatron.model.transformer import (
    ParallelSelfAttention,
    _apply_norms_across_tp,
    _configure_attn_norm_tp_grads,
)
from megatron.model.utils import mark_norms_for_sequence_parallel_grad_sync
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import _validate_v_norm_args
from tests.unit.test_qk_layernorm import (
    _assert_norm_parameter_grads_match_full_projection,
    _make_norm_with_matching_shard,
    _spawn_two_ranks,
    _tp_rank,
    assert_close,
)

pytestmark = pytest.mark.cpu

SEQ_LENGTH = 6
HIDDEN_SIZE = 32
NUM_HEADS = 4
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


def validate_v_args(**overrides):
    args = {
        "use_v_norm": True,
        "v_norm": None,
        "v_norm_type": "per_head",
        "v_norm_across_tp": False,
        "norm": "rmsnorm",
        "layernorm_fusion": False,
        "rmsnorm_fusion": False,
    }
    args.update(overrides)
    _validate_v_norm_args(**args)


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_v_norm": False},
        {},
        {"v_norm": "non_parametric_rmsnorm"},
        {"v_norm": "layernorm", "v_norm_type": "across_heads"},
        {"v_norm_type": "across_heads", "v_norm_across_tp": True},
        # The fused kernel only matters if V uses it.
        {
            "v_norm": "non_parametric_rmsnorm",
            "v_norm_type": "across_heads",
            "v_norm_across_tp": True,
            "rmsnorm_fusion": True,
        },
        # An explicit native V norm allows a TE model norm with cross-TP stats.
        {
            "norm": "te_rmsnorm",
            "v_norm": "rmsnorm",
            "v_norm_type": "across_heads",
            "v_norm_across_tp": True,
        },
    ],
)
def test_v_norm_validation_accepts(overrides):
    validate_v_args(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        {"v_norm": "rmsnorm"},
        {"v_norm_type": "across_heads"},
        {"v_norm_type": "across_heads", "v_norm_across_tp": True},
    ],
)
def test_v_norm_options_require_v_norm_to_be_enabled(overrides):
    with pytest.raises(ValueError, match="use_v_norm=True"):
        validate_v_args(use_v_norm=False, **overrides)


def test_v_norm_across_tp_requires_across_heads():
    with pytest.raises(ValueError, match="v_norm_type='across_heads'"):
        validate_v_args(v_norm_type="per_head", v_norm_across_tp=True)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"norm": "te_rmsnorm"}, "Transformer Engine"),
        ({"v_norm": "te_layernorm"}, "Transformer Engine"),
        ({"rmsnorm_fusion": True}, "rmsnorm_fusion=True"),
        ({"v_norm": "layernorm", "layernorm_fusion": True}, "layernorm_fusion=True"),
    ],
)
def test_v_norm_across_tp_rejects_internal_statistics_kernels(overrides, message):
    with pytest.raises(ValueError, match=message) as exc_info:
        validate_v_args(v_norm_type="across_heads", v_norm_across_tp=True, **overrides)
    assert "v_norm_across_tp" in str(exc_info.value)


def test_v_norm_rejects_transformer_engine_attention():
    with pytest.raises(ValueError, match="te_mha"):
        validate_v_args(te_mha=True)
    validate_v_args(use_v_norm=False, te_mha=True)


def test_v_norm_validation_rejects_unknown_type():
    with pytest.raises(ValueError, match="Invalid v_norm_type"):
        validate_v_args(v_norm_type="unknown")


def _neox_args(**overrides):
    args = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_HEADS,
        seq_length=SEQ_LENGTH,
        max_position_embeddings=SEQ_LENGTH,
        pos_emb="rotary",
        norm="rmsnorm",
        attention_dropout=0.0,
    )
    args.update(overrides)
    return NeoXArgs(**args)


def test_neox_args_validate_v_norm_options():
    # The Gemma 4 settings from the issue, next to a learned QK-norm.
    args = _neox_args(
        use_qk_norm=True,
        use_v_norm=True,
        v_norm="non_parametric_rmsnorm",
        v_norm_type="per_head",
    )
    assert args.v_norm == "non_parametric_rmsnorm"

    with pytest.raises(ValueError, match="use_v_norm=True"):
        _neox_args(v_norm="rmsnorm")
    with pytest.raises(ValueError, match="te_mha"):
        _neox_args(use_v_norm=True, te_mha=True)


def test_non_parametric_rmsnorm_is_accepted_wherever_a_norm_type_is():
    args = _neox_args(
        norm="non_parametric_rmsnorm",
        use_qk_norm=True,
        qk_norm="non_parametric_rmsnorm",
    )
    assert args.norm == args.qk_norm == "non_parametric_rmsnorm"


@pytest.fixture
def checkpoint_model(monkeypatch):
    """Keep DeepSpeed client state in memory while exercising NeoX's save/load paths."""
    model = Mock()

    def save(path, tag, client_state):
        model.load_checkpoint.return_value = (tag, client_state)

    model.save_checkpoint.side_effect = save
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)
    return model


@pytest.mark.parametrize("name", ["qk_norm", "v_norm"])
def test_checkpoint_checks_effective_attention_norm(name, checkpoint_model):
    enabled = f"use_{name}"
    layout = f"{name}_type"
    settings = {enabled: True, "norm": "non_parametric_rmsnorm"}
    saved = _neox_args(**settings, no_save_rng=True)
    save_ds_checkpoint(1, checkpoint_model, saved)

    def resume(overrides):
        requested = _neox_args(**{**settings, **overrides}, no_load_rng=True)
        return load_checkpoint(requested, checkpoint_model, None, None)

    assert resume({name: saved.norm}) == 1  # Explicit and inherited are equivalent.
    if name == "qk_norm":
        assert resume({"qk_norm_separate": True}) == 1  # No weights to share.
    for change in (
        {enabled: False},
        {name: "non_parametric_layernorm"},
        {layout: "across_heads"},
        {"rms_norm_epsilon": 0.01},
    ):
        with pytest.raises(ValueError, match=name):
            resume(change)

    across_heads = {layout: "across_heads"}
    save_ds_checkpoint(
        1, checkpoint_model, _neox_args(**settings, **across_heads, no_save_rng=True)
    )
    with pytest.raises(ValueError, match=name):
        resume({**across_heads, f"{name}_across_tp": True})

    save_ds_checkpoint(1, checkpoint_model, _neox_args(no_save_rng=True))
    with pytest.raises(ValueError, match=name):
        resume({})

    _, state = checkpoint_model.load_checkpoint.return_value
    del state["attention_norms"]  # Legacy checkpoints predate this metadata.
    assert resume({}) == 1


def test_checkpoint_checks_learned_qk_norm_sharing(checkpoint_model):
    save_ds_checkpoint(
        1, checkpoint_model, _neox_args(use_qk_norm=True, no_save_rng=True)
    )
    requested = _neox_args(use_qk_norm=True, qk_norm_separate=True, no_load_rng=True)
    with pytest.raises(ValueError, match="qk_norm.*separate"):
        load_checkpoint(requested, checkpoint_model, None, None)


@pytest.mark.parametrize(("saved_groups", "other_groups"), [(1, 4), (4, 1)])
def test_checkpoint_checks_rmsnorm_num_groups(
    checkpoint_model, saved_groups, other_groups
):
    args = _neox_args(
        rmsnorm_num_groups=saved_groups, no_save_rng=True, no_load_rng=True
    )
    save_ds_checkpoint(1, checkpoint_model, args)
    _, state = checkpoint_model.load_checkpoint.return_value
    assert state["args"]["rmsnorm_num_groups"] == saved_groups
    assert load_checkpoint(args, checkpoint_model, None, None) == 1

    requested = _neox_args(rmsnorm_num_groups=other_groups, no_load_rng=True)
    with pytest.raises(AssertionError, match="rmsnorm_num_groups"):
        load_checkpoint(requested, checkpoint_model, None, None)

    del state["args"]["rmsnorm_num_groups"]  # Legacy checkpoints omit the group count.
    assert load_checkpoint(args, checkpoint_model, None, None) == 1


# ---------------------------------------------------------------------------
# Non-parametric RMSNorm
# ---------------------------------------------------------------------------


def test_non_parametric_rmsnorm_has_no_weight_and_keeps_dtype():
    norm = NonParametricRMSNorm([4], eps=1.0e-6)
    assert list(norm.parameters()) == []
    x = torch.tensor([[1.0, -2.0, 3.0, 4.0], [0.5, 0.5, -0.5, 0.5]])
    expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1.0e-6)
    assert_close(norm(x), expected)
    assert norm(x.bfloat16()).dtype == torch.bfloat16


def test_get_norm_builds_non_parametric_rmsnorm():
    neox_args = SimpleNamespace(
        norm="rmsnorm", rms_norm_epsilon=1.0e-6, rmsnorm_fusion=True
    )
    # The fused kernel has no weight-free variant, so V/QK norms use the native one.
    norm, eps = get_norm(neox_args, norm_type="non_parametric_rmsnorm")
    assert norm is NonParametricRMSNorm
    assert eps == neox_args.rms_norm_epsilon

    neox_args.norm = "non_parametric_rmsnorm"
    with pytest.raises(ValueError, match="rmsnorm_fusion"):
        get_norm(neox_args)


# ---------------------------------------------------------------------------
# ParallelSelfAttention
# ---------------------------------------------------------------------------


def _make_attention(monkeypatch, use_cache=False, **overrides):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so the CPU test needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    args = _neox_args(**overrides)
    torch.manual_seed(1234)
    attention = ParallelSelfAttention(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
        rotary=True,
        use_cache=use_cache,
    )
    with torch.no_grad():
        attention.query_key_value.bias.normal_()
        # Non-trivial learned V-norm weights, so a missed weight is caught.
        for parameter in getattr(
            attention, "v_layernorm", torch.nn.Module()
        ).parameters():
            parameter.copy_(torch.linspace(0.5, 1.5, parameter.numel()))
    return attention.eval()


def _causal_mask(length):
    return torch.ones(length, length, dtype=torch.bool).triu(1)


def _run_and_capture_values(attention, hidden_states, mask, layer_past=None):
    """Run the layer and return its output and the V tensor given to attention."""
    seen = []
    original = attention.attention

    def capture(query, key, value, past, attention_mask):
        seen.append(value)
        return original(query, key, value, past, attention_mask)

    attention.attention = capture
    try:
        output, _ = attention(hidden_states, mask, layer_past=layer_past)
    finally:
        del attention.attention
    return output, seen[0]


def _reference_v_norm(raw_values, attention):
    """V-norm written out with torch ops, from the module's own parameters."""
    norm = attention.v_layernorm
    shape = raw_values.shape
    x = raw_values.float()
    if attention.v_norm_type == "across_heads":
        x = x.reshape(*shape[:-2], -1)
    if attention.v_norm_name in ("rmsnorm", "non_parametric_rmsnorm"):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.eps)
        if hasattr(norm, "scale"):
            x = x * norm.scale
    else:
        x = F.layer_norm(x, x.shape[-1:], norm.weight, norm.bias, norm.eps)
    return x.view(shape)


V_NORM_CONFIGS = {
    # Gemma 4: weight-free RMSNorm over each head.
    "gemma4": dict(v_norm="non_parametric_rmsnorm", v_norm_type="per_head"),
    # Learned per-head LayerNorm, from the issue.
    "layernorm-per-head": dict(v_norm="layernorm"),
    # Learned RMSNorm over all of the rank's KV heads, inherited from `norm`.
    "rmsnorm-across-heads": dict(v_norm_type="across_heads"),
}


@pytest.mark.parametrize("num_kv_heads", [None, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("config", V_NORM_CONFIGS.values(), ids=V_NORM_CONFIGS.keys())
@torch.no_grad()
def test_v_norm_normalizes_projected_values(monkeypatch, config, num_kv_heads):
    plain = _make_attention(monkeypatch, num_kv_heads=num_kv_heads)
    attention = _make_attention(
        monkeypatch, num_kv_heads=num_kv_heads, use_v_norm=True, **config
    )
    # Same projection weights; only the V-norm differs.
    missing, unexpected = attention.load_state_dict(plain.state_dict(), strict=False)
    assert all(key.startswith("v_layernorm.") for key in missing)
    assert not unexpected

    hidden_states = torch.randn(SEQ_LENGTH, 2, HIDDEN_SIZE)
    mask = _causal_mask(SEQ_LENGTH)
    plain_output, raw_values = _run_and_capture_values(plain, hidden_states, mask)
    output, values = _run_and_capture_values(attention, hidden_states, mask)

    # K/V heads are repeated for GQA before attention; V-norm runs before that.
    groups = NUM_HEADS // (num_kv_heads or NUM_HEADS)
    expected = _reference_v_norm(raw_values[:, :, ::groups], attention)
    assert_close(values, expected.repeat_interleave(groups, dim=2))
    assert not torch.allclose(output, plain_output)


@pytest.mark.parametrize(
    ("config", "num_kv_heads", "shape"),
    [
        (V_NORM_CONFIGS["gemma4"], 2, None),
        (V_NORM_CONFIGS["layernorm-per-head"], 2, [HEAD_DIM]),
        (V_NORM_CONFIGS["rmsnorm-across-heads"], 2, [2 * HEAD_DIM]),
        (V_NORM_CONFIGS["rmsnorm-across-heads"], None, [NUM_HEADS * HEAD_DIM]),
    ],
)
def test_v_norm_parameter_shapes(monkeypatch, config, num_kv_heads, shape):
    attention = _make_attention(
        monkeypatch, num_kv_heads=num_kv_heads, use_v_norm=True, **config
    )
    weights = {
        name: list(parameter.shape)
        for name, parameter in attention.named_parameters()
        if name.startswith("v_layernorm.")
    }
    if shape is None:
        assert weights == {}
    else:
        assert weights and all(value == shape for value in weights.values())


def test_v_norm_inherits_model_norm_and_is_absent_when_disabled(monkeypatch):
    attention = _make_attention(monkeypatch, use_v_norm=True)
    assert attention.v_norm_name == "rmsnorm"
    assert isinstance(attention.v_layernorm, RMSNorm)

    attention = _make_attention(monkeypatch)
    assert not hasattr(attention, "v_layernorm")
    assert not any("v_layernorm" in key for key in attention.state_dict())


@pytest.mark.parametrize("num_kv_heads", [None, 2], ids=["mha", "gqa"])
@torch.no_grad()
def test_v_norm_cached_decoding_matches_full_forward(monkeypatch, num_kv_heads):
    # A learned LayerNorm is not idempotent, so normalizing cached values a
    # second time would also be caught.
    attention = _make_attention(
        monkeypatch,
        use_cache=True,
        num_kv_heads=num_kv_heads,
        use_v_norm=True,
        v_norm="layernorm",
    )
    hidden_states = torch.randn(SEQ_LENGTH, 1, HIDDEN_SIZE)
    mask = _causal_mask(SEQ_LENGTH)

    (full_output, full_present), values = _run_and_capture_values(
        attention, hidden_states, mask
    )
    # The cache holds the normalized values.
    assert_close(full_present[1], values)

    prefix = SEQ_LENGTH - 2
    (output, present), _ = _run_and_capture_values(
        attention, hidden_states[:prefix], mask[:prefix, :prefix]
    )
    outputs = [output]
    for position in range(prefix, SEQ_LENGTH):
        (output, present), _ = _run_and_capture_values(
            attention,
            hidden_states[position : position + 1],
            mask[position : position + 1, : position + 1],
            layer_past=present,
        )
        outputs.append(output)

    assert_close(torch.cat(outputs), full_output)
    assert_close(present, full_present)


# ---------------------------------------------------------------------------
# Tensor parallelism
# ---------------------------------------------------------------------------


def _make_v_norm(norm_type, size):
    norm_class = {
        "rmsnorm": RMSNorm,
        "layernorm": torch.nn.LayerNorm,
        "scalenorm": ScaleNorm,
    }[norm_type]
    return norm_class([size], eps=1.0e-6)


@pytest.mark.parametrize(
    ("v_norm_type", "norm_type", "across_tp", "world_size", "hooked", "sliced"),
    [
        ("per_head", "rmsnorm", False, 2, True, False),
        ("per_head", "layernorm", False, 2, True, False),
        ("across_heads", "rmsnorm", False, 2, False, True),
        ("across_heads", "layernorm", True, 2, False, True),
        ("across_heads", "scalenorm", True, 2, False, False),
        ("per_head", "rmsnorm", False, 1, False, False),
    ],
)
def test_v_norm_tp_grad_handling(
    v_norm_type, norm_type, across_tp, world_size, hooked, sliced
):
    norm = _make_v_norm(norm_type, 4)
    # What model construction does, with sequence parallelism enabled.
    _configure_attn_norm_tp_grads(
        (norm,), v_norm_type, norm_type, across_tp, world_size
    )
    mark_norms_for_sequence_parallel_grad_sync(
        norm, SimpleNamespace(sequence_parallel=True)
    )
    for parameter in norm.parameters():
        assert len(parameter._backward_hooks or {}) == int(hooked)
        assert getattr(parameter, "model_parallel", False) == sliced


def test_tp_grad_handling_handles_a_repeated_norm_once():
    norm = _make_v_norm("rmsnorm", 4)
    _configure_attn_norm_tp_grads((norm, norm), "per_head", "rmsnorm", False, 2)
    assert len(norm.scale._backward_hooks) == 1


@pytest.mark.parametrize(
    ("norm", "scale"),
    [
        (NonParametricRMSNorm([2], eps=0.0), torch.ones(2)),
        (RMSNorm([2], eps=0.0), torch.tensor([2.0, 3.0])),
    ],
    ids=["non_parametric_rmsnorm", "rmsnorm"],
)
def test_v_rmsnorm_across_tp_reduces_one_statistic(monkeypatch, norm, scale):
    value = torch.tensor([[[1.0, 2.0]]])
    if isinstance(norm, RMSNorm):
        with torch.no_grad():
            norm.scale.copy_(scale)
    calls = []

    def fake_all_reduce(packed_stats, op, group):
        calls.append(packed_stats.clone())
        return packed_stats + torch.tensor([[[25.0]]])

    monkeypatch.setattr(transformer, "differentiable_all_reduce", fake_all_reduce)

    (normalized,) = _apply_norms_across_tp(
        (value,),
        (norm,),
        norm_type="rmsnorm",
        model_parallel_world_size=2,
        model_parallel_group=object(),
    )

    assert len(calls) == 1
    assert_close(calls[0], torch.tensor([[[5.0]]]))
    assert_close(normalized, value * torch.rsqrt(torch.tensor(30.0 / 4.0)) * scale)


def _run_distributed_v_norm_test(rank, world_size, store_path):
    with _tp_rank(rank, world_size, store_path) as device:
        # [sq, b, N_kv * H], split across the two ranks by heads.
        full_value_data = torch.tensor(
            [[[1.0, 2.0, 4.0, 8.0]], [[-3.0, 0.5, 2.0, -1.0]]], device=device
        )
        full_coefficients = torch.tensor(
            [[[0.5, -1.0, 1.5, -0.25]], [[0.75, -1.25, 2.0, 0.1]]], device=device
        )

        for norm_type in (
            "rmsnorm",
            "non_parametric_rmsnorm",
            "layernorm",
            "non_parametric_layernorm",
            "scalenorm",
        ):
            local_value = (
                full_value_data.chunk(world_size, dim=-1)[rank]
                .clone()
                .requires_grad_(True)
            )
            full_value = full_value_data.clone().requires_grad_(True)
            local_norm, full_norm = _make_norm_with_matching_shard(
                norm_type, local_value.size(-1), rank, device
            )
            _configure_attn_norm_tp_grads(
                (local_norm,), "across_heads", norm_type, True, world_size
            )

            (local_output,) = _apply_norms_across_tp(
                (local_value,),
                (local_norm,),
                norm_type=norm_type,
                model_parallel_world_size=world_size,
                model_parallel_group=mpu.get_model_parallel_group(),
            )
            full_output = full_norm(full_value)
            assert_close(
                local_output,
                full_output.chunk(world_size, dim=-1)[rank],
                rtol=1.0e-5,
                atol=1.0e-6,
            )

            local_loss = (
                local_output * full_coefficients.chunk(world_size, dim=-1)[rank]
            ).sum()
            full_loss = (full_output * full_coefficients).sum()
            local_loss.backward()
            full_loss.backward()

            assert_close(
                local_value.grad,
                full_value.grad.chunk(world_size, dim=-1)[rank],
                rtol=1.0e-5,
                atol=1.0e-6,
            )
            _assert_norm_parameter_grads_match_full_projection(
                norm_type, local_norm, full_norm, rank
            )


def test_v_norm_across_tp_matches_full_projection_forward_and_backward(tmp_path):
    _spawn_two_ranks(_run_distributed_v_norm_test, tmp_path)


# ---------------------------------------------------------------------------
# HF export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("architecture", ["neox", "llama", "mistral"])
def test_hf_export_rejects_v_norm(architecture):
    from tools.ckpts import convert_neox_to_hf

    config = {"use-v-norm": True}
    if architecture == "mistral":
        config["use-bias-in-attn-linear"] = "none"
    with pytest.raises(NotImplementedError, match="use_v_norm"):
        convert_neox_to_hf.create_config(config, architecture=architecture)
