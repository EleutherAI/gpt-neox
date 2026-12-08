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

import copy
import faulthandler
from contextlib import contextmanager, nullcontext
from datetime import timedelta
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

import megatron.model.transformer as transformer
from megatron import mpu
from megatron.checkpointing import check_checkpoint_args, save_ds_checkpoint
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.norms import NonParametricLayernorm, RMSNorm, ScaleNorm, get_norm
from megatron.model.utils import mark_norms_for_sequence_parallel_grad_sync
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import _validate_qk_norm_args
from megatron.model.transformer import (
    ParallelSelfAttention,
    _apply_qk_norm_across_tp,
    _configure_qk_norm_tp_grads,
)

pytestmark = pytest.mark.cpu

_TP_GROUP_TIMEOUT = timedelta(seconds=60)
_TP_TEST_TIMEOUT_SECONDS = 120


def assert_close(actual, expected, rtol=1.3e-6, atol=1.0e-5):
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, rtol=rtol, atol=atol), (actual, expected)


def validate_qk_args(**overrides):
    args = {
        "use_qk_norm": True,
        "qk_norm": None,
        "qk_norm_type": "across_heads",
        "qk_norm_separate": False,
        "qk_norm_across_tp": False,
        "norm": "rmsnorm",
        "layernorm_fusion": False,
        "rmsnorm_fusion": False,
        "hidden_size": 256,
        "num_attention_heads": 4,
        "num_kv_heads": None,
        "model_parallel_size": 2,
    }
    args.update(overrides)
    _validate_qk_norm_args(**args)


@pytest.mark.parametrize(
    ("num_kv_heads", "qk_norm_separate"),
    [(None, False), (4, True), (2, True)],
)
def test_qk_norm_sharing_accepts_compatible_configuration(
    num_kv_heads, qk_norm_separate
):
    validate_qk_args(
        num_kv_heads=num_kv_heads,
        qk_norm_separate=qk_norm_separate,
    )


def test_qk_norm_sharing_rejects_different_sizes():
    with pytest.raises(ValueError) as exc_info:
        validate_qk_args(num_kv_heads=2, qk_norm_separate=False)

    message = str(exc_info.value)
    assert "normalized sizes differ (query=128, key=64)" in message
    assert "qk_norm_separate=True" in message
    assert "qk_norm_type='per_head'" in message
    assert "num_kv_heads" in message


def test_qk_norm_across_tp_validation_accepts_opt_in():
    validate_qk_args(qk_norm_across_tp=True)
    validate_qk_args(
        use_qk_norm=False,
        qk_norm_type="per_head",
        qk_norm_across_tp=False,
    )


@pytest.mark.parametrize(
    ("use_qk_norm", "qk_norm_type", "message"),
    [
        (False, "across_heads", "use_qk_norm=True"),
        (True, "per_head", "qk_norm_type='across_heads'"),
    ],
)
def test_qk_norm_across_tp_validation_rejects_incompatible_options(
    use_qk_norm, qk_norm_type, message
):
    with pytest.raises(ValueError, match=message):
        validate_qk_args(
            use_qk_norm=use_qk_norm,
            qk_norm_type=qk_norm_type,
            qk_norm_across_tp=True,
        )


def test_qk_norm_validation_rejects_unknown_type():
    with pytest.raises(ValueError, match="Invalid qk_norm_type"):
        validate_qk_args(qk_norm_type="unknown")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"norm": "te_rmsnorm"}, "Transformer Engine"),
        ({"qk_norm": "te_layernorm"}, "Transformer Engine"),
        ({"norm": "rmsnorm", "rmsnorm_fusion": True}, "rmsnorm_fusion=True"),
        (
            {"qk_norm": "layernorm", "layernorm_fusion": True},
            "layernorm_fusion=True",
        ),
    ],
)
def test_qk_norm_across_tp_rejects_internal_statistics_kernels(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_qk_args(qk_norm_across_tp=True, **overrides)


def test_explicit_qk_norm_allows_te_model_norm_with_cross_tp_stats():
    validate_qk_args(
        norm="te_rmsnorm",
        qk_norm="rmsnorm",
        qk_norm_across_tp=True,
    )


def test_get_norm_allows_qk_norm_to_override_model_norm():
    neox_args = SimpleNamespace(
        norm="rmsnorm",
        layernorm_epsilon=1.0e-5,
        layernorm_fusion=False,
        use_bias_in_norms=True,
    )

    norm, eps = get_norm(neox_args, norm_type="layernorm")

    assert norm is torch.nn.LayerNorm
    assert eps == neox_args.layernorm_epsilon


@pytest.mark.parametrize(
    "overrides",
    [
        {"qk_norm": "rmsnorm"},
        {"qk_norm_separate": True},
    ],
)
def test_qk_norm_options_require_qk_norm_to_be_enabled(overrides):
    with pytest.raises(ValueError, match="use_qk_norm=True"):
        validate_qk_args(use_qk_norm=False, **overrides)


def test_qk_norm_rejects_transformer_engine_attention():
    with pytest.raises(ValueError, match="te_mha"):
        validate_qk_args(te_mha=True)
    validate_qk_args(use_qk_norm=False, te_mha=True)


def test_renamed_use_qk_layernorm_is_rejected():
    with pytest.raises(ValueError, match="renamed to `use_qk_norm`"):
        NeoXArgs.from_dict({"use_qk_layernorm": True})


def test_post_rope_qk_norm_validation_accepts_per_head_settings():
    for overrides in (
        {},
        {"num_kv_heads": 2},
        {"num_kv_heads": 2, "qk_norm_separate": True},
        {"rmsnorm_fusion": True},
        {"qk_norm": "layernorm"},
    ):
        validate_qk_args(
            qk_norm_type="per_head", qk_norm_position="post_rope", **overrides
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"use_qk_norm": False, "qk_norm_type": "per_head"}, "use_qk_norm=True"),
        ({"qk_norm_type": "across_heads"}, "qk_norm_type='per_head'"),
        (
            {"qk_norm_type": "per_head", "qk_norm_position": "after_attention"},
            "Invalid qk_norm_position",
        ),
    ],
)
def test_post_rope_qk_norm_validation_rejects_unsupported_settings(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_qk_args(**{"qk_norm_position": "post_rope", **overrides})


def _make_norm(norm_type, size, device="cpu"):
    norm_class = {
        "rmsnorm": RMSNorm,
        "layernorm": torch.nn.LayerNorm,
        "scalenorm": ScaleNorm,
    }[norm_type]
    norm = norm_class([size], eps=1.0e-6).to(device)
    with torch.no_grad():
        for parameter in norm.parameters():
            parameter.copy_(torch.linspace(0.75, 1.25, parameter.numel()))
    return norm


def _mark_tp_grads(q_norm, k_norm, qk_norm_type, norm_type, across_tp, world_size=2):
    # What model construction does, with sequence parallelism enabled.
    _configure_qk_norm_tp_grads(
        q_norm, k_norm, qk_norm_type, norm_type, across_tp, world_size
    )
    mark_norms_for_sequence_parallel_grad_sync(
        torch.nn.ModuleList([q_norm, k_norm]), SimpleNamespace(sequence_parallel=True)
    )


@pytest.mark.parametrize(
    ("qk_norm_type", "norm_type", "across_tp", "world_size", "hooked", "sliced"),
    [
        ("per_head", "rmsnorm", False, 2, True, False),
        ("across_heads", "rmsnorm", False, 2, False, True),
        ("across_heads", "rmsnorm", True, 2, False, True),
        ("across_heads", "scalenorm", True, 2, False, False),
        ("per_head", "rmsnorm", False, 1, False, False),
    ],
)
def test_qk_norm_tp_grad_handling(
    qk_norm_type, norm_type, across_tp, world_size, hooked, sliced
):
    norm = _make_norm(norm_type, 4)
    _mark_tp_grads(norm, norm, qk_norm_type, norm_type, across_tp, world_size)
    for parameter in norm.parameters():
        assert bool(parameter._backward_hooks) == hooked
        assert getattr(parameter, "model_parallel", False) == sliced


def test_qk_rmsnorm_across_tp_packs_stats_into_one_collective(monkeypatch):
    query = torch.tensor([[[1.0, 2.0]]])
    key = torch.tensor([[[2.0]]])
    q_norm = RMSNorm([2], eps=0.0)
    k_norm = RMSNorm([1], eps=0.0)
    with torch.no_grad():
        q_norm.scale.copy_(torch.tensor([2.0, 3.0]))
        k_norm.scale.copy_(torch.tensor([4.0]))
    model_parallel_group = object()
    calls = []

    def fake_all_reduce(packed_stats, op, group):
        calls.append((packed_stats.clone(), op, group))
        other_rank_stats = torch.tensor([[[25.0, 16.0]]])
        return packed_stats + other_rank_stats

    monkeypatch.setattr(transformer, "differentiable_all_reduce", fake_all_reduce)

    normalized_query, normalized_key = _apply_qk_norm_across_tp(
        query,
        key,
        q_norm,
        k_norm,
        norm_type="rmsnorm",
        model_parallel_world_size=2,
        model_parallel_group=model_parallel_group,
    )

    assert len(calls) == 1
    assert_close(calls[0][0], torch.tensor([[[5.0, 4.0]]]))
    assert calls[0][1] == torch.distributed.ReduceOp.SUM
    assert calls[0][2] is model_parallel_group
    assert_close(
        normalized_query,
        query * torch.rsqrt(torch.tensor(30.0 / 4.0)) * q_norm.scale,
    )
    assert_close(
        normalized_key,
        key * torch.rsqrt(torch.tensor(20.0 / 2.0)) * k_norm.scale,
    )


def test_qk_norm_layernorm_across_tp_packs_stats_into_one_collective(monkeypatch):
    query = torch.tensor([[[1.0, 3.0]]])
    key = torch.tensor([[[2.0]]])
    q_norm = torch.nn.LayerNorm([2], eps=0.0)
    k_norm = torch.nn.LayerNorm([1], eps=0.0)
    with torch.no_grad():
        q_norm.weight.copy_(torch.tensor([2.0, 3.0]))
        q_norm.bias.copy_(torch.tensor([1.0, -1.0]))
        k_norm.weight.copy_(torch.tensor([4.0]))
        k_norm.bias.copy_(torch.tensor([2.0]))
    model_parallel_group = object()
    calls = []

    def fake_all_reduce(packed_stats, op, group):
        calls.append((packed_stats.clone(), op, group))
        other_rank_stats = torch.tensor([[[12.0, 74.0, 6.0, 36.0]]])
        return packed_stats + other_rank_stats

    monkeypatch.setattr(transformer, "differentiable_all_reduce", fake_all_reduce)

    normalized_query, normalized_key = _apply_qk_norm_across_tp(
        query,
        key,
        q_norm,
        k_norm,
        norm_type="layernorm",
        model_parallel_world_size=2,
        model_parallel_group=model_parallel_group,
    )

    assert len(calls) == 1
    assert_close(calls[0][0], torch.tensor([[[4.0, 10.0, 2.0, 4.0]]]))
    assert calls[0][1] == torch.distributed.ReduceOp.SUM
    assert calls[0][2] is model_parallel_group
    assert_close(
        normalized_query,
        (query - 4.0) * torch.rsqrt(torch.tensor(5.0)) * q_norm.weight + q_norm.bias,
    )
    assert_close(
        normalized_key,
        (key - 4.0) * torch.rsqrt(torch.tensor(4.0)) * k_norm.weight + k_norm.bias,
    )


def test_non_parametric_layernorm_across_tp_has_no_affine(monkeypatch):
    query = torch.tensor([[[1.0, 3.0]]])
    key = torch.tensor([[[2.0]]])
    q_norm = NonParametricLayernorm([2], eps=0.0)
    k_norm = NonParametricLayernorm([1], eps=0.0)

    def fake_all_reduce(packed_stats, op, group):
        return packed_stats + torch.tensor([[[12.0, 74.0, 6.0, 36.0]]])

    monkeypatch.setattr(transformer, "differentiable_all_reduce", fake_all_reduce)

    normalized_query, normalized_key = _apply_qk_norm_across_tp(
        query,
        key,
        q_norm,
        k_norm,
        norm_type="non_parametric_layernorm",
        model_parallel_world_size=2,
        model_parallel_group=object(),
    )

    assert_close(normalized_query, (query - 4.0) * torch.rsqrt(torch.tensor(5.0)))
    assert_close(normalized_key, (key - 4.0) * torch.rsqrt(torch.tensor(4.0)))


def test_qk_scalenorm_across_tp_packs_stats_into_one_collective(monkeypatch):
    query = torch.tensor([[[1.0, 2.0]]])
    key = torch.tensor([[[2.0]]])
    q_norm = ScaleNorm([2], eps=0.0)
    k_norm = ScaleNorm([1], eps=0.0)
    with torch.no_grad():
        q_norm.g.fill_(2.0)
        k_norm.g.fill_(4.0)
    calls = []

    def fake_all_reduce(packed_stats, op, group):
        calls.append(packed_stats.clone())
        return packed_stats + torch.tensor([[[25.0, 16.0]]])

    monkeypatch.setattr(transformer, "differentiable_all_reduce", fake_all_reduce)

    normalized_query, normalized_key = _apply_qk_norm_across_tp(
        query,
        key,
        q_norm,
        k_norm,
        norm_type="scalenorm",
        model_parallel_world_size=2,
        model_parallel_group=object(),
    )

    assert len(calls) == 1
    assert_close(calls[0], torch.tensor([[[5.0, 4.0]]]))
    assert_close(normalized_query, query / torch.sqrt(torch.tensor(30.0)) * 2.0)
    assert_close(normalized_key, key / torch.sqrt(torch.tensor(20.0)) * 4.0)


def _make_norm_with_matching_shard(norm_type, local_size, rank, device):
    full_size = local_size * 2
    eps = 1.0e-6
    if norm_type == "rmsnorm":
        local_norm = RMSNorm([local_size], eps=eps).to(device)
        full_norm = RMSNorm([full_size], eps=eps).to(device)
        full_scale = torch.linspace(0.75, 1.25, full_size, device=device)
        with torch.no_grad():
            full_norm.scale.copy_(full_scale)
            local_norm.scale.copy_(full_scale.chunk(2)[rank])
    elif norm_type == "layernorm":
        local_norm = torch.nn.LayerNorm([local_size], eps=eps).to(device)
        full_norm = torch.nn.LayerNorm([full_size], eps=eps).to(device)
        full_weight = torch.linspace(0.75, 1.25, full_size, device=device)
        full_bias = torch.linspace(-0.2, 0.2, full_size, device=device)
        with torch.no_grad():
            full_norm.weight.copy_(full_weight)
            full_norm.bias.copy_(full_bias)
            local_norm.weight.copy_(full_weight.chunk(2)[rank])
            local_norm.bias.copy_(full_bias.chunk(2)[rank])
    elif norm_type == "non_parametric_layernorm":
        local_norm = NonParametricLayernorm([local_size], eps=eps).to(device)
        full_norm = NonParametricLayernorm([full_size], eps=eps).to(device)
    else:
        local_norm = ScaleNorm([local_size], eps=eps).to(device)
        full_norm = ScaleNorm([full_size], eps=eps).to(device)
        with torch.no_grad():
            local_norm.g.fill_(1.25)
            full_norm.g.fill_(1.25)
    return local_norm, full_norm


def _assert_norm_parameter_grads_match_full_projection(
    norm_type, local_norm, full_norm, rank
):
    for (_, local_parameter), (_, full_parameter) in zip(
        local_norm.named_parameters(), full_norm.named_parameters()
    ):
        if norm_type == "scalenorm":
            expected_grad = full_parameter.grad
        else:
            expected_grad = full_parameter.grad.chunk(2)[rank]
        assert_close(local_parameter.grad, expected_grad)


@contextmanager
def _tp_rank(rank, world_size, store_path):
    # NCCL on GPUs when available, otherwise gloo on CPU so this runs in CPU CI.
    use_cuda = torch.cuda.device_count() >= world_size
    if use_cuda:
        torch.cuda.set_device(rank)
    else:
        torch.set_num_threads(1)
    store = dist.FileStore(str(store_path), world_size)
    store.set_timeout(_TP_GROUP_TIMEOUT)
    dist.init_process_group(
        backend="nccl" if use_cuda else "gloo",
        store=store,
        rank=rank,
        world_size=world_size,
        timeout=_TP_GROUP_TIMEOUT,
    )
    try:
        mpu.initialize_model_parallel(world_size)
        yield torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    finally:
        mpu.destroy_model_parallel()
        dist.destroy_process_group()


def _run_tp_worker(rank, worker, store_path):
    faulthandler.dump_traceback_later(_TP_GROUP_TIMEOUT.total_seconds())
    try:
        worker(rank, 2, store_path)
    finally:
        faulthandler.cancel_dump_traceback_later()


def _spawn_two_ranks(worker, tmp_path):
    deadline = monotonic() + _TP_TEST_TIMEOUT_SECONDS
    context = mp.spawn(
        _run_tp_worker, args=(worker, tmp_path / "tp-store"), nprocs=2, join=False
    )
    try:
        while not context.join(timeout=max(0, deadline - monotonic())):
            if monotonic() >= deadline:
                pytest.fail(
                    f"{worker.__name__} timed out after {_TP_TEST_TIMEOUT_SECONDS}s"
                )
    finally:
        for process in context.processes:
            if process.is_alive():
                process.kill()
        for process in context.processes:
            process.join(timeout=5)


def _run_distributed_qk_norm_test(rank, world_size, store_path):
    with _tp_rank(rank, world_size, store_path) as device:
        full_query_values = torch.tensor([[[1.0, 2.0, 4.0, 8.0]]], device=device)
        full_key_values = torch.tensor([[[3.0, 6.0]]], device=device)
        full_query_coefficients = torch.tensor(
            [[[0.5, -1.0, 1.5, -0.25]]], device=device
        )
        full_key_coefficients = torch.tensor([[[0.75, -1.25]]], device=device)

        for norm_type in (
            "rmsnorm",
            "layernorm",
            "non_parametric_layernorm",
            "scalenorm",
        ):
            local_query = (
                full_query_values.chunk(world_size, dim=-1)[rank]
                .clone()
                .requires_grad_(True)
            )
            local_key = (
                full_key_values.chunk(world_size, dim=-1)[rank]
                .clone()
                .requires_grad_(True)
            )
            full_query = full_query_values.clone().requires_grad_(True)
            full_key = full_key_values.clone().requires_grad_(True)
            local_q_norm, full_q_norm = _make_norm_with_matching_shard(
                norm_type, local_query.size(-1), rank, device
            )
            local_k_norm, full_k_norm = _make_norm_with_matching_shard(
                norm_type, local_key.size(-1), rank, device
            )
            _mark_tp_grads(local_q_norm, local_k_norm, "across_heads", norm_type, True)

            local_query_output, local_key_output = _apply_qk_norm_across_tp(
                local_query,
                local_key,
                local_q_norm,
                local_k_norm,
                norm_type=norm_type,
                model_parallel_world_size=world_size,
                model_parallel_group=mpu.get_model_parallel_group(),
            )
            full_query_output = full_q_norm(full_query)
            full_key_output = full_k_norm(full_key)
            expected_query_output = full_query_output.chunk(world_size, dim=-1)[rank]
            expected_key_output = full_key_output.chunk(world_size, dim=-1)[rank]
            assert_close(
                local_query_output, expected_query_output, rtol=1.0e-5, atol=1.0e-6
            )
            assert_close(
                local_key_output, expected_key_output, rtol=1.0e-5, atol=1.0e-6
            )

            local_loss = (
                local_query_output
                * full_query_coefficients.chunk(world_size, dim=-1)[rank]
            ).sum() + (
                local_key_output * full_key_coefficients.chunk(world_size, dim=-1)[rank]
            ).sum()
            full_loss = (full_query_output * full_query_coefficients).sum() + (
                full_key_output * full_key_coefficients
            ).sum()
            local_loss.backward()
            full_loss.backward()

            assert_close(
                local_query.grad,
                full_query.grad.chunk(world_size, dim=-1)[rank],
                rtol=1.0e-5,
                atol=1.0e-6,
            )
            assert_close(
                local_key.grad,
                full_key.grad.chunk(world_size, dim=-1)[rank],
                rtol=1.0e-5,
                atol=1.0e-6,
            )
            _assert_norm_parameter_grads_match_full_projection(
                norm_type, local_q_norm, full_q_norm, rank
            )
            _assert_norm_parameter_grads_match_full_projection(
                norm_type, local_k_norm, full_k_norm, rank
            )


def test_qk_norm_across_tp_matches_full_projection_forward_and_backward(tmp_path):
    _spawn_two_ranks(_run_distributed_qk_norm_test, tmp_path)


def _run_distributed_qk_norm_grad_sync_test(rank, world_size, store_path):
    with _tp_rank(rank, world_size, store_path) as device:
        # [heads, head_dim]; each rank holds one head.
        query = torch.tensor([[1.0, 2.0], [4.0, 8.0]], device=device)
        key = torch.tensor([[3.0, 6.0], [5.0, -2.0]], device=device)
        query_coefficients = torch.tensor([[0.5, -1.0], [1.5, -0.25]], device=device)
        key_coefficients = torch.tensor([[0.75, -1.25], [-0.5, 2.0]], device=device)
        local = slice(rank, rank + 1)

        def loss(norm, heads):
            return (norm(query[heads]) * query_coefficients[heads]).sum() + (
                norm(key[heads]) * key_coefficients[heads]
            ).sum()

        for norm_type in ("rmsnorm", "layernorm", "scalenorm"):
            # per_head: one shared [H] weight, so every rank gets the TP=1 grad.
            norm = _make_norm(norm_type, 2, device)
            reference = copy.deepcopy(norm)
            _mark_tp_grads(norm, norm, "per_head", norm_type, False)
            loss(norm, local).backward()
            loss(reference, slice(None)).backward()
            for parameter, expected in zip(norm.parameters(), reference.parameters()):
                assert_close(parameter.grad, expected.grad)

            # Rank-local across_heads: weights are private, so grads stay local.
            norm = _make_norm(norm_type, 2, device)
            reference = copy.deepcopy(norm)
            _mark_tp_grads(norm, norm, "across_heads", norm_type, False)
            loss(norm, local).backward()
            loss(reference, local).backward()
            for parameter, expected in zip(norm.parameters(), reference.parameters()):
                assert_close(parameter.grad, expected.grad)


def test_qk_norm_grads_are_synced_per_mode_across_tp(tmp_path):
    _spawn_two_ranks(_run_distributed_qk_norm_grad_sync_test, tmp_path)


# ---------------------------------------------------------------------------
# Post-RoPE QK normalization (qk_norm_position: post_rope), as in Llama 4 Scout
# ---------------------------------------------------------------------------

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


def test_checkpoint_validates_qk_norm_position(monkeypatch):
    args = _neox_args(no_save_rng=True)
    model = Mock()
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    save_ds_checkpoint(1, model, args)
    saved = model.save_checkpoint.call_args.kwargs["client_state"]["args"]
    assert saved["qk_norm_position"] == "post_rope"
    check_checkpoint_args(args, saved)

    pre_rope = _neox_args(qk_norm_position="pre_rope")
    with pytest.raises(AssertionError, match="qk_norm_position"):
        check_checkpoint_args(pre_rope, saved)

    # Older checkpoints only validate the fields they recorded.
    del saved["qk_norm_position"]
    check_checkpoint_args(pre_rope, saved)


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
