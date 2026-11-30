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

import os
import socket
from contextlib import nullcontext
from copy import deepcopy
from time import monotonic

import pytest
import torch
import torch.multiprocessing as mp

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

_TP_TEST_TIMEOUT_SECONDS = 300

# A tiny Cohere-like model: GQA, so Q and K norms have different head counts.
HIDDEN_SIZE = 64
NUM_HEADS = 4
NUM_KV_HEADS = 2
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS
NUM_LAYERS = 2
GATED_FFN_SIZE = 48
SEQ_LENGTH = 16
ROPE_BASE = 75000
LAYERNORM_EPS = 1.0e-5


def _hf_cohere_layer_norm():
    """transformers' per-head CohereLayerNorm, or None if it is too old to have one
    (requirements.txt pins such a version)."""
    try:
        from transformers import CohereConfig
        from transformers.models.cohere.modeling_cohere import CohereLayerNorm
    except ImportError:
        return None
    return CohereLayerNorm if "use_qk_norm" in CohereConfig().to_dict() else None


requires_hf_cohere = pytest.mark.skipif(
    _hf_cohere_layer_norm() is None,
    reason="transformers has no per-head CohereLayerNorm",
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
    hf_norm = _hf_cohere_layer_norm()(hidden_size=(num_heads, HEAD_DIM), eps=1e-5)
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
        intermediate_size=3 * GATED_FFN_SIZE,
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


# --- Full models at TP=1 and TP=2 ---------------------------------------------------------


def _neox_model_config(tp):
    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=tp,
        model_parallel_size=tp,
        pipe_parallel_size=0,
        use_cpu_initialization=True,
        precision="fp32",
        init_method="normal",
        output_layer_init_method="normal",
        optimizer={"type": "adam", "params": {"lr": 1e-3}},
        num_layers=NUM_LAYERS,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=3 * GATED_FFN_SIZE,
        num_attention_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        seq_length=SEQ_LENGTH,
        max_position_embeddings=SEQ_LENGTH,
        checkpoint_activations=False,
        partition_activations=False,
        tokenizer_type="CharLevelTokenizer",
        attention_config=[[["global"], "all"]],
        hidden_dropout=0.0,
        attention_dropout=0.0,
        # Command R+'s architecture
        no_weight_tying=False,
        gpt_j_residual=True,
        gpt_j_tied=True,
        activation="swiglu",
        norm="layernorm",
        layernorm_epsilon=LAYERNORM_EPS,
        use_bias_in_norms=False,
        use_bias_in_attn_linear="none",
        use_bias_in_mlp=False,
        pos_emb="rotary",
        rotary_pct=1.0,
        rotary_emb_base=ROPE_BASE,
        use_qk_norm=True,
        qk_norm="layernorm",
        qk_norm_type="per_head",
        qk_norm_separate=True,
        qk_norm_weight_per_head=True,
    )
    return config


def _tp_shard(name, full, parameter, rank, tp):
    """This rank's part of a TP=1 tensor, in NeoX's tensor-parallel layout."""
    if not getattr(parameter, "model_parallel", False):
        return full
    if name.endswith("attention.query_key_value.weight"):
        # [q; k; v] at TP=1 and [q_rank; k_rank; v_rank] on each rank
        kv_size = NUM_KV_HEADS * HEAD_DIM
        blocks = full.split([NUM_HEADS * HEAD_DIM, kv_size, kv_size])
    elif name.endswith("mlp.linear1.weight"):
        # SwiGLU: both halves of linear1 are split across ranks
        blocks = full.chunk(2)
    else:
        return full.chunk(tp, dim=parameter.partition_dim)[rank]
    return torch.cat([block.chunk(tp)[rank] for block in blocks])


def _run_model(rank, tp, port, out_dir):
    """Runs the model at this TP size and saves its full logits and its Q/K norm
    weight gradients. TP=1 randomizes and saves its weights; TP=2 loads them."""
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron.model import GPT2ModelPipe

    torch.set_num_threads(1)
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(tp),
    )
    deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=tp, num_dp=1)
    mpu.initialize_model_parallel(tp, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)

    args = NeoXArgs.from_dict(_neox_model_config(tp))
    args.build_tokenizer()
    model = GPT2ModelPipe(neox_args=args, topology=topology).to_sequential()
    weights_path = os.path.join(out_dir, "tp1_weights.pt")
    with torch.no_grad():
        if tp == 1:
            # Random weights, with norm weights (including the per-head ones) near 1.
            generator = torch.Generator().manual_seed(0)
            for name, parameter in model.named_parameters():
                noise = 0.2 * torch.randn(parameter.shape, generator=generator)
                parameter.copy_(noise + (1.0 if "norm" in name else 0.0))
            torch.save(dict(model.named_parameters()), weights_path)
        else:
            weights = torch.load(weights_path)
            for name, parameter in model.named_parameters():
                parameter.copy_(_tp_shard(name, weights[name], parameter, rank, tp))

    tokens = torch.randint(
        0, 256, (2, SEQ_LENGTH), generator=torch.Generator().manual_seed(1)
    )
    inputs = (
        tokens,
        torch.arange(SEQ_LENGTH).expand(2, -1),
        torch.ones(1, 1, SEQ_LENGTH, SEQ_LENGTH).tril() < 0.5,
    )
    logits = model(inputs)  # this rank's vocab shard
    full_logits = mpu.gather_from_model_parallel_region(logits)
    # A loss over the full logits, so every TP size computes the same gradients.
    coefficients = torch.randn(
        full_logits.shape, generator=torch.Generator().manual_seed(2)
    )
    (full_logits * coefficients).sum().backward()

    grads = {
        name: param.grad
        for name, param in model.named_parameters()
        if "q_layernorm" in name or "k_layernorm" in name
    }
    assert len(grads) == 2 * NUM_LAYERS
    torch.save(
        {"logits": full_logits.detach(), "grads": grads},
        os.path.join(out_dir, f"tp{tp}_rank{rank}.pt"),
    )


def _spawn(tp, out_dir):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    deadline = monotonic() + _TP_TEST_TIMEOUT_SECONDS
    context = mp.spawn(_run_model, args=(tp, port, str(out_dir)), nprocs=tp, join=False)
    try:
        while not context.join(timeout=max(0, deadline - monotonic())):
            if monotonic() >= deadline:
                pytest.fail(f"timed out after {_TP_TEST_TIMEOUT_SECONDS}s")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.kill()
        for process in context.processes:
            process.join(timeout=5)


@pytest.fixture(scope="module")
def model_runs(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("model_runs")
    for tp in (1, 2):
        _spawn(tp, out_dir)
    return {
        (tp, rank): torch.load(out_dir / f"tp{tp}_rank{rank}.pt")
        for tp, rank in ((1, 0), (2, 0), (2, 1))
    }


def test_tp2_matches_tp1(model_runs):
    tp1 = model_runs[1, 0]
    for rank in (0, 1):
        tp2 = model_runs[2, rank]
        torch.testing.assert_close(tp2["logits"], tp1["logits"])
        # Each rank's Q/K norm gradients are its heads' rows of the TP=1 gradients.
        # They sum over every logit and reach ~30, so allow fp32 summation-order noise.
        assert tp2["grads"].keys() == tp1["grads"].keys()
        for name, grad in tp1["grads"].items():
            assert grad.abs().max() > 1
            torch.testing.assert_close(
                tp2["grads"][name], grad.chunk(2)[rank], rtol=1e-5, atol=1e-4
            )
