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
from types import SimpleNamespace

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
HF_INTERMEDIATE_SIZE = 48
SEQ_LENGTH = 16
ROPE_BASE = 75000
LAYERNORM_EPS = 1.0e-5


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


# --- Checkpoint conversion ---------------------------------------------------------------


def _hf_cohere_config(**updates):
    config = dict(
        model_type="cohere",
        vocab_size=512,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=HF_INTERMEDIATE_SIZE,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=NUM_HEADS,
        num_key_value_heads=NUM_KV_HEADS,
        use_qk_norm=True,
        attention_bias=False,
        tie_word_embeddings=True,
        layer_norm_eps=LAYERNORM_EPS,
        rope_theta=ROPE_BASE,
        logit_scale=1.0,
        max_position_embeddings=SEQ_LENGTH,
    )
    config.update(updates)
    return SimpleNamespace(**config)


def _random_hf_cohere_state(config, seed=0):
    """A random HF Cohere state dict, with non-trivial norm weights."""
    generator = torch.Generator().manual_seed(seed)

    def randn(*shape, mean=0.0):
        return mean + 0.2 * torch.randn(shape, generator=generator)

    h, i = config.hidden_size, config.intermediate_size
    q_size = config.num_attention_heads * HEAD_DIM
    kv_size = config.num_key_value_heads * HEAD_DIM
    state = {"model.embed_tokens.weight": randn(config.vocab_size, h)}
    for layer in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer}."
        state.update(
            {
                prefix + "input_layernorm.weight": randn(h, mean=1.0),
                prefix + "self_attn.q_proj.weight": randn(q_size, h),
                prefix + "self_attn.k_proj.weight": randn(kv_size, h),
                prefix + "self_attn.v_proj.weight": randn(kv_size, h),
                prefix + "self_attn.o_proj.weight": randn(h, q_size),
                prefix + "mlp.gate_proj.weight": randn(i, h),
                prefix + "mlp.up_proj.weight": randn(i, h),
                prefix + "mlp.down_proj.weight": randn(h, i),
            }
        )
        if config.use_qk_norm:
            state[prefix + "self_attn.q_norm.weight"] = randn(
                config.num_attention_heads, HEAD_DIM, mean=1.0
            )
            state[prefix + "self_attn.k_norm.weight"] = randn(
                config.num_key_value_heads, HEAD_DIM, mean=1.0
            )
    state["model.norm.weight"] = randn(h, mean=1.0)
    state["lm_head.weight"] = state["model.embed_tokens.weight"]
    return state


def _import_cohere(hf_state, hf_config, tp):
    from tools.ckpts.convert_hf_llama_to_neox import convert_model

    return convert_model(hf_state, hf_config, tp)


def test_rotary_reorders_are_inverses():
    from tools.ckpts.convert_hf_llama_to_neox import rotary_halves_order
    from tools.ckpts.convert_neox_to_hf import rotary_interleaved_order

    halves = rotary_halves_order(8)
    assert halves.tolist() == [0, 2, 4, 6, 1, 3, 5, 7]
    assert halves[rotary_interleaved_order(8)].tolist() == list(range(8))


@pytest.mark.parametrize("tp", [1, 2])
def test_import_splits_per_head_weights_by_head(tp):
    from tools.ckpts.convert_hf_llama_to_neox import rotary_halves_order

    config = _hf_cohere_config()
    hf_state = _random_hf_cohere_state(config)
    shards = _import_cohere(hf_state, config, tp)
    for hf_name, neox_name, heads in (
        ("q_norm", "q_layernorm", NUM_HEADS),
        ("k_norm", "k_layernorm", NUM_KV_HEADS),
    ):
        hf_weight = hf_state[f"model.layers.1.self_attn.{hf_name}.weight"]
        neox = [s[f"sequential.3.attention.{neox_name}.weight"] for s in shards]
        assert all(w.shape == (heads // tp, HEAD_DIM) for w in neox)
        # Each rank gets its own heads, with each head's dims in NeoX's RoPE order.
        torch.testing.assert_close(
            torch.cat(neox), hf_weight[:, rotary_halves_order(HEAD_DIM)]
        )


def _save_neox_checkpoint(path, shards):
    path.mkdir(parents=True)
    for rank, shard in enumerate(shards):
        torch.save({"module": shard}, path / f"mp_rank_{rank:02d}_model_states.pt")


def _neox_export_config(tp, **updates):
    config = {
        "num-layers": NUM_LAYERS,
        "hidden-size": HIDDEN_SIZE,
        "intermediate-size": 3 * HF_INTERMEDIATE_SIZE,
        "num-attention-heads": NUM_HEADS,
        "num-kv-heads": NUM_KV_HEADS,
        "max-position-embeddings": SEQ_LENGTH,
        "model-parallel-size": tp,
        "pipe-parallel-size": 0,
        "tokenizer-type": "CharLevelTokenizer",
        "norm": "layernorm",
        "layernorm-epsilon": LAYERNORM_EPS,
        "use-bias-in-norms": False,
        "use-bias-in-attn-linear": "none",
        "use-bias-in-mlp": False,
        "activation": "swiglu",
        "gpt-j-residual": True,
        "gpt-j-tied": True,
        "pos-emb": "rotary",
        "rotary-emb-base": ROPE_BASE,
        "use-qk-norm": True,
        "qk-norm": "layernorm",
        "qk-norm-type": "per_head",
        "qk-norm-separate": True,
        "qk-norm-weight-per-head": True,
    }
    config.update(updates)
    return config


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"gpt-j-tied": False}, "gpt_j_tied"),
        ({"use-bias-in-norms": True}, "use_bias_in_norms"),
        ({"qk-norm-weight-per-head": False}, "qk_norm_weight_per_head"),
        ({"qk-norm": "rmsnorm"}, "qk_norm_weight_per_head"),
    ],
)
def test_cohere_export_rejects_models_hf_cohere_cannot_express(updates, message):
    from tools.ckpts.convert_neox_to_hf import check_cohere_export

    check_cohere_export(_neox_export_config(1))
    with pytest.raises(ValueError, match=message):
        check_cohere_export(_neox_export_config(1, **updates))


@requires_hf_cohere
@pytest.mark.parametrize(("import_tp", "export_tp"), [(1, 2), (2, 1), (2, 2)])
def test_checkpoints_round_trip_through_hf_across_tp_sizes(
    tmp_path, import_tp, export_tp
):
    from tools.ckpts.convert_neox_to_hf import convert

    hf_config = _hf_cohere_config(vocab_size=512)
    hf_state = _random_hf_cohere_state(hf_config)

    # HF -> NeoX at one TP size, -> HF, -> NeoX at another TP size, -> HF.
    shards = _import_cohere(hf_state, hf_config, import_tp)
    _save_neox_checkpoint(tmp_path / "a", shards)
    exported = convert(
        str(tmp_path / "a"),
        _neox_export_config(import_tp),
        str(tmp_path / "hf"),
        precision="fp32",
        architecture="cohere",
    ).state_dict()
    assert exported.keys() == hf_state.keys()
    for key, value in hf_state.items():
        assert torch.equal(exported[key], value), key

    resharded = _import_cohere(exported, hf_config, export_tp)
    reference = _import_cohere(hf_state, hf_config, export_tp)
    for shard, expected in zip(resharded, reference):
        assert shard.keys() == expected.keys()
        for key, value in expected.items():
            assert torch.equal(shard[key], value), key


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
        intermediate_size=3 * HF_INTERMEDIATE_SIZE,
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


def _run_imported_model(rank, tp, port, out_dir):
    """Loads the imported HF weights at this TP size and saves the full logits and
    the Q/K norm weight gradients."""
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
    hf_config = _hf_cohere_config(vocab_size=args.padded_vocab_size)
    shard = _import_cohere(_random_hf_cohere_state(hf_config), hf_config, tp)[rank]
    missing, unexpected = model.load_state_dict(shard, strict=False)
    assert not unexpected, unexpected
    assert all(key.endswith("inv_freq") for key in missing), missing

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
    context = mp.spawn(
        _run_imported_model, args=(tp, port, str(out_dir)), nprocs=tp, join=False
    )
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
def imported_model_runs(tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("imported_model_runs")
    for tp in (1, 2):
        _spawn(tp, out_dir)
    return {
        (tp, rank): torch.load(out_dir / f"tp{tp}_rank{rank}.pt")
        for tp, rank in ((1, 0), (2, 0), (2, 1))
    }


def test_tp2_matches_tp1(imported_model_runs):
    tp1 = imported_model_runs[1, 0]
    for rank in (0, 1):
        tp2 = imported_model_runs[2, rank]
        torch.testing.assert_close(tp2["logits"], tp1["logits"])
        # Each rank's Q/K norm gradients are its heads' rows of the TP=1 gradients.
        # They sum over every logit and reach ~30, so allow fp32 summation-order noise.
        assert tp2["grads"].keys() == tp1["grads"].keys()
        for name, grad in tp1["grads"].items():
            assert grad.abs().max() > 1
            torch.testing.assert_close(
                tp2["grads"][name], grad.chunk(2)[rank], rtol=1e-5, atol=1e-4
            )


@requires_hf_cohere
@torch.no_grad()
def test_imported_model_matches_hf_cohere(imported_model_runs):
    cohere = _hf_cohere()
    logits = imported_model_runs[1, 0]["logits"]
    vocab_size = logits.shape[-1]
    fields = vars(_hf_cohere_config(vocab_size=vocab_size))
    fields.pop("model_type")
    hf_model = cohere.model(cohere.config(**fields)).eval()
    hf_config = _hf_cohere_config(vocab_size=vocab_size)
    hf_model.load_state_dict(_random_hf_cohere_state(hf_config))

    tokens = torch.randint(
        0, 256, (2, SEQ_LENGTH), generator=torch.Generator().manual_seed(1)
    )
    torch.testing.assert_close(logits, hf_model(tokens).logits)
