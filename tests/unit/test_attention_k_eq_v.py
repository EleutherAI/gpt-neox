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

"""Tests for reusing keys as values (`attention_k_eq_v`, Gemma 4's "values=keys")."""

import math
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron import mpu
from megatron.checkpointing import check_checkpoint_args, save_ds_checkpoint
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelSelfAttention
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_hf

pytestmark = pytest.mark.cpu

HIDDEN = 32
HEADS = 4
HEAD_DIM = HIDDEN // HEADS
SEQ = 6
QKV_KEY = "attention.query_key_value.weight"
HF_QKV_KEYS = convert_neox_to_hf.MODEL_KEYS["llama"]["new"]["GQA_QKV_KEYS"][QKV_KEY]
KV_HEADS = {"mha": HEADS, "gqa": 2}


def _neox_args(**overrides):
    args = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        seq_length=SEQ,
        max_position_embeddings=SEQ,
        attention_dropout=0.0,
        precision="fp32",
    )
    args.update(overrides)
    return NeoXArgs(**args)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"te_mha": True}, "te_mha"),
        (
            {"attention_k_eq_v": "global", "sliding_window_width": 3},
            "sliding_window_width",
        ),
        ({"attention_config": [[["gmlp"], 1]]}, "'global' or 'flash'"),
    ],
)
def test_rejects_unsupported_configs(overrides, message):
    with pytest.raises(ValueError, match=message):
        _neox_args(**{"attention_k_eq_v": "all", **overrides})


@pytest.mark.parametrize(
    ("mode", "other_mode"), [("none", "all"), ("global", "all"), ("all", "none")]
)
def test_checkpoint_saves_attention_k_eq_v(monkeypatch, mode, other_mode):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    model = Mock()
    args = _neox_args(attention_k_eq_v=mode, no_save_rng=True)
    save_ds_checkpoint(1, model, args)

    saved_args = model.save_checkpoint.call_args.kwargs["client_state"]["args"]
    assert saved_args["attention_k_eq_v"] == mode
    check_checkpoint_args(args, saved_args)
    other_args = _neox_args(attention_k_eq_v=other_mode)
    with pytest.raises(AssertionError, match="attention_k_eq_v"):
        check_checkpoint_args(other_args, saved_args)

    del saved_args["attention_k_eq_v"]  # Older checkpoints omit this field.
    check_checkpoint_args(other_args, saved_args)


@pytest.fixture
def make_attention(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so the CPU test needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)

    def build(case, use_cache=False, **overrides):
        neox_args = _neox_args(num_kv_heads=KV_HEADS[case], **overrides)
        init = torch.nn.init.xavier_normal_
        return ParallelSelfAttention(
            neox_args=neox_args,
            attention_mask_func=gpt2_attention_mask_func,
            init_method=init,
            output_layer_init_method=init,
            layer_number=0,
            rotary=neox_args.pos_emb == "rotary",
            use_cache=use_cache,
        )

    return build


def _causal_mask():
    return torch.ones(SEQ, SEQ, dtype=torch.bool).triu(1).view(1, 1, SEQ, SEQ)


def _with_values_from_keys(attention, tensor):
    """Lay out a Q/K projection as a Q/K/V projection whose V weights copy K's."""
    if attention.gqa:
        return torch.cat((tensor, tensor[-attention.kv_hidden_size :]))
    # Strided: per head, that head's Q and K
    q, k = tensor.view(HEADS, 2, HEAD_DIM, *tensor.shape[1:]).unbind(1)
    return torch.stack((q, k, k), dim=1).flatten(0, 2)


def _keys_gradient(attention, tensor):
    """The gradient a shared K projection gets from a Q/K/V projection's gradient."""
    if attention.gqa:
        kv_size = attention.kv_hidden_size
        q, k, v = tensor.split([HIDDEN, kv_size, kv_size])
        return torch.cat((q, k + v))
    q, k, v = tensor.view(HEADS, 3, HEAD_DIM, *tensor.shape[1:]).unbind(1)
    return torch.stack((q, k + v), dim=1).flatten(0, 2)


def _make_pair(make_attention, case, use_cache=False):
    """A keys-as-values attention, and a regular one whose V weights equal its K weights."""
    features = dict(use_cache=use_cache, pos_emb="rotary", use_qk_norm=True)
    attention = make_attention(case, attention_k_eq_v="all", **features)
    reference = make_attention(case, **features)

    state = attention.state_dict()
    with torch.no_grad():
        for name, value in state.items():
            if "norm" in name:
                # Make the Q/K norms matter.
                value.copy_(torch.rand_like(value) + 0.5)
    for name in ("query_key_value.weight", "query_key_value.bias"):
        state[name] = _with_values_from_keys(attention, state[name])
    reference.load_state_dict(state)
    return attention, reference


@pytest.mark.parametrize("case", KV_HEADS)
@pytest.mark.parametrize("mode", ["global", "all"])
def test_projection_has_no_values(make_attention, case, mode):
    attention = make_attention(case, attention_k_eq_v=mode)
    assert attention.keys_as_values
    assert attention.query_key_value.weight.shape == (
        (HEADS + KV_HEADS[case]) * HEAD_DIM,
        HIDDEN,
    )


@pytest.mark.parametrize("case", KV_HEADS)
def test_matches_attention_with_values_copied_from_keys(make_attention, case):
    """V is K's projection output, taken before QK norm and rotary embeddings, and
    the K projection gets gradients through both the keys and the values."""
    torch.manual_seed(0)
    attention, reference = _make_pair(make_attention, case)
    x = torch.randn(SEQ, 2, HIDDEN)

    output, _ = attention(x, _causal_mask())
    expected, _ = reference(x, _causal_mask())
    torch.testing.assert_close(output, expected)

    probe = torch.randn_like(output)
    (output * probe).sum().backward()
    (expected * probe).sum().backward()
    reference_params = dict(reference.named_parameters())
    for name, param in attention.named_parameters():
        expected_grad = reference_params[name].grad
        if name.startswith("query_key_value"):
            expected_grad = _keys_gradient(attention, expected_grad)
        torch.testing.assert_close(param.grad, expected_grad)


@pytest.mark.parametrize("case", KV_HEADS)
def test_kv_cache_matches_attention_with_values_copied_from_keys(make_attention, case):
    torch.manual_seed(0)
    attention, reference = _make_pair(make_attention, case, use_cache=True)
    x = torch.randn(SEQ, 1, HIDDEN)
    with torch.no_grad():
        (_, present), _ = attention(x, _causal_mask())
        (_, expected_present), _ = reference(x, _causal_mask())
    torch.testing.assert_close(present, expected_present)


def _split_qkv(weights, num_kv_heads):
    """Run reshard_and_split_qkv on per-TP-rank keys-as-values projection weights."""
    return convert_neox_to_hf.reshard_and_split_qkv(
        param_mapping={QKV_KEY: HF_QKV_KEYS},
        hf_config=SimpleNamespace(
            hidden_size=HIDDEN,
            num_attention_heads=HEADS,
            num_key_value_heads=num_kv_heads,
        ),
        loaded_tp_ranks=[{"module": {f"sequential.2.{QKV_KEY}": w}} for w in weights],
        layer_idx=2,
        sequential=True,
        keys_as_values=True,
    )


@pytest.mark.parametrize("case", KV_HEADS)
def test_split_qkv_reproduces_attention_without_v_proj(make_attention, case):
    torch.manual_seed(0)
    attention = make_attention(
        case, attention_k_eq_v="all", use_bias_in_attn_linear="none"
    )
    hf = _split_qkv([attention.query_key_value.weight.detach()], KV_HEADS[case])
    assert set(hf) == set(HF_QKV_KEYS[:2])
    q_proj, k_proj = (hf[key] for key in HF_QKV_KEYS[:2])

    # HF-style attention whose values are the K projection's output
    x = torch.randn(SEQ, 2, HIDDEN)
    q = (x @ q_proj.T).view(SEQ, 2, HEADS, HEAD_DIM)
    k = (x @ k_proj.T).view(SEQ, 2, KV_HEADS[case], HEAD_DIM)
    k = v = k.repeat_interleave(HEADS // KV_HEADS[case], dim=2)
    scores = torch.einsum("sbhd,tbhd->bhst", q, k) / math.sqrt(HEAD_DIM)
    scores = scores.masked_fill(_causal_mask(), float("-inf"))
    context = torch.einsum("bhst,tbhd->sbhd", scores.softmax(-1), v)
    expected = context.reshape(SEQ, 2, HIDDEN) @ attention.dense.weight.T

    with torch.no_grad():
        output, _ = attention(x, _causal_mask())
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("case", KV_HEADS)
def test_split_qkv_merges_tensor_parallel_ranks(case):
    torch.manual_seed(0)
    q = torch.randn(HIDDEN, HIDDEN)
    k = torch.randn(KV_HEADS[case] * HEAD_DIM, HIDDEN)
    # Each of 2 ranks holds its share of the Q heads and of the K heads.
    shards = list(zip(q.chunk(2), k.chunk(2)))
    if case == "mha":
        # Strided: per head, that head's Q and K
        weights = [
            torch.stack([s.view(-1, HEAD_DIM, HIDDEN) for s in shard], 1).flatten(0, 2)
            for shard in shards
        ]
    else:
        weights = [torch.cat(shard) for shard in shards]

    hf = _split_qkv(weights, KV_HEADS[case])
    assert set(hf) == set(HF_QKV_KEYS[:2])
    torch.testing.assert_close(hf[HF_QKV_KEYS[0]], q, rtol=0, atol=0)
    torch.testing.assert_close(hf[HF_QKV_KEYS[1]], k, rtol=0, atol=0)


def test_hf_export_rejects_keys_as_values():
    config = {"attention-k-eq-v": "all", "use-bias-in-attn-linear": "none"}
    with pytest.raises(NotImplementedError, match="attention_k_eq_v"):
        convert_neox_to_hf.create_config(config, architecture="llama")


@pytest.mark.parametrize("architecture", ["neox", "llama", "mistral"])
@pytest.mark.parametrize(
    ("sequential", "saved_mode", "overrides"),
    [(True, "all", {}), (False, "global", {"attention-k-eq-v": "none"})],
    ids=["sequential-omitted", "pipeline-explicit-none"],
)
def test_hf_export_checks_saved_mode(
    tmp_path, architecture, sequential, saved_mode, overrides
):
    # A compact projection with two KV heads has the same width as a regular
    # projection with one KV head. The YAML alone cannot distinguish them.
    config = {
        "num-layers": 1,
        "hidden-size": HIDDEN,
        "num-attention-heads": HEADS,
        "num-kv-heads": 1,
        "max-position-embeddings": SEQ,
        "model-parallel-size": 1,
        "tokenizer-type": "CharLevelTokenizer",
        "use-bias-in-attn-linear": "none",
        "norm": "layernorm" if architecture == "neox" else "rmsnorm",
        **overrides,
    }
    torch.save(
        {"args": {"attention_k_eq_v": saved_mode}},
        tmp_path / "mp_rank_00_model_states.pt",
    )
    if not sequential:
        torch.save({}, tmp_path / "layer_00-model_00-model_states.pt")

    error = rf"checkpoint specifies attention_k_eq_v='{saved_mode}'.*'{architecture}'"
    with pytest.raises(NotImplementedError, match=error):
        convert_neox_to_hf.convert(
            tmp_path,
            config,
            tmp_path / "hf",
            sequential=sequential,
            architecture=architecture,
        )
