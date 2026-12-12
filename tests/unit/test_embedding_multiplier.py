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

"""embedding_multiplier and embedding_multiplier_dtype_rounding."""

from contextlib import nullcontext
import math

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.norms import RMSNorm
from megatron.model.parameterization import output_multiplier
from megatron.model.transformer import ParallelTransformerLayer, parallel_lm_logits
from megatron.model.word_embeddings import Embedding, EmbeddingPipe
from megatron.neox_arguments import NeoXArgs

pytestmark = pytest.mark.cpu

SEQ = 6
VOCAB = 64


def _args(**overrides):
    kwargs = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=32,
        intermediate_size=96,
        num_attention_heads=4,
        seq_length=SEQ,
        max_position_embeddings=SEQ,
        padded_vocab_size=VOCAB,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    kwargs.update(overrides)
    return NeoXArgs(**kwargs)


def _patch_mp(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)


def _embedding(monkeypatch, args, cls=Embedding, num_tokentypes=0, seed=0):
    _patch_mp(monkeypatch)
    torch.manual_seed(seed)
    emb = cls(
        neox_args=args,
        hidden_size=args.hidden_size,
        vocab_size=args.padded_vocab_size,
        max_sequence_length=args.max_position_embeddings,
        embedding_dropout_prob=args.embedding_dropout,
        init_method=torch.nn.init.normal_,
        num_tokentypes=num_tokentypes,
    )
    return emb.eval()


@torch.no_grad()
def test_default_and_fp32_rounding_noop(monkeypatch):
    input_ids = torch.randint(0, VOCAB, (2, SEQ))
    position_ids = torch.arange(SEQ).expand(2, SEQ)

    unset = _embedding(monkeypatch, _args(pos_emb="rotary"))
    explicit_one = _embedding(
        monkeypatch, _args(pos_emb="rotary", embedding_multiplier=1.0)
    )
    torch.testing.assert_close(
        unset(input_ids, position_ids),
        explicit_one(input_ids, position_ids),
        rtol=0,
        atol=0,
    )

    mult = math.sqrt(3072)
    fp32_unrounded = _embedding(
        monkeypatch,
        _args(
            pos_emb="rotary",
            embedding_multiplier=mult,
            embedding_multiplier_dtype_rounding=False,
        ),
    )
    fp32_rounded = _embedding(
        monkeypatch,
        _args(
            pos_emb="rotary",
            embedding_multiplier=mult,
            embedding_multiplier_dtype_rounding=True,
        ),
    )
    torch.testing.assert_close(
        fp32_unrounded(input_ids, position_ids),
        fp32_rounded(input_ids, position_ids),
        rtol=0,
        atol=0,
    )


@torch.no_grad()
def test_scales_word_embeddings_only_and_applies_in_pipe(monkeypatch):
    mult = 12.0
    args = _args(pos_emb="learned", embedding_multiplier=mult)
    emb = _embedding(monkeypatch, args, cls=Embedding, num_tokentypes=2)
    pipe = _embedding(monkeypatch, args, cls=EmbeddingPipe, num_tokentypes=0)
    pipe.word_embeddings.weight.copy_(emb.word_embeddings.weight)
    pipe.position_embeddings.weight.copy_(emb.position_embeddings.weight)

    input_ids = torch.randint(0, VOCAB, (2, SEQ))
    position_ids = torch.arange(SEQ).expand(2, SEQ)
    tokentype_ids = torch.randint(0, 2, (2, SEQ))

    expected_with_tokentype = (
        emb.word_embeddings(input_ids) * mult
        + emb.position_embeddings(position_ids)
        + emb.tokentype_embeddings(tokentype_ids)
    )
    torch.testing.assert_close(
        emb(input_ids, position_ids, tokentype_ids),
        expected_with_tokentype,
        rtol=0,
        atol=0,
    )

    mask = torch.ones(SEQ, SEQ, dtype=torch.bool).triu(1)
    pipe_out, pipe_mask = pipe((input_ids, position_ids, mask))
    expected_pipe = emb.word_embeddings(input_ids) * mult + emb.position_embeddings(
        position_ids
    )
    torch.testing.assert_close(pipe_out, expected_pipe, rtol=0, atol=0)
    assert pipe_mask is mask


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.no_grad()
def test_low_precision_dtype_rounding_matches_hf_gemma(monkeypatch, dtype):
    # sqrt(3072) = 55.42562584... rounds to 55.5 in bf16 and 55.4375 in fp16.
    mult = math.sqrt(3072)
    rounded = _embedding(
        monkeypatch,
        _args(
            pos_emb="rotary",
            embedding_multiplier=mult,
            embedding_multiplier_dtype_rounding=True,
        ),
    ).to(dtype)
    unrounded = _embedding(
        monkeypatch,
        _args(
            pos_emb="rotary",
            embedding_multiplier=mult,
            embedding_multiplier_dtype_rounding=False,
        ),
    ).to(dtype)

    input_ids = torch.arange(VOCAB).view(2, -1)[:, :SEQ]
    position_ids = torch.arange(SEQ).expand(2, SEQ)
    raw = rounded.word_embeddings(input_ids)

    normalizer = torch.tensor(mult, dtype=dtype)
    expected_gemma = raw * normalizer
    expected_unrounded = raw * mult

    out_rounded = rounded(input_ids, position_ids)
    out_unrounded = unrounded(input_ids, position_ids)
    torch.testing.assert_close(out_rounded, expected_gemma, rtol=0, atol=0)
    torch.testing.assert_close(out_unrounded, expected_unrounded, rtol=0, atol=0)
    assert not torch.equal(out_rounded, out_unrounded)


@pytest.mark.parametrize("parameterization", ["mup", "completep"])
@torch.no_grad()
def test_composes_with_mup_embedding_mult(monkeypatch, parameterization):
    emb_mult, mup_mult = 3.0, 2.5
    extra = dict(mup_base_num_layers=1) if parameterization == "completep" else dict()
    emb = _embedding(
        monkeypatch,
        _args(
            pos_emb="rotary",
            parameterization=parameterization,
            mup_base_hidden_size=16,
            embedding_multiplier=emb_mult,
            mup_embedding_mult=mup_mult,
            **extra,
        ),
    )
    input_ids = torch.randint(0, VOCAB, (2, SEQ))
    position_ids = torch.arange(SEQ).expand(2, SEQ)
    expected = emb.word_embeddings(input_ids) * (emb_mult * mup_mult)
    torch.testing.assert_close(emb(input_ids, position_ids), expected)


@torch.no_grad()
def test_tied_output_layer_unaffected_by_embedding_multiplier(monkeypatch):
    unscaled = _embedding(
        monkeypatch,
        _args(pos_emb="rotary", embedding_multiplier=1.0),
        cls=EmbeddingPipe,
    )
    scaled = _embedding(
        monkeypatch,
        _args(pos_emb="rotary", embedding_multiplier=12.0),
        cls=EmbeddingPipe,
    )
    hidden = torch.randn(2, SEQ, 32)
    logits_unscaled = parallel_lm_logits(
        hidden, unscaled.word_embeddings_weight, parallel_output=False
    )
    logits_scaled = parallel_lm_logits(
        hidden, scaled.word_embeddings_weight, parallel_output=False
    )
    torch.testing.assert_close(logits_scaled, logits_unscaled, rtol=0, atol=0)


@torch.no_grad()
def test_full_model_logits_match_hf_granite(monkeypatch):
    pytest.importorskip(
        "transformers.models.granite.modeling_granite",
        reason="Granite needs transformers>=4.45",
    )
    from transformers import GraniteConfig, GraniteForCausalLM

    hidden_size, num_heads, num_kv_heads = 64, 4, 2
    head_dim = hidden_size // num_heads
    embedding_mult, residual_mult, logits_scaling = 12.0, 0.22, 16.0
    mup_base = 16
    # Under NeoX mup: output_multiplier = 1 / (mup_output_temp * (hidden_size / mup_base)).
    # Choose mup_output_temp so output_multiplier == 1 / logits_scaling.
    mup_output_temp = logits_scaling / (hidden_size / mup_base)

    args = _args(
        hidden_size=hidden_size,
        intermediate_size=3 * hidden_size,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        padded_vocab_size=VOCAB,
        pos_emb="rotary",
        rotary_pct=1,
        norm="rmsnorm",
        rms_norm_epsilon=1e-5,
        activation="swiglu",
        use_bias_in_norms=False,
        use_bias_in_attn_linear="none",
        use_bias_in_mlp=False,
        no_weight_tying=False,
        parameterization="mup",
        mup_base_hidden_size=mup_base,
        mup_output_temp=mup_output_temp,
        embedding_multiplier=embedding_mult,
        residual_branch_multiplier=residual_mult,
    )

    emb = _embedding(monkeypatch, args, cls=EmbeddingPipe, seed=0)
    torch.manual_seed(1)
    layer = ParallelTransformerLayer(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
        rotary=True,
    ).eval()
    final_norm = RMSNorm(hidden_size, eps=1e-5).eval()
    for mod in (layer, final_norm):
        for name, p in mod.named_parameters():
            if "norm" in name or name == "scale":
                p.data.normal_()

    ffn = layer.mlp.linear2.weight.shape[1]
    config = GraniteConfig(
        vocab_size=VOCAB,
        hidden_size=hidden_size,
        intermediate_size=ffn,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        num_hidden_layers=1,
        max_position_embeddings=SEQ,
        rms_norm_eps=1e-5,
        rope_theta=args.rotary_emb_base,
        tie_word_embeddings=True,
        embedding_multiplier=embedding_mult,
        attention_multiplier=1.0 / head_dim,
        residual_multiplier=residual_mult,
        logits_scaling=logits_scaling,
    )
    config._attn_implementation = "eager"
    hf_model = GraniteForCausalLM(config).eval()

    q, k, v = layer.attention.query_key_value.weight.split(
        [hidden_size, num_kv_heads * head_dim, num_kv_heads * head_dim]
    )
    up, gate = layer.mlp.linear1.weight.chunk(2)
    hf_model.load_state_dict(
        {
            "model.embed_tokens.weight": emb.word_embeddings_weight,
            "model.layers.0.self_attn.q_proj.weight": q,
            "model.layers.0.self_attn.k_proj.weight": k,
            "model.layers.0.self_attn.v_proj.weight": v,
            "model.layers.0.self_attn.o_proj.weight": layer.attention.dense.weight,
            "model.layers.0.mlp.gate_proj.weight": gate,
            "model.layers.0.mlp.up_proj.weight": up,
            "model.layers.0.mlp.down_proj.weight": layer.mlp.linear2.weight,
            "model.layers.0.input_layernorm.weight": layer.input_layernorm.scale,
            "model.layers.0.post_attention_layernorm.weight": layer.post_attention_layernorm.scale,
            "model.norm.weight": final_norm.scale,
            "lm_head.weight": emb.word_embeddings_weight,
        }
    )

    input_ids = torch.randint(0, VOCAB, (2, SEQ))
    position_ids = torch.arange(SEQ).expand(2, SEQ)
    mask = torch.ones(SEQ, SEQ, dtype=torch.bool).triu(1)

    hidden, _ = emb((input_ids, position_ids, mask))
    hidden = layer(hidden.transpose(0, 1), mask).transpose(0, 1)
    hidden = final_norm(hidden)
    neox_logits = parallel_lm_logits(
        hidden * output_multiplier(args),
        emb.word_embeddings_weight,
        parallel_output=False,
    )
    hf_logits = hf_model(input_ids=input_ids, position_ids=position_ids).logits
    torch.testing.assert_close(neox_logits, hf_logits)


@pytest.mark.parametrize("bad_value", [0.0, -1.0, float("nan"), float("inf")])
def test_embedding_multiplier_must_be_finite_and_positive(bad_value):
    with pytest.raises(ValueError, match="embedding_multiplier"):
        _args(embedding_multiplier=bad_value)
