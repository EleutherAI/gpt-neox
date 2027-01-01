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

"""residual_stream_multiplier and residual_branch_multiplier:
x = residual_stream_multiplier * x + residual_branch_multiplier * branch(x)."""

from contextlib import nullcontext

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelTransformerLayer
from megatron.neox_arguments import NeoXArgs

pytestmark = pytest.mark.cpu

SEQ = 6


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
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    kwargs.update(overrides)
    return NeoXArgs(**kwargs)


def _layer(monkeypatch, args, seed=0):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so the CPU test needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    torch.manual_seed(seed)
    layer = ParallelTransformerLayer(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
        rotary=args.pos_emb == "rotary",
    )
    # Random norm weights and biases, so a wrong order of scale and bias shows up
    for name, p in layer.named_parameters():
        if "norm" in name or name.endswith("bias"):
            p.data.normal_()
    return layer.eval()


def _inputs(args, batch=2):
    x = torch.randn(SEQ, batch, args.hidden_size)
    mask = torch.ones(SEQ, SEQ, dtype=torch.bool).triu(1)
    return x, mask


def _branch(module, x, mask=None):
    out, bias = module(x, mask) if mask is not None else module(x)
    return out if bias is None else out + bias


def _reference(layer, x, mask, stream, branch):
    """The layer computed by hand, with each skip connection times stream and each
    attention and MLP output (with its bias) times branch."""
    attention = lambda h: _branch(layer.attention, layer.input_layernorm(h), mask)
    if layer.gpt_j_residual:
        mlp = _branch(layer.mlp, layer.post_attention_layernorm(x))
        return stream * x + (branch * attention(x) + branch * mlp)
    h = stream * x + branch * attention(x)
    return stream * h + branch * _branch(layer.mlp, layer.post_attention_layernorm(h))


LAYOUTS = [
    pytest.param(dict(gpt_j_residual=False), id="sequential"),
    pytest.param(dict(gpt_j_residual=True), id="gpt_j"),
    pytest.param(
        dict(
            gpt_j_residual=False, use_bias_in_attn_linear="none", use_bias_in_mlp=False
        ),
        id="sequential-no-bias",
    ),
    pytest.param(
        dict(
            gpt_j_residual=True, use_bias_in_attn_linear="none", use_bias_in_mlp=False
        ),
        id="gpt_j-no-bias",
    ),
]


SCALES = [
    # The defaults, which must leave the layer bit-identical
    pytest.param({}, 1.0, 1.0, id="default"),
    # Unequal, so a swapped multiplier shows up. Powers of two, so scaling before or
    # after adding a bias is exact and the comparison can be bitwise.
    pytest.param(
        dict(residual_stream_multiplier=0.5, residual_branch_multiplier=0.25),
        0.5,
        0.25,
        id="scaled",
    ),
]


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("multipliers,stream,branch", SCALES)
@torch.no_grad()
def test_layer_scales_skip_and_branch(monkeypatch, layout, multipliers, stream, branch):
    args = _args(**multipliers, **layout)
    layer = _layer(monkeypatch, args)
    x, mask = _inputs(args)
    torch.testing.assert_close(
        layer(x, mask), _reference(layer, x, mask, stream, branch), rtol=0, atol=0
    )


@torch.no_grad()
def test_completep_layer_matches_mup_with_folded_multiplier(monkeypatch):
    # completep with depth 4 and alpha 1 multiplies the branches by 0.5 * 4 ** -1. mup has
    # the same forward pass apart from that depth multiplier, so folding it into
    # residual_branch_multiplier must give the same layer.
    shared = dict(num_layers=4, mup_base_hidden_size=16)
    completep = _layer(
        monkeypatch,
        _args(
            parameterization="completep",
            mup_base_num_layers=1,
            residual_branch_multiplier=0.5,
            **shared,
        ),
    )
    mup = _layer(
        monkeypatch,
        _args(parameterization="mup", residual_branch_multiplier=0.125, **shared),
    )
    assert completep.residual_multiplier == mup.residual_multiplier
    mup.load_state_dict(completep.state_dict())
    x, mask = _inputs(completep.neox_args)
    torch.testing.assert_close(completep(x, mask), mup(x, mask), rtol=0, atol=0)


def _granite():
    """transformers' Granite classes, which need transformers>=4.45."""
    granite = pytest.importorskip(
        "transformers.models.granite.modeling_granite",
        reason="Granite needs transformers>=4.45",
    )
    from transformers import GraniteConfig

    return GraniteConfig, granite


@torch.no_grad()
def test_layer_matches_hf_granite_decoder_layer(monkeypatch):
    GraniteConfig, granite = _granite()
    hidden_size, num_heads, num_kv_heads, residual_multiplier = 64, 4, 2, 0.22
    head_dim = hidden_size // num_heads
    args = _args(
        hidden_size=hidden_size,
        intermediate_size=3 * hidden_size,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        pos_emb="rotary",
        rotary_pct=1,
        norm="rmsnorm",
        rms_norm_epsilon=1e-5,
        activation="swiglu",
        use_bias_in_norms=False,
        use_bias_in_attn_linear="none",
        use_bias_in_mlp=False,
        parameterization="mup",
        mup_base_hidden_size=16,
        residual_branch_multiplier=residual_multiplier,
    )
    layer = _layer(monkeypatch, args)

    ffn = layer.mlp.linear2.weight.shape[1]
    config = GraniteConfig(
        hidden_size=hidden_size,
        intermediate_size=ffn,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        num_hidden_layers=1,
        max_position_embeddings=SEQ,
        rms_norm_eps=1e-5,
        rope_theta=args.rotary_emb_base,
        # Granite's muP attention scale, 1 / head_dim, matches NeoX's mup
        attention_multiplier=1.0 / head_dim,
        residual_multiplier=residual_multiplier,
    )
    config._attn_implementation = "eager"
    hf_layer = granite.GraniteDecoderLayer(config, layer_idx=0).eval()

    # The Llama weight mapping: Q, K and V are concatenated under GQA, and linear1 holds
    # the up projection, then the gate projection
    q, k, v = layer.attention.query_key_value.weight.split(
        [hidden_size, num_kv_heads * head_dim, num_kv_heads * head_dim]
    )
    up, gate = layer.mlp.linear1.weight.chunk(2)
    hf_layer.load_state_dict(
        {
            "self_attn.q_proj.weight": q,
            "self_attn.k_proj.weight": k,
            "self_attn.v_proj.weight": v,
            "self_attn.o_proj.weight": layer.attention.dense.weight,
            "mlp.gate_proj.weight": gate,
            "mlp.up_proj.weight": up,
            "mlp.down_proj.weight": layer.mlp.linear2.weight,
            "input_layernorm.weight": layer.input_layernorm.scale,
            "post_attention_layernorm.weight": layer.post_attention_layernorm.scale,
        }
    )

    x, mask = _inputs(args)
    position_ids = torch.arange(SEQ).expand(x.shape[1], SEQ)
    hidden = x.transpose(0, 1)
    causal = torch.zeros(SEQ, SEQ).masked_fill(mask, float("-inf"))
    out = hf_layer(
        hidden,
        attention_mask=causal.expand(x.shape[1], 1, SEQ, SEQ),
        position_ids=position_ids,
        position_embeddings=granite.GraniteRotaryEmbedding(config=config)(
            hidden, position_ids
        ),
    )
    expected = out[0] if isinstance(out, tuple) else out
    torch.testing.assert_close(layer(x, mask).transpose(0, 1), expected)


@pytest.mark.parametrize("mode", ["none", "all", "attention", "mlp"])
def test_learnable_residual_branch_multiplier(monkeypatch, mode):
    from megatron.model.utils import get_params_for_weight_decay_optimization

    base_args = _args(residual_branch_multiplier=0.5)
    mode_args = _args(
        residual_branch_multiplier=0.5,
        learnable_residual_branch_multiplier=mode,
        weight_decay=0.1,
    )
    base_layer = _layer(monkeypatch, base_args)
    layer = _layer(monkeypatch, mode_args)
    expect_attn = mode in ("all", "attention")
    expect_mlp = mode in ("all", "mlp")
    assert isinstance(layer.attention_residual_multiplier, torch.nn.Parameter) is expect_attn
    assert isinstance(layer.mlp_residual_multiplier, torch.nn.Parameter) is expect_mlp

    learned = [
        p
        for p, flag in (
            (layer.attention_residual_multiplier, expect_attn),
            (layer.mlp_residual_multiplier, expect_mlp),
        )
        if flag
    ]
    for p in learned:
        assert p.item() == pytest.approx(0.5)

    x, mask = _inputs(mode_args)
    expected = base_layer(x, mask)
    actual = layer(x, mask)
    torch.testing.assert_close(actual, expected)
    if learned:
        actual.pow(2).mean().backward()
        assert all(p.grad is not None and p.grad.abs().item() > 0 for p in learned)
        wd, no_wd = get_params_for_weight_decay_optimization(layer, mode_args)
        wd_ids = {id(p) for p in wd["params"]}
        no_wd_ids = {id(p) for p in no_wd["params"]}
        assert all(id(p) not in wd_ids and id(p) in no_wd_ids for p in learned)
