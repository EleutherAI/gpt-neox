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
from types import SimpleNamespace

import pytest
import torch

from megatron import mpu
from megatron.model import parameterization
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import (
    ParallelTransformerLayer,
    _scale_branch,
    _scale_stream,
)
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_hf_llama_to_neox, convert_neox_to_hf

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


def test_scale_helpers_are_identity_at_one():
    t, b = torch.randn(3), torch.randn(3)
    out, bias = _scale_branch(t, b, 1.0)
    assert out is t and bias is b
    assert _scale_branch(t, None, 1.0)[1] is None
    assert _scale_stream(t, 1.0) is t


@pytest.mark.parametrize("layout", LAYOUTS)
@torch.no_grad()
def test_default_is_bit_identical(monkeypatch, layout):
    args = _args(**layout)
    assert args.residual_stream_multiplier == 1.0
    assert args.residual_branch_multiplier == 1.0
    layer = _layer(monkeypatch, args)
    x, mask = _inputs(args)
    torch.testing.assert_close(
        layer(x, mask), _reference(layer, x, mask, 1.0, 1.0), rtol=0, atol=0
    )


# Powers of two, so scaling before or after adding the bias is exact and the
# comparison can be bitwise
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "stream,branch", [(1.0, 0.25), (0.5, 1.0), (0.5, 0.125), (2.0, 4.0)]
)
@torch.no_grad()
def test_skip_and_branch_are_scaled_exactly(monkeypatch, layout, stream, branch):
    args = _args(
        residual_stream_multiplier=stream, residual_branch_multiplier=branch, **layout
    )
    layer = _layer(monkeypatch, args)
    x, mask = _inputs(args)
    torch.testing.assert_close(
        layer(x, mask), _reference(layer, x, mask, stream, branch), rtol=0, atol=0
    )


@pytest.mark.parametrize("layout", LAYOUTS[:2])
@torch.no_grad()
def test_granite_branch_multiplier(monkeypatch, layout):
    args = _args(residual_branch_multiplier=0.22, **layout)
    layer = _layer(monkeypatch, args)
    x, mask = _inputs(args)
    torch.testing.assert_close(layer(x, mask), _reference(layer, x, mask, 1.0, 0.22))


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_composes_with_completep_depth_multiplier(alpha):
    common = dict(
        num_layers=4,
        mup_base_hidden_size=16,
        mup_base_num_layers=1,
        completep_alpha=alpha,
        residual_branch_multiplier=0.5,
    )
    args = _args(parameterization="completep", **common)
    assert parameterization.residual_branch_multiplier(args) == 0.5 * 4**-alpha
    # The depth rule only applies under completep
    for name in ("sp", "mup"):
        args = _args(parameterization=name, **common)
        assert parameterization.residual_branch_multiplier(args) == 0.5


@torch.no_grad()
def test_completep_layer_matches_mup_with_folded_multiplier(monkeypatch):
    # completep with depth 4 and alpha 1 multiplies the branches by 0.5 * 4 ** -1. mup has
    # the same forward pass apart from that depth multiplier, so folding it into
    # residual_branch_multiplier must give the same layer.
    shared = dict(num_layers=4, mup_base_hidden_size=16, residual_stream_multiplier=0.5)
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
    assert completep.residual_branch_multiplier == mup.residual_branch_multiplier
    mup.load_state_dict(completep.state_dict())
    x, mask = _inputs(completep.neox_args)
    torch.testing.assert_close(completep(x, mask), mup(x, mask), rtol=0, atol=0)


@pytest.mark.parametrize(
    "name", ["residual_stream_multiplier", "residual_branch_multiplier"]
)
@pytest.mark.parametrize("value", [0.0, -0.22])
def test_multipliers_must_be_positive(name, value):
    with pytest.raises(ValueError, match=f"{name} must be greater than zero"):
        _args(**{name: value})


def test_multipliers_reject_layers_they_do_not_reach():
    with pytest.raises(
        ValueError, match="Unsupported layer types in attention_config: gmlp"
    ):
        _args(
            num_layers=2,
            attention_config=[[["global"], 1], [["gmlp"], 1]],
            residual_branch_multiplier=0.22,
        )
    # The defaults do not change those layers, so they stay allowed
    _args(num_layers=2, attention_config=[[["global"], 1], [["gmlp"], 1]])


# Granite 3.0 8B's HF multipliers: muP with base width 256 and a residual
# multiplier of 0.22
GRANITE_3_8B_HF = {
    "embedding_multiplier": 12.0,
    "attention_multiplier": 0.0078125,
    "residual_multiplier": 0.22,
    "logits_scaling": 16.0,
}


def test_import_reports_granite_multipliers_as_neox_args():
    hf_config = SimpleNamespace(
        hidden_size=4096, num_attention_heads=32, **GRANITE_3_8B_HF
    )
    assert convert_hf_llama_to_neox.granite_neox_args(hf_config) == {
        "parameterization": "mup",
        "mup_base_hidden_size": 256,
        "mup_embedding_mult": 12.0,
        "mup_attn_temp": 1.0,
        "mup_output_temp": 1.0,
        "residual_branch_multiplier": 0.22,
    }
    # Standard multipliers need no mup
    hf_config = SimpleNamespace(
        hidden_size=64,
        num_attention_heads=4,
        embedding_multiplier=1.0,
        attention_multiplier=0.25,
        residual_multiplier=0.263,
        logits_scaling=1.0,
    )
    assert convert_hf_llama_to_neox.granite_neox_args(hf_config) == {
        "residual_branch_multiplier": 0.263
    }


@pytest.mark.parametrize(
    "architecture,norm",
    [("neox", "layernorm"), ("llama", "rmsnorm"), ("mistral", "rmsnorm")],
)
@pytest.mark.parametrize(
    "name", ["residual_stream_multiplier", "residual_branch_multiplier"]
)
def test_export_rejects_residual_multipliers(tmp_path, architecture, norm, name):
    config = {
        "num-layers": 2,
        "hidden-size": 64,
        "num-attention-heads": 4,
        "max-position-embeddings": 16,
        "model-parallel-size": 1,
        "tokenizer-type": "CharLevelTokenizer",
        "norm": norm,
        name.replace("_", "-"): 0.22,
    }
    with pytest.raises(NotImplementedError, match=f"sets {name} to 0.22"):
        convert_neox_to_hf.convert(
            str(tmp_path), config, str(tmp_path), architecture=architecture
        )


def _granite():
    """transformers' Granite classes, which need transformers>=4.45."""
    granite = pytest.importorskip(
        "transformers.models.granite.modeling_granite",
        reason="Granite needs transformers>=4.45",
    )
    from transformers import GraniteConfig

    return GraniteConfig, granite


@pytest.mark.parametrize(
    "residual_multiplier,hidden_size", [(0.22, 64), (0.263, 32)], ids=["0.22", "0.263"]
)
@torch.no_grad()
def test_layer_matches_hf_granite_decoder_layer(
    monkeypatch, residual_multiplier, hidden_size
):
    GraniteConfig, granite = _granite()
    num_heads, num_kv_heads = 4, 2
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
