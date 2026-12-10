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

import math
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron import mpu
from megatron.checkpointing import check_checkpoint_args, save_ds_checkpoint
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelSelfAttention, _get_attention_scaling
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_hf


HEADS, DIM, SEQ, LAYER = 4, 8, 5, 2
CONFIG = dict(
    global_num_gpus=1,
    model_parallel_size=1,
    train_micro_batch_size_per_gpu=1,
    use_cpu_initialization=True,
    num_layers=LAYER + 1,
    hidden_size=HEADS * DIM,
    num_attention_heads=HEADS,
    seq_length=SEQ,
    max_position_embeddings=SEQ,
    attention_dropout=0.0,
    use_bias_in_attn_linear="none",
    tokenizer_type="CharLevelTokenizer",
)


def _args(**updates):
    return NeoXArgs.from_dict({**CONFIG, **updates})


def _attention(monkeypatch, args, module=ParallelSelfAttention):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Dropout is off, so the CPU path needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    init = torch.nn.init.xavier_uniform_
    return module(args, gpt2_attention_mask_func, init, init, LAYER)


def _qkv(device="cpu", dtype=torch.float32, dim=DIM):
    generator = torch.Generator(device=device).manual_seed(1234)
    return tuple(
        torch.randn(SEQ, 2, HEADS, dim, device=device, dtype=dtype, generator=generator)
        for _ in range(3)
    )


def _reference(q, k, v, mask, scale):
    scores = torch.einsum("qbnh,kbnh->bnqk", q.float(), k.float()) * scale
    probs = scores.masked_fill(mask, -torch.inf).softmax(-1)
    return torch.einsum("bnqk,kbnh->bnqh", probs, v.float())


@pytest.mark.cpu
@pytest.mark.parametrize(
    "scale,layer_scaling", [(None, False), (None, True), (1, False), (1 / 12, True)]
)
def test_global_attention_scale(monkeypatch, scale, layer_scaling):
    args = _args(
        attention_softmax_scale=scale, apply_query_key_layer_scaling=layer_scaling
    )
    layer = _attention(monkeypatch, args)
    effective = DIM**-0.5 if scale is None else scale
    coefficient = LAYER if layer_scaling else None
    assert layer.scale_mask_softmax.scale == coefficient
    assert layer.norm_factor == pytest.approx((coefficient or 1) / effective)
    assert layer.flash_softmax_scale == scale
    if scale is not None:
        assert isinstance(layer.flash_softmax_scale, float)

    q, k, v = _qkv()
    mask = torch.ones(SEQ, SEQ, dtype=torch.bool).triu(1)
    torch.testing.assert_close(
        layer.attention(q, k, v, None, mask), _reference(q, k, v, mask, effective)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_flash_attention_scale(monkeypatch):
    pytest.importorskip("flash_attn")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("FlashAttention 2 requires Ampere or newer")
    scale = 1 / 12
    layer = _attention(
        monkeypatch,
        _args(attention_config=[[["flash"], "all"]], attention_softmax_scale=scale),
    )
    q, k, v = _qkv("cuda", torch.float16)
    mask = torch.ones(SEQ, SEQ, device="cuda", dtype=torch.bool).triu(1)
    expected = _reference(q, k, v, mask, scale)
    # Training and evaluation dispatch to different FlashAttention kernels.
    for training in (True, False):
        layer.train(training)
        torch.testing.assert_close(
            layer.flash_attention(q, k, v).float(), expected, atol=0.002, rtol=0.002
        )
    # Pack the same two sequences into a single stream, keeping their causal masks separate.
    packed = [t.transpose(0, 1).reshape(2 * SEQ, 1, HEADS, DIM) for t in (q, k, v)]
    edges = torch.tensor([0, SEQ, 2 * SEQ], device=q.device, dtype=torch.int32)
    actual = layer.flash_attention(*packed, cu_seqlens=edges, max_seqlen=SEQ)
    expected = expected.transpose(0, 1).reshape(1, HEADS, 2 * SEQ, DIM)
    torch.testing.assert_close(actual.float(), expected, atol=0.002, rtol=0.002)


@pytest.mark.cpu
@pytest.mark.parametrize("scale", [0, -0.1, float("inf"), float("nan")])
def test_invalid_attention_scale(scale):
    with pytest.raises(ValueError, match="finite number greater than zero"):
        _args(attention_softmax_scale=scale)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "parameterization,temp,layer_scaling",
    [("mup", 1.0, False), ("completep", 2.0, True)],
)
def test_parameterization_owns_attention_scale(
    monkeypatch, parameterization, temp, layer_scaling
):
    config = dict(
        parameterization=parameterization,
        mup_base_hidden_size=32,
        mup_base_num_layers=2,
        mup_attn_temp=temp,
        apply_query_key_layer_scaling=layer_scaling,
        optimizer={"type": "adam", "params": {"lr": 0.001}},
    )
    args = _args(**config)
    assert _attention(monkeypatch, args).flash_softmax_scale == 1 / (temp * DIM)
    check_checkpoint_args(args, {"attention_softmax_scale": None})
    with pytest.raises(ValueError, match="attention_softmax_scale mismatch"):
        check_checkpoint_args(args, {"attention_softmax_scale": 1.0})
    with pytest.raises(ValueError, match=f"parameterization: {parameterization}"):
        _args(**config, attention_softmax_scale=1.0)


@pytest.mark.cpu
def test_scaling_helper_rejects_mup_override():
    with pytest.raises(ValueError, match="not supported with mup"):
        _get_attention_scaling(
            DIM, LAYER, False, True, 1.0, attention_softmax_scale=1.0
        )


@pytest.mark.cpu
@pytest.mark.parametrize(
    "configured,stored,equivalent,mismatches",
    [
        (None, 128**-0.5, 1 / math.sqrt(128), (1.0,)),
        (1.0, 1.0, 1.0, (None, 0.5)),
    ],
    ids=["implicit-default", "custom"],
)
def test_checkpoint_scale(monkeypatch, configured, stored, equivalent, mismatches):
    args = _args(
        hidden_size=128 * HEADS, attention_softmax_scale=configured, no_save_rng=True
    )
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    model = Mock()
    save_ds_checkpoint(2, model, args)
    saved = model.save_checkpoint.call_args.kwargs["client_state"]["args"]
    assert saved["attention_softmax_scale"] == stored
    args.attention_softmax_scale = equivalent
    check_checkpoint_args(args, saved)
    for wrong in mismatches:
        args.attention_softmax_scale = wrong
        with pytest.raises(ValueError, match="attention_softmax_scale mismatch"):
            check_checkpoint_args(args, saved)

    del saved["attention_softmax_scale"]
    args.attention_softmax_scale = configured
    check_checkpoint_args(args, saved)


@pytest.mark.cpu
@pytest.mark.parametrize("architecture", ["neox", "llama", "mistral"])
def test_export_rejects_unsupported_config_scale(architecture):
    with pytest.raises(NotImplementedError, match="Config attention_softmax_scale=1.0"):
        convert_neox_to_hf.create_config(
            dict(CONFIG, attention_softmax_scale=1.0), architecture=architecture
        )


@pytest.mark.cpu
@pytest.mark.parametrize(
    "sequential,overrides",
    [(True, {}), (False, {"attention-softmax-scale": DIM**-0.5})],
)
def test_export_checks_checkpoint_even_with_compatible_yaml(
    tmp_path, sequential, overrides
):
    # A missing or explicitly default YAML scale must not hide the saved custom scale.
    torch.save(
        {"args": {"attention_softmax_scale": 1.0}},
        tmp_path / "mp_rank_00_model_states.pt",
    )
    with pytest.raises(
        NotImplementedError, match="Checkpoint attention_softmax_scale=1.0"
    ):
        convert_neox_to_hf.convert(
            tmp_path,
            {**CONFIG, **overrides},
            tmp_path / "hf",
            sequential=sequential,
        )
    assert not (tmp_path / "hf").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.no_grad()
def test_te_softmax_scale_matches_dot_product_attention_init(monkeypatch):
    pytest.importorskip("transformer_engine")
    from megatron.model import transformer_engine as neox_te

    monkeypatch.setattr(neox_te, "get_tensor_model_parallel_group", lambda: None)
    qkv = _qkv("cuda", torch.bfloat16, dim=64)

    def output(scale):
        args = _args(
            hidden_size=HEADS * 64,
            te_mha=True,
            precision="bfloat16",
            attention_softmax_scale=scale,
        )
        layer = _attention(monkeypatch, args, neox_te.TEMultiheadAttention)
        return layer.core_attention(*qkv)

    reference = neox_te.te.pytorch.DotProductAttention(
        HEADS,
        64,
        attention_dropout=0.0,
        qkv_format="sbhd",
        attn_mask_type="causal",
        softmax_scale=1 / 12,
    )
    actual = output(1 / 12)
    torch.testing.assert_close(actual, reference(*qkv))
    assert not torch.allclose(actual, output(None))


def test_te_softmax_scale_backend_layout():
    pytest.importorskip("transformer_engine")
    from megatron.model.transformer_engine import _set_te_softmax_scale

    # Newer TE versions also use the scale on the parent to select a backend.
    backends = {
        name: SimpleNamespace(softmax_scale=None)
        for name in ("flash_attention", "fused_attention", "unfused_attention")
    }
    core = SimpleNamespace(softmax_scale=None, **backends)
    _set_te_softmax_scale(core, 1.0)
    assert all(module.softmax_scale == 1.0 for module in (core, *backends.values()))
    del core.fused_attention
    with pytest.raises(NotImplementedError, match="Transformer Engine version"):
        _set_te_softmax_scale(core, 1.0)
