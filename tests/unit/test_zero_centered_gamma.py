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

"""zero_centered_gamma (LayerNorm1p / zero-centered RMSNorm)."""

from contextlib import nullcontext
from functools import partial
import sys
import types

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.norms import LayerNorm1p, RMSNorm, get_norm
from megatron.model.transformer import ParallelTransformerLayer
from megatron.model.utils import get_params_for_weight_decay_optimization
from megatron.neox_arguments import NeoXArgs

pytestmark = pytest.mark.cpu

DIM = 32
SEQ = 6


def _args(**overrides):
    kwargs = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=DIM,
        intermediate_size=3 * DIM,
        num_attention_heads=4,
        seq_length=SEQ,
        max_position_embeddings=SEQ,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    kwargs.update(overrides)
    return NeoXArgs(**kwargs)


@pytest.mark.parametrize("norm_name", ["layernorm", "rmsnorm"])
@pytest.mark.parametrize("use_bias", [True, False])
@torch.no_grad()
def test_zero_centered_init_and_equivalence(norm_name, use_bias):
    if norm_name == "rmsnorm" and not use_bias:
        pass
    args_std = _args(
        norm=norm_name, use_bias_in_norms=use_bias, zero_centered_gamma=False
    )
    args_zc = _args(
        norm=norm_name, use_bias_in_norms=use_bias, zero_centered_gamma=True
    )

    std_cls, eps = get_norm(args_std)
    zc_cls, eps_zc = get_norm(args_zc)
    assert eps == eps_zc

    std_norm = std_cls(DIM, eps=eps)
    zc_norm = zc_cls(DIM, eps=eps)

    # Freshly initialized zero-centered norm has weight 0 and matches identity scale.
    zc_param = zc_norm.weight if norm_name == "layernorm" else zc_norm.scale
    std_param = std_norm.weight if norm_name == "layernorm" else std_norm.scale
    assert torch.equal(zc_param, torch.zeros_like(zc_param))
    assert torch.equal(std_param, torch.ones_like(std_param))

    torch.manual_seed(0)
    x = torch.randn(2, SEQ, DIM)
    torch.testing.assert_close(zc_norm(x), std_norm(x), rtol=0, atol=0)

    # Arbitrary offset w matches standard norm with weight (1 + w).
    offset = torch.randn(DIM) * 0.25
    zc_param.copy_(offset)
    std_param.copy_(offset + 1.0)
    if norm_name == "layernorm" and use_bias:
        bias = torch.randn(DIM) * 0.1
        zc_norm.bias.copy_(bias)
        std_norm.bias.copy_(bias)

    torch.testing.assert_close(zc_norm(x), std_norm(x))


def test_gradients_match_standard_norm():
    torch.manual_seed(1)
    offset = torch.randn(DIM) * 0.2
    x_std = torch.randn(2, SEQ, DIM, requires_grad=True)
    x_zc = x_std.detach().clone().requires_grad_(True)

    for std_norm, zc_norm, pname in [
        (torch.nn.LayerNorm(DIM, eps=1e-5), LayerNorm1p(DIM, eps=1e-5), "weight"),
        (
            RMSNorm(DIM, eps=1e-6),
            RMSNorm(DIM, eps=1e-6, zero_centered_gamma=True),
            "scale",
        ),
    ]:
        with torch.no_grad():
            getattr(zc_norm, pname).copy_(offset)
            getattr(std_norm, pname).copy_(offset + 1.0)
        x_std.grad = None
        x_zc.grad = None
        std_norm(x_std).pow(2).mean().backward()
        zc_norm(x_zc).pow(2).mean().backward()
        torch.testing.assert_close(x_zc.grad, x_std.grad)
        torch.testing.assert_close(
            getattr(zc_norm, pname).grad, getattr(std_norm, pname).grad
        )


def test_fused_and_te_norm_wiring(monkeypatch):
    # Verify fused and TE get_norm factories wire the 1p / zero_centered_gamma
    # flags without requiring Apex or Transformer Engine to be installed.
    class _FakeFusedLN:
        def __init__(self, *a, apply_layernorm_1p=False, **kw):
            self.apply_layernorm_1p = apply_layernorm_1p

    class _FakeFusedRMS:
        def __init__(self, *a, apply_rmsnorm_1p=False, **kw):
            self.apply_rmsnorm_1p = apply_rmsnorm_1p

    class _FakeTELN:
        def __init__(self, *a, zero_centered_gamma=False, **kw):
            self.zero_centered_gamma = zero_centered_gamma

    class _FakeTERMS:
        def __init__(self, *a, zero_centered_gamma=False, **kw):
            self.zero_centered_gamma = zero_centered_gamma

    fake_fused = types.ModuleType("megatron.model.fused_layer_norm")
    fake_fused.MixedFusedLayerNorm = _FakeFusedLN
    fake_fused.MixedFusedRMSNorm = _FakeFusedRMS
    monkeypatch.setitem(sys.modules, "megatron.model.fused_layer_norm", fake_fused)

    fake_te = types.ModuleType("megatron.model.transformer_engine")
    fake_te.TELayerNorm = _FakeTELN
    fake_te.TERMSNorm = _FakeTERMS
    monkeypatch.setitem(sys.modules, "megatron.model.transformer_engine", fake_te)

    for norm_name, extra, attr in [
        ("layernorm", dict(layernorm_fusion=True), "apply_layernorm_1p"),
        ("rmsnorm", dict(rmsnorm_fusion=True), "apply_rmsnorm_1p"),
        ("te_layernorm", dict(), "zero_centered_gamma"),
        ("te_rmsnorm", dict(), "zero_centered_gamma"),
    ]:
        cls_zc, _ = get_norm(_args(norm=norm_name, zero_centered_gamma=True, **extra))
        assert isinstance(cls_zc, partial)
        assert getattr(cls_zc(DIM), attr) is True

        cls_std, _ = get_norm(_args(norm=norm_name, zero_centered_gamma=False, **extra))
        assert getattr(cls_std(DIM), attr) is False


def test_qk_norm_keeps_standard_one_centered_weights(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)

    args = _args(
        norm="layernorm",
        zero_centered_gamma=True,
        use_qk_norm=True,
        qk_norm="layernorm",
    )
    layer = ParallelTransformerLayer(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
    )
    assert isinstance(layer.input_layernorm, LayerNorm1p)
    assert isinstance(layer.post_attention_layernorm, LayerNorm1p)
    assert torch.equal(layer.input_layernorm.weight, torch.zeros(DIM))

    # QK norms stay 1-centered (standard LayerNorm, initialized to 1).
    for qk_norm in (layer.attention.q_layernorm, layer.attention.k_layernorm):
        assert not isinstance(qk_norm, LayerNorm1p)
        assert torch.equal(qk_norm.weight, torch.ones_like(qk_norm.weight))


def test_weight_decay_exemption_and_shrink_toward_one():
    ln1p = LayerNorm1p(DIM, eps=1e-5)
    rms1p = RMSNorm(DIM, eps=1e-6, zero_centered_gamma=True)
    container = torch.nn.Sequential(ln1p, rms1p)

    # Default weight_decay_exclude includes "norms" -> both weights exempt.
    wd, no_wd = get_params_for_weight_decay_optimization(
        container, _args(weight_decay=0.1)
    )
    assert wd["params"] == []
    assert len(no_wd["params"]) == 3  # ln1p.weight, ln1p.bias, rms1p.scale

    # When norms ARE decayed, decay shrinks the stored offset toward 0
    # (so effective scale 1 + w shrinks toward 1, not toward 0).
    wd, no_wd = get_params_for_weight_decay_optimization(
        container, _args(weight_decay=0.1, weight_decay_exclude=[])
    )
    wd_ids = {id(p) for p in wd["params"]}
    assert id(ln1p.weight) in wd_ids
    assert id(rms1p.scale) in wd_ids

    with torch.no_grad():
        ln1p.weight.fill_(0.5)  # effective scale 1.5
        rms1p.scale.fill_(-0.2)  # effective scale 0.8
    opt = torch.optim.AdamW([wd], lr=0.1, weight_decay=0.1)
    # Zero gradients isolate pure decoupled weight decay.
    ln1p.weight.grad = torch.zeros_like(ln1p.weight)
    rms1p.scale.grad = torch.zeros_like(rms1p.scale)
    opt.step()

    assert (ln1p.weight < 0.5).all() and (ln1p.weight > 0.0).all()
    assert (rms1p.scale > -0.2).all() and (rms1p.scale < 0.0).all()


@pytest.mark.parametrize(
    "bad_norm", ["non_parametric_layernorm", "non_parametric_rmsnorm", "scalenorm"]
)
def test_zero_centered_gamma_rejects_unsupported_norms(bad_norm):
    with pytest.raises(ValueError, match="zero_centered_gamma"):
        _args(norm=bad_norm, zero_centered_gamma=True)
