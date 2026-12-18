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
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import megatron.model.transformer as transformer
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import _validate_norm_placement

pytestmark = pytest.mark.cpu

PLACEMENTS = (
    "pre_norm",
    "post_norm_outside_residual",
    "post_norm_inside_residual",
)


def arg_config(**overrides):
    config = dict(
        num_layers=1,
        hidden_size=4,
        num_attention_heads=2,
        max_position_embeddings=16,
        seq_length=8,
        train_micro_batch_size_per_gpu=1,
        lr=1.0e-3,
        global_num_gpus=1,
    )
    config.update(overrides)
    return config


def test_norm_placement_defaults_to_pre_norm():
    assert NeoXArgs.from_dict(arg_config()).norm_placement == "pre_norm"


@pytest.mark.parametrize("placement", PLACEMENTS)
def test_norm_placement_config(placement):
    args = NeoXArgs.from_dict(arg_config(norm_placement=placement))
    assert args.norm_placement == placement


def test_invalid_norm_placement():
    with pytest.raises(ValueError, match="Invalid norm_placement"):
        _validate_norm_placement("post_norm", False, False)


@pytest.mark.parametrize(
    "placement,option",
    (
        ("post_norm_outside_residual", "gpt_j_residual"),
        ("post_norm_outside_residual", "te_layernorm_mlp"),
        ("post_norm_inside_residual", "te_layernorm_mlp"),
    ),
)
def test_post_norm_rejects_incompatible_configuration(placement, option):
    with pytest.raises(ValueError, match=option + "=False"):
        NeoXArgs.from_dict(arg_config(norm_placement=placement, **{option: True}))

    # Direct layer construction must reject these before allocating parameters.
    args = SimpleNamespace(
        norm_placement=placement,
        gpt_j_residual=option == "gpt_j_residual",
        te_layernorm_mlp=option == "te_layernorm_mlp",
    )
    with pytest.raises(ValueError, match=option + "=False"):
        transformer.ParallelTransformerLayer(args, None, None, None, 1)


@pytest.mark.parametrize("gpt_j_residual", (False, True))
@pytest.mark.parametrize("te_layernorm_mlp", (False, True))
def test_pre_norm_accepts_existing_residual_and_mlp_options(
    gpt_j_residual, te_layernorm_mlp
):
    _validate_norm_placement("pre_norm", gpt_j_residual, te_layernorm_mlp)


class Projection(torch.nn.Module):
    """Small CPU sublayer exposing the same deferred-bias interface as NeoX."""

    def __init__(self, neox_args, use_bias=None, **kwargs):
        super().__init__()
        self.parallel_output = kwargs.get("parallel_output", False)
        self.weight = torch.nn.Parameter(
            torch.tensor(
                [
                    [0.2, -0.3, 0.5, 0.7],
                    [-0.4, 0.6, 0.1, -0.2],
                    [0.8, 0.3, -0.7, 0.4],
                    [0.1, -0.5, 0.2, 0.6],
                ]
            )
        )
        self.bias = (
            torch.nn.Parameter(torch.tensor([0.3, -0.2, 0.5, 0.1]))
            if (neox_args.use_bias_in_mlp if use_bias is None else use_bias)
            else None
        )

    def forward(self, x):
        return torch.tanh(F.linear(x, self.weight)), self.bias


class Attention(Projection):
    def __init__(self, neox_args, use_cache=False, **kwargs):
        super().__init__(
            neox_args,
            use_bias=neox_args.use_bias_in_attn_linear == "all",
            **kwargs,
        )
        self.use_cache = use_cache
        self.seen_past = []

    def forward(self, x, attention_mask, layer_past=None, **kwargs):
        self.seen_past.append(layer_past)
        self.packed_metadata = kwargs
        output, bias = super().forward(x)
        if self.use_cache:
            return (output, ("present", len(self.seen_past))), bias
        return output, bias


def make_layer(monkeypatch, placement, norm="layernorm", pipe=False, **overrides):
    monkeypatch.setattr(transformer, "ParallelSelfAttention", Attention)
    monkeypatch.setattr(transformer, "ParallelMLP", Projection)
    monkeypatch.setattr(
        transformer.mpu.mappings, "reduce_from_model_parallel_region", lambda x: x
    )
    args = arg_config(
        norm=norm,
        norm_placement=placement,
        hidden_dropout=0.0,
        **overrides,
    )
    # Use the real model defaults without requiring a distributed process group.
    args = NeoXArgs.from_dict(args)
    layer_class = (
        transformer.ParallelTransformerLayerPipe
        if pipe
        else transformer.ParallelTransformerLayer
    )
    return layer_class(args, None, None, None, 0)


def reference_forward(layer, x):
    """Explicit sublayer equations, independent of the implementation helpers."""
    placement = layer.norm_placement
    for sublayer, norm in (
        (lambda value: layer.attention(value, None), layer.input_layernorm),
        (layer.mlp, layer.post_attention_layernorm),
    ):
        residual = x
        output, bias = sublayer(norm(x) if placement == "pre_norm" else x)
        if bias is not None:
            output = output + bias
        if placement == "post_norm_inside_residual":
            output = norm(output)
        x = residual + F.dropout(
            output, p=layer.hidden_dropout, training=layer.training
        )
        if placement == "post_norm_outside_residual":
            x = norm(x)
    return x


def assert_close(actual, expected):
    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, rtol=1.0e-5, atol=1.0e-6)


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("norm", ("layernorm", "rmsnorm"))
@pytest.mark.parametrize("with_bias", (False, True))
@pytest.mark.parametrize("fused", (False, True))
def test_norm_placement_forward_and_backward(
    monkeypatch, placement, norm, with_bias, fused
):
    layer = make_layer(
        monkeypatch,
        placement,
        norm=norm,
        use_bias_in_mlp=with_bias,
        use_bias_in_attn_linear=with_bias,
        bias_dropout_fusion=fused,
    )
    reference = copy.deepcopy(layer)
    x = torch.tensor([[[0.2, -0.5, 1.3, 0.7]]], requires_grad=True)
    reference_x = x.detach().clone().requires_grad_(True)
    output = layer(x, None)
    expected = reference_forward(reference, reference_x)
    assert_close(output, expected)

    coefficients = torch.tensor([[[0.7, -0.4, 0.3, 1.2]]])
    (output * coefficients).sum().backward()
    (expected * coefficients).sum().backward()
    assert_close(x.grad, reference_x.grad)
    for (name, parameter), (reference_name, reference_parameter) in zip(
        layer.named_parameters(), reference.named_parameters()
    ):
        assert name == reference_name
        assert_close(parameter.grad, reference_parameter.grad)


@pytest.mark.parametrize("placement", PLACEMENTS[1:])
@pytest.mark.parametrize("with_bias", (False, True))
@pytest.mark.parametrize("fused", (False, True))
@pytest.mark.parametrize("training", (False, True))
def test_post_norm_dropout(monkeypatch, placement, with_bias, fused, training):
    layer = make_layer(
        monkeypatch,
        placement,
        use_bias_in_mlp=with_bias,
        use_bias_in_attn_linear=with_bias,
        bias_dropout_fusion=fused,
    )
    layer.hidden_dropout = 0.4
    layer.train(training)
    x = torch.arange(24, dtype=torch.float32).view(3, 2, 4) / 10.0
    torch.manual_seed(17)
    output = layer(x, None)
    torch.manual_seed(17)
    expected = reference_forward(layer, x)
    assert_close(output, expected)


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize("pipe", (False, True))
def test_norm_placement_cache_and_pipeline(monkeypatch, placement, pipe):
    layer = make_layer(monkeypatch, placement, pipe=pipe)
    layer.use_cache = layer.attention.use_cache = True
    x = torch.tensor([[[0.2, -0.5, 1.3, 0.7]]])
    mask = torch.zeros(1, 1, 1, 1, dtype=torch.bool)

    if pipe:
        output, output_mask = layer((x, mask))
        assert output_mask is mask
        layer((x, mask))
        assert layer.attention.seen_past == [None, ("present", 1)]
    else:
        output = layer(x, mask, layer_past=("explicit",))
        layer(x, mask)
        layer(x, mask, layer_past=("override",))
        assert layer.attention.seen_past == [
            ("explicit",),
            ("present", 1),
            ("override",),
        ]
    assert output.shape == x.shape
    assert layer.layer_past == ("present", len(layer.attention.seen_past))


@pytest.mark.parametrize("tied", (False, True))
@pytest.mark.parametrize("with_bias", (False, True))
def test_pre_norm_parallel_residual_is_preserved(monkeypatch, tied, with_bias):
    layer = make_layer(
        monkeypatch,
        "pre_norm",
        gpt_j_residual=True,
        gpt_j_tied=tied,
        use_bias_in_mlp=with_bias,
        use_bias_in_attn_linear=with_bias,
    )
    x = torch.tensor([[[0.2, -0.5, 1.3, 0.7]]])
    attention, attention_bias = layer.attention(layer.input_layernorm(x), None)
    mlp_input = layer.input_layernorm(x) if tied else layer.post_attention_layernorm(x)
    mlp, mlp_bias = layer.mlp(mlp_input)
    if attention_bias is not None:
        attention = attention + attention_bias
    if mlp_bias is not None:
        mlp = mlp + mlp_bias
    assert_close(layer(x, None), x + attention + mlp)


def test_norm_placement_preserves_checkpoint_keys(monkeypatch):
    state = make_layer(monkeypatch, "pre_norm").state_dict()
    for placement in PLACEMENTS[1:]:
        layer = make_layer(monkeypatch, placement)
        assert set(layer.state_dict()) == set(state)
        layer.load_state_dict(state, strict=True)


@pytest.mark.parametrize("placement", (*PLACEMENTS[1:], "sandwich_norm"))
@pytest.mark.parametrize("kind", ("mamba", "rwkv", "gmlp", "amlp"))
def test_nondefault_placement_rejects_mixed_blocks(placement, kind):
    with pytest.raises(ValueError, match="global/flash"):
        NeoXArgs.from_dict(
            arg_config(
                num_layers=2,
                norm_placement=placement,
                attention_config=[[["global", kind], 1]],
                hidden_dropout=0.0,
            )
        )


@pytest.mark.parametrize("placement", ("post_norm_inside_residual", "sandwich_norm"))
def test_output_norm_rejects_moe_with_sharded_tokens(placement):
    with pytest.raises(ValueError, match="sequence_parallel=False"):
        NeoXArgs.from_dict(
            arg_config(
                norm_placement=placement,
                moe_num_experts=2,
                sequence_parallel=True,
                global_num_gpus=2,
                model_parallel_size=2,
            )
        )


@pytest.mark.parametrize(
    "placement,parallel",
    [
        ("post_norm_outside_residual", False),
        ("post_norm_inside_residual", False),
        ("post_norm_inside_residual", True),
        ("sandwich_norm", False),
        ("sandwich_norm", True),
    ],
)
@pytest.mark.parametrize("norm", ("layernorm", "rmsnorm"))
def test_output_norm_after_combined_moe(monkeypatch, placement, parallel, norm):
    """CPU stand-in for the aggregated expert output; normalize after mixing."""

    class Mixture(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.expert1 = torch.nn.Linear(4, 4, bias=False)
            self.expert2 = torch.nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return 0.25 * self.expert1(x) + 0.75 * self.expert2(x), None

    moe = ModuleType("megatron.model.moe")
    moe.ParallelDroplessMoE = Mixture
    monkeypatch.setitem(sys.modules, "megatron.model.moe", moe)
    layer = make_layer(
        monkeypatch, placement, norm=norm, gpt_j_residual=parallel,
        moe_num_experts=2, moe_layer_indices=[0],
    )
    ref = copy.deepcopy(layer)
    x = torch.linspace(-1, 1, 24).view(3, 2, 4).requires_grad_(True)
    y = x.detach().clone().requires_grad_(True)
    actual = layer(x, None)
    a, ab = ref.attention(ref.input_layernorm(y) if ref.sandwich_norm else y, None)
    if ab is not None:
        a = a + ab
    if placement == "post_norm_outside_residual":
        residual = ref.input_layernorm(y + a)
    else:
        attention_norm = (
            ref.attention_output_layernorm if ref.sandwich_norm else ref.input_layernorm
        )
        residual = y + attention_norm(a)
    mlp_input = y if parallel else residual
    if ref.sandwich_norm:
        mlp_input = ref.post_attention_layernorm(mlp_input)
    m, _ = ref.mlp(mlp_input)
    if placement == "post_norm_outside_residual":
        expected = ref.post_attention_layernorm(residual + m)
    else:
        mlp_norm = (
            ref.mlp_output_layernorm
            if ref.sandwich_norm
            else ref.post_attention_layernorm
        )
        expected = residual + mlp_norm(m)
    assert_close(actual, expected)
    coefficient = torch.linspace(0.1, 1, 24).view_as(actual)
    (actual * coefficient).sum().backward()
    (expected * coefficient).sum().backward()
    assert_close(x.grad, y.grad)
    for a, b in zip(layer.parameters(), ref.parameters()):
        assert_close(a.grad, b.grad)


@pytest.mark.parametrize("placement", ("post_norm_inside_residual", "sandwich_norm"))
@pytest.mark.parametrize("with_bias", (False, True))
def test_parallel_output_norm_residual_scaling(monkeypatch, placement, with_bias):
    layer = make_layer(
        monkeypatch, placement, gpt_j_residual=True,
        norm="rmsnorm", use_bias_in_attn_linear=with_bias, use_bias_in_mlp=with_bias,
        residual_stream_multiplier=1.3, residual_branch_multiplier=0.4,
    )
    x = torch.tensor([[[0.2, -0.5, 1.3, 0.7]]])
    a, ab = layer.attention(layer.input_layernorm(x) if layer.sandwich_norm else x, None)
    m, mb = layer.mlp(layer.post_attention_layernorm(x) if layer.sandwich_norm else x)
    a = a if ab is None else a + ab
    m = m if mb is None else m + mb
    a = (layer.attention_output_layernorm if layer.sandwich_norm else layer.input_layernorm)(a)
    m = (layer.mlp_output_layernorm if layer.sandwich_norm else layer.post_attention_layernorm)(m)
    assert not hasattr(layer, "reduce")
    assert layer.attention.parallel_output is False
    assert layer.mlp.parallel_output is False
    assert_close(layer(x, None), 1.3 * x + 0.4 * (a + m))


@pytest.mark.parametrize("placement", (*PLACEMENTS[1:], "sandwich_norm"))
def test_output_norm_preserves_packed_metadata(monkeypatch, placement):
    layer = make_layer(monkeypatch, placement, pipe=True)
    x = torch.randn(4, 1, 4)
    cu, n, max_len = torch.tensor([0, 4]), torch.tensor(1), torch.tensor(4)
    mask = torch.zeros(4, 4, dtype=torch.bool)
    output, *metadata, output_mask = layer((x, cu, n, max_len, mask))
    assert output.shape == x.shape
    assert all(a is b for a, b in zip(metadata, (cu, n, max_len)))
    assert output_mask is mask
    assert layer.attention.packed_metadata["cu_seqlens"] is cu
    assert layer.attention.packed_metadata["num_documents"] is n
    assert layer.attention.packed_metadata["max_seqlen"] is max_len


@pytest.mark.parametrize("final_norm", (False, True))
def test_final_norm_switch_keeps_pipeline_layer_slot(monkeypatch, final_norm):
    from megatron.model import gpt2_model

    args = NeoXArgs.from_dict(arg_config(final_norm=final_norm, pos_emb="none"))
    monkeypatch.setattr(
        gpt2_model, "get_init_methods_for_parameterization",
        lambda *args, **kwargs: (None, None, None),
    )
    model = SimpleNamespace(
        neox_args=args, hidden_size=args.hidden_size, num_tokentypes=0,
        init_method=None, use_cache=False, parallel_output=True, output_multiplier=1.0,
    )
    gpt2_model.GPT2ModelPipe.init_specs(model)
    layer = model.specs[-2].build()
    x = torch.randn(2, 4)
    assert len(model.specs) == args.num_layers + 5
    if final_norm:
        assert isinstance(layer, transformer.NormPipe)
        assert_close(layer(x), layer.norm(x))
    else:
        assert isinstance(layer, torch.nn.Identity)
        assert layer(x) is x
        assert not list(layer.parameters())


def _run_distributed_norm_placement(rank, world_size, store_path):
    """Compare native TP/SP layers with an unsharded model, including gradients."""
    from contextlib import nullcontext
    from unittest.mock import patch

    from megatron import mpu
    import megatron.mpu.initialize as mpu_initialize
    from megatron.model.gpt2_model import gpt2_attention_mask_func
    from megatron.model.utils import mark_norms_for_sequence_parallel_grad_sync
    from tests.unit.test_qk_layernorm import _tp_rank

    cases = (
        ("pre_norm", False),
        ("pre_norm", True),
        ("post_norm_outside_residual", False),
        ("post_norm_inside_residual", False),
        ("post_norm_inside_residual", True),
        ("sandwich_norm", False),
        ("sandwich_norm", True),
    )
    with _tp_rank(rank, world_size, store_path) as device:
        # Dropout is disabled, so no CUDA RNG tracker is needed on either backend.
        with patch.object(mpu.get_cuda_rng_tracker(), "fork", nullcontext):
            for sequence_parallel in (False, True):
                for placement, parallel in cases:
                    config = arg_config(
                        hidden_size=8,
                        num_attention_heads=4,
                        seq_length=4,
                        max_position_embeddings=4,
                        norm="layernorm",
                        norm_placement=placement,
                        gpt_j_residual=parallel,
                        hidden_dropout=0.0,
                        attention_dropout=0.0,
                        bias_dropout_fusion=False,
                        bias_gelu_fusion=False,
                        use_bias_in_attn_linear=placement != "pre_norm",
                        use_bias_in_mlp=placement != "pre_norm",
                        use_cpu_initialization=True,
                        pos_emb="none",
                        mlp_multiple_of=8,
                    )

                    def make_native_layer(tp_size, sp):
                        args = NeoXArgs.from_dict(
                            dict(
                                config,
                                global_num_gpus=tp_size,
                                model_parallel_size=tp_size,
                                sequence_parallel=sp,
                            )
                        )
                        # CPU initialization creates the full master weights with
                        # the same seed before partitioning them across TP ranks.
                        torch.manual_seed(101)

                        def init(weight):
                            return torch.nn.init.normal_(weight, std=0.1)

                        layer = transformer.ParallelTransformerLayer(
                            args, gpt2_attention_mask_func, init, init, 0
                        ).to(device)
                        mark_norms_for_sequence_parallel_grad_sync(layer, args)
                        return layer

                    x = torch.linspace(-1, 1, 32, device=device).view(4, 1, 8)
                    coeff = torch.linspace(0.5, 1.5, 32, device=device).view_as(x)
                    mask = torch.ones(
                        1, 1, 4, 4, dtype=torch.bool, device=device
                    ).triu(1)

                    def local_sequence(tensor):
                        if sequence_parallel:
                            return tensor.chunk(world_size, dim=0)[rank].contiguous()
                        return tensor

                    with (
                        patch.object(mpu_initialize, "_MPU_WORLD_SIZE", 1),
                        patch.object(mpu_initialize, "_MPU_RANK", 0),
                    ):
                        reference = make_native_layer(1, False)
                        full_x = x.detach().clone().requires_grad_(True)
                        expected = reference(full_x, mask)
                        (expected * coeff).sum().backward()

                    layer = make_native_layer(world_size, sequence_parallel)
                    local_x = local_sequence(x).detach().clone().requires_grad_(True)
                    output = layer(local_x, mask)
                    (output * local_sequence(coeff)).sum().backward()

                    def check(actual, expected):
                        torch.testing.assert_close(
                            actual,
                            expected,
                            rtol=2e-4,
                            atol=2e-5,
                            msg=f"{placement=}, {parallel=}, {sequence_parallel=}",
                        )

                    check(output, local_sequence(expected))
                    check(local_x.grad, local_sequence(full_x.grad))
                    reference_params = dict(reference.named_parameters())
                    for name, param in layer.named_parameters():
                        ref_grad = reference_params[name].grad
                        if param.shape != ref_grad.shape:
                            dim = 1 if name in (
                                "attention.dense.weight", "mlp.linear2.weight"
                            ) else 0
                            ref_grad = ref_grad.chunk(world_size, dim=dim)[rank]
                        check(param.grad, ref_grad)


def test_native_norm_placement_tp_and_sp(tmp_path):
    from tests.unit.test_qk_layernorm import _spawn_two_ranks

    _spawn_two_ranks(_run_distributed_norm_placement, tmp_path)



@pytest.mark.parametrize("placement", PLACEMENTS[1:])
def test_te_sequence_parallel_output_norm_rejected(placement):
    with pytest.raises(ValueError, match="native projections"):
        NeoXArgs.from_dict(
            arg_config(
                norm_placement=placement,
                global_num_gpus=2,
                model_parallel_size=2,
                sequence_parallel=True,
                te_rowparallel=True,
            )
        )


@pytest.mark.parametrize(
    "config, message",
    [
        ({"norm-placement": "sandwich_norm"}, "only supports pre_norm"),
        ({"norm_placement": "post_norm_inside_residual"}, "only supports pre_norm"),
        ({"norm_placement": "post_norm_outside_residual"}, "only supports pre_norm"),
        ({"final-norm": False}, "requires final_norm=True"),
    ],
)
def test_hf_export_rejects_unrepresentable_norm_layout(config, message):
    from tools.ckpts.convert_neox_to_hf import create_config

    with pytest.raises(NotImplementedError, match=message):
        create_config(config)
