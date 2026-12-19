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
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

import megatron.model.transformer as transformer
from megatron.checkpointing import check_checkpoint_args, save_ds_checkpoint
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import _validate_norm_placement

pytestmark = pytest.mark.cpu

OUTSIDE = "post_norm_outside_residual"
INSIDE = "post_norm_inside_residual"
SANDWICH_INSIDE = "sandwich_norm_inside_residual"
SANDWICH_OUTSIDE = "sandwich_norm_outside_residual"
SANDWICH_PLACEMENTS = (SANDWICH_INSIDE, SANDWICH_OUTSIDE)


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
        hidden_dropout=0.0,
    )
    config.update(overrides)
    return config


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
        with torch.no_grad():
            self.weight.mul_(-0.7)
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
    args = NeoXArgs.from_dict(
        arg_config(norm=norm, norm_placement=placement, **overrides)
    )
    layer_class = (
        transformer.ParallelTransformerLayerPipe
        if pipe
        else transformer.ParallelTransformerLayer
    )
    return layer_class(args, None, None, None, 0)


class Mixture(torch.nn.Module):
    """CPU stand-in for an already aggregated expert output."""

    def __init__(self, **kwargs):
        super().__init__()
        self.experts = torch.nn.ModuleList(
            [torch.nn.Linear(4, 4, bias=False) for _ in range(2)]
        )

    def forward(self, x):
        return 0.25 * self.experts[0](x) + 0.75 * self.experts[1](x), None


def assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def reference_forward(layer, x):
    """Independent residual equations, with explicit scaling, bias and dropout."""
    placement = layer.norm_placement
    pre = placement in ("pre_norm", *SANDWICH_PLACEMENTS)
    inside = placement in (INSIDE, SANDWICH_INSIDE)
    outside = placement in (OUTSIDE, SANDWICH_OUTSIDE)
    stream = layer.neox_args.residual_stream_multiplier
    branch = layer.neox_args.residual_branch_multiplier
    attention_norm = layer.input_layernorm
    mlp_norm = layer.post_attention_layernorm

    def update(output, bias, norm):
        if bias is not None:
            output = output + bias
        if inside:
            output = norm(output)
        return F.dropout(branch * output, layer.hidden_dropout, layer.training)

    attention_input = attention_norm(x) if pre else x
    a, ab = layer.attention(attention_input, None)
    a_norm = (
        layer.attention_output_layernorm
        if placement in SANDWICH_PLACEMENTS
        else attention_norm
    )
    residual = stream * x + update(a, ab, a_norm)
    if outside:
        residual = a_norm(residual)

    if layer.gpt_j_residual:
        mlp_input = x
        if pre:
            mlp_input = attention_input if layer.gpt_j_tied else mlp_norm(x)
    else:
        mlp_input = mlp_norm(residual) if pre else residual
        residual = stream * residual

    m, mb = layer.mlp(mlp_input)
    m_norm = (
        layer.mlp_output_layernorm if placement in SANDWICH_PLACEMENTS else mlp_norm
    )
    output = residual + update(m, mb, m_norm)
    return m_norm(output) if outside else output


# Representative combinations exercise native norm families, bias/no bias,
# fused/unfused dropout, train/eval, sequential/parallel/tied residuals and MoE.
@pytest.mark.parametrize(
    "placement,norm,residual,biases,fused,training,moe",
    [
        ("pre_norm", "layernorm", "seq", (False, True), False, True, False),
        ("pre_norm", "rmsnorm", "seq", (True, False), True, False, False),
        ("pre_norm", "rmsnorm", "tied", (False, False), False, True, False),
        ("pre_norm", "layernorm", "parallel", (True, True), True, True, False),
        (OUTSIDE, "layernorm", "seq", (True, True), True, True, False),
        (OUTSIDE, "rmsnorm", "seq", (False, False), False, False, True),
        (INSIDE, "layernorm", "seq", (False, False), False, True, False),
        (INSIDE, "rmsnorm", "seq", (False, True), True, False, False),
        (INSIDE, "layernorm", "parallel", (False, False), False, True, True),
        (INSIDE, "rmsnorm", "tied", (True, True), True, True, False),
        (SANDWICH_INSIDE, "layernorm", "seq", (True, True), True, True, False),
        (SANDWICH_INSIDE, "rmsnorm", "seq", (False, False), False, False, True),
        (SANDWICH_INSIDE, "rmsnorm", "parallel", (True, False), False, True, False),
        (SANDWICH_INSIDE, "layernorm", "tied", (False, True), True, False, True),
        (SANDWICH_INSIDE, "scalenorm", "parallel", (True, True), True, True, False),
        (SANDWICH_INSIDE, "non_parametric_layernorm", "seq", (False, True), False, True, False),
        (SANDWICH_INSIDE, "non_parametric_rmsnorm", "tied", (True, False), False, False, False),
        (SANDWICH_OUTSIDE, "layernorm", "seq", (True, True), True, True, False),
        (SANDWICH_OUTSIDE, "rmsnorm", "seq", (False, False), False, False, True),
        (SANDWICH_OUTSIDE, "scalenorm", "seq", (True, False), False, True, False),
        (SANDWICH_OUTSIDE, "non_parametric_layernorm", "seq", (False, True), True, False, False),
        (SANDWICH_OUTSIDE, "non_parametric_rmsnorm", "seq", (False, False), False, True, False),
    ],
)
def test_norm_placement_forward_backward(
    monkeypatch, placement, norm, residual, biases, fused, training, moe
):
    if moe:
        module = ModuleType("megatron.model.moe")
        module.ParallelDroplessMoE = Mixture
        monkeypatch.setitem(sys.modules, "megatron.model.moe", module)

    layer = make_layer(
        monkeypatch,
        placement,
        norm=norm,
        gpt_j_residual=residual != "seq",
        gpt_j_tied=residual == "tied",
        use_bias_in_attn_linear=biases[0],
        use_bias_in_mlp=biases[1],
        bias_dropout_fusion=fused,
        hidden_dropout=0.35,
        residual_stream_multiplier=1.3,
        residual_branch_multiplier=0.4,
        moe_num_experts=2 if moe else 1,
    ).train(training)
    # Distinct norm gains catch accidental norm sharing or branch swaps.
    if placement != "pre_norm":
        assert not layer.attention.parallel_output
        if not moe:
            assert not layer.mlp.parallel_output
    norms = [layer.input_layernorm, layer.post_attention_layernorm]
    if placement in SANDWICH_PLACEMENTS:
        norms += [layer.attention_output_layernorm, layer.mlp_output_layernorm]
    gain_attr = {"rmsnorm": "scale", "scalenorm": "g", "layernorm": "weight"}.get(norm, "weight")
    with torch.no_grad():
        for i, module in enumerate(norms):
            gain = getattr(module, gain_attr, None)
            if gain is None:
                assert not list(module.parameters())
                continue
            assert_close(gain, torch.ones_like(gain))
            gain.copy_(
                torch.linspace(0.7, 1.3, gain.numel()).reshape_as(gain) + i * 0.2
            )

    reference = copy.deepcopy(layer)
    x = torch.linspace(-1, 2, 24).view(3, 2, 4).requires_grad_(True)
    y = x.detach().clone().requires_grad_(True)
    torch.manual_seed(31)
    actual = layer(x, None)
    torch.manual_seed(31)
    expected = reference_forward(reference, y)
    assert_close(actual, expected)

    coeff = torch.linspace(0.2, 1.1, x.numel()).view_as(x)
    (actual * coeff).sum().backward()
    (expected * coeff).sum().backward()
    assert_close(x.grad, y.grad)
    for param, ref in zip(layer.parameters(), reference.parameters()):
        if ref.grad is None:
            assert param.grad is None
        else:
            assert_close(param.grad, ref.grad)


@pytest.mark.parametrize(
    "placement,parallel",
    [(OUTSIDE, False), (INSIDE, True), (SANDWICH_INSIDE, True), (SANDWICH_OUTSIDE, False)],
)
def test_norm_cache_and_pipeline_metadata(monkeypatch, placement, parallel):
    layer = make_layer(monkeypatch, placement, pipe=True, gpt_j_residual=parallel)
    layer.use_cache = layer.attention.use_cache = True
    x = torch.randn(4, 1, 4)
    mask = torch.zeros(4, 4, dtype=torch.bool)
    metadata = (torch.tensor([0, 4]), torch.tensor(1), torch.tensor(4))
    output, output_mask = layer((x, mask))
    assert output.shape == x.shape
    assert output_mask is mask
    output, *packed, output_mask = layer((x, *metadata, mask))
    assert output.shape == x.shape
    assert output_mask is mask
    assert all(a is b for a, b in zip(packed, metadata))
    assert all(
        layer.attention.packed_metadata[key] is value
        for key, value in zip(("cu_seqlens", "num_documents", "max_seqlen"), metadata)
    )
    transformer.ParallelTransformerLayer.forward(
        layer, x, mask, layer_past=("explicit",)
    )
    assert layer.attention.seen_past == [None, ("present", 1), ("explicit",)]
    assert layer.layer_past == ("present", 3)


@pytest.mark.parametrize("placement", SANDWICH_PLACEMENTS)
def test_checkpoint_layout_and_sandwich_depth_init(monkeypatch, placement):
    args = NeoXArgs.from_dict(arg_config())
    assert args.norm_placement == "pre_norm" and args.final_norm
    pre = make_layer(monkeypatch, "pre_norm", norm="rmsnorm").state_dict()
    for post_placement in (OUTSIDE, INSIDE):
        layer = make_layer(monkeypatch, post_placement, norm="rmsnorm")
        assert layer.state_dict().keys() == pre.keys()
        layer.load_state_dict(pre, strict=True)

    gains = {"attention": 0.283, "mlp": 0.432}
    layer = make_layer(
        monkeypatch,
        placement,
        norm="rmsnorm",
        num_layers=9,
        sandwich_norm_depth_init=gains,
    )
    assert layer.state_dict().keys() - pre.keys() == {
        "attention_output_layernorm.scale",
        "mlp_output_layernorm.scale",
    }
    norms = (
        layer.input_layernorm,
        layer.post_attention_layernorm,
        layer.attention_output_layernorm,
        layer.mlp_output_layernorm,
    )
    assert len({n.scale.data_ptr() for n in norms}) == 4
    expected_gains = (1.0, 1.0, gains["attention"] / 3, gains["mlp"] / 3)
    for norm, gain in zip(norms, expected_gains):
        assert_close(norm.scale, torch.full((4,), gain))
    with torch.no_grad():
        layer.attention_output_layernorm.scale.fill_(0.37)
        layer.mlp_output_layernorm.scale.fill_(-0.12)
    restored = make_layer(monkeypatch, placement, norm="rmsnorm", num_layers=16)
    restored.load_state_dict(layer.state_dict(), strict=True)
    for actual, expected in zip(restored.parameters(), layer.parameters()):
        assert_close(actual, expected)


@pytest.mark.parametrize(
    "saved_settings,resume_settings,mismatch",
    [
        (dict(norm_placement=INSIDE), {}, "norm_placement"),
        (
            dict(norm_placement=SANDWICH_OUTSIDE),
            dict(norm_placement=SANDWICH_INSIDE),
            "norm_placement",
        ),
        (dict(final_norm=False), {}, "final_norm"),
        (
            dict(
                norm_placement=SANDWICH_INSIDE,
                sandwich_norm_depth_init={"attention": 0, "mlp": 1},
            ),
            dict(norm_placement=SANDWICH_INSIDE),
            None,
        ),
    ],
)
def test_checkpoint_norm_settings(
    monkeypatch, saved_settings, resume_settings, mismatch
):
    def args(settings):
        return NeoXArgs.from_dict(
            arg_config(norm="rmsnorm", no_save_rng=True, **settings)
        )

    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    model = Mock()
    saved = args(saved_settings)
    save_ds_checkpoint(1, model, saved)
    metadata = model.save_checkpoint.call_args.kwargs["client_state"]["args"]
    check_checkpoint_args(saved, metadata)

    requested = args(resume_settings)
    if mismatch:
        with pytest.raises(AssertionError, match=mismatch):
            check_checkpoint_args(requested, metadata)
        # Legacy checkpoints predate both layout fields.
        del metadata["norm_placement"], metadata["final_norm"]
    check_checkpoint_args(requested, metadata)


@pytest.mark.parametrize("placement", SANDWICH_PLACEMENTS)
def test_sandwich_checkpoint_requires_explicit_placement(placement):
    args = NeoXArgs.from_dict(arg_config(norm_placement=placement))
    with pytest.raises(AssertionError, match="norm_placement"):
        check_checkpoint_args(args, {"norm_placement": "sandwich_norm"})


TP_SP = dict(global_num_gpus=2, model_parallel_size=2, sequence_parallel=True)


@pytest.mark.parametrize(
    "overrides,message",
    [
        (dict(norm_placement=OUTSIDE, gpt_j_residual=True), "gpt_j_residual=False"),
        (dict(norm_placement=SANDWICH_OUTSIDE, gpt_j_residual=True), "gpt_j_residual=False"),
        (dict(norm_placement=INSIDE, te_layernorm_mlp=True), "te_layernorm_mlp=False"),
        *[
            (
                dict(norm_placement=p, num_layers=2, attention_config=[[["global", kind], 1]]),
                "global/flash",
            )
            for p, kind in (
                (OUTSIDE, "mamba"), (INSIDE, "rwkv"),
                (SANDWICH_INSIDE, "gmlp"), (SANDWICH_OUTSIDE, "amlp"),
            )
        ],
        (dict(norm_placement=SANDWICH_INSIDE, norm="te_rmsnorm"), "native"),
        (dict(norm_placement=SANDWICH_OUTSIDE, norm="te_layernorm"), "native"),
        (
            dict(norm_placement=SANDWICH_INSIDE, moe_num_experts=2, **TP_SP),
            "sequence_parallel=False",
        ),
        (
            dict(norm_placement=OUTSIDE, te_rowparallel=True, **TP_SP),
            "native projections",
        ),
        (
            dict(norm_placement=INSIDE, gpt_j_residual=True, te_mha=True),
            "native projections",
        ),
        (
            dict(norm_placement=SANDWICH_OUTSIDE, te_fp8_mha=True, te_columnparallel=True),
            "te_fp8_mha, te_columnparallel",
        ),
        (dict(sandwich_norm_depth_init={"attention": 1, "mlp": 1}), "requires"),
        (
            dict(norm_placement=SANDWICH_OUTSIDE, norm="non_parametric_rmsnorm",
                 sandwich_norm_depth_init={"attention": 1, "mlp": 1}),
            "requires",
        ),
        (
            dict(norm_placement=SANDWICH_INSIDE, norm="rmsnorm",
                 sandwich_norm_depth_init={"attention": 1}),
            "exactly",
        ),
        *[
            (
                dict(norm_placement=SANDWICH_INSIDE, norm="rmsnorm",
                     sandwich_norm_depth_init={"attention": gain, "mlp": 1}),
                "non-negative",
            )
            for gain in (-1, float("nan"), True, "1")
        ],
    ],
)
def test_invalid_norm_configuration(overrides, message):
    with pytest.raises(ValueError, match=message):
        NeoXArgs.from_dict(arg_config(**overrides))


@pytest.mark.parametrize(
    "overrides,expect_warning",
    [
        (dict(sandwich_norm_depth_init={"attention": 0, "mlp": 1}), True),
        (dict(sandwich_norm_depth_init={"attention": 1, "mlp": 0}), True),
        (dict(load="checkpoint"), True),
        (dict(sandwich_norm_depth_init={"attention": 0.5, "mlp": 1}), False),
        ({}, False),
        (
            dict(
                rmsnorm_fusion=False,
                sandwich_norm_depth_init={"attention": 0, "mlp": 1},
            ),
            False,
        ),
        (dict(norm_placement="pre_norm", load="checkpoint"), False),
        (dict(norm="layernorm", load="checkpoint"), False),
    ],
)
def test_fused_sandwich_zero_gain_warning(caplog, overrides, expect_warning):
    config = arg_config(norm_placement=SANDWICH_INSIDE, norm="rmsnorm", rmsnorm_fusion=True)
    config.update(overrides)
    args = NeoXArgs.from_dict(config)
    assert ("Set rmsnorm_fusion=False" in caplog.text) == expect_warning
    assert args.rmsnorm_fusion == config["rmsnorm_fusion"]
    assert args.sandwich_norm_depth_init == config.get("sandwich_norm_depth_init")


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize(
    "overrides,expect_warning",
    [
        (dict(sandwich_norm_depth_init={"attention": 0, "mlp": 1}), True),
        (dict(sandwich_norm_depth_init={"attention": 1, "mlp": 0}), True),
        (dict(sandwich_norm_depth_init={"attention": 0, "mlp": 0}), True),
        (dict(load="checkpoint"), True),
        (dict(sandwich_norm_depth_init={"attention": 0.25, "mlp": 1}), False),
        ({}, False),
        (dict(norm="layernorm", load="checkpoint"), False),
    ],
)
def test_outside_sandwich_zero_gain_warning(caplog, overrides, expect_warning, fused):
    config = arg_config(
        norm_placement=SANDWICH_OUTSIDE, norm="rmsnorm", rmsnorm_fusion=fused
    )
    args = NeoXArgs.from_dict(dict(config, **overrides))
    assert ("Use positive attention and MLP gains" in caplog.text) == expect_warning
    assert "Set rmsnorm_fusion=False" not in caplog.text
    assert args.rmsnorm_fusion == fused
    assert args.sandwich_norm_depth_init == overrides.get("sandwich_norm_depth_init")


def test_direct_validation():
    _validate_norm_placement("pre_norm", True, True)
    for invalid in ("post_norm", "sandwich_norm"):
        with pytest.raises(ValueError, match="Invalid norm_placement"):
            _validate_norm_placement(invalid, False, False)
        with pytest.raises(ValueError):
            NeoXArgs.from_dict(arg_config(norm_placement=invalid))
    args = SimpleNamespace(
        norm_placement=OUTSIDE, gpt_j_residual=True, te_layernorm_mlp=False
    )
    with pytest.raises(ValueError, match="gpt_j_residual=False"):
        transformer.ParallelTransformerLayer(args, None, None, None, 0)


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

    # Cover both collective paths and all supported placement/topology pairs
    # without repeating equivalent sequential and parallel combinations.
    cases = (
        ("pre_norm", False, False),
        ("pre_norm", True, True),
        (OUTSIDE, False, True),
        (INSIDE, False, False),
        (INSIDE, True, False),
        (INSIDE, True, True),
        (SANDWICH_INSIDE, False, True),
        (SANDWICH_INSIDE, True, False),
        (SANDWICH_INSIDE, True, True),
        (SANDWICH_OUTSIDE, False, False),
        (SANDWICH_OUTSIDE, False, True),
    )
    with _tp_rank(rank, world_size, store_path) as device:
        # Dropout is disabled, so no CUDA RNG tracker is needed on either backend.
        with patch.object(mpu.get_cuda_rng_tracker(), "fork", nullcontext):
            for placement, parallel, sequence_parallel in cases:
                config = arg_config(
                    hidden_size=8,
                    num_attention_heads=4,
                    seq_length=4,
                    max_position_embeddings=4,
                    norm="scalenorm" if placement == SANDWICH_OUTSIDE else "layernorm",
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
                    ).to(device=device, dtype=torch.float32)
                    mark_norms_for_sequence_parallel_grad_sync(layer, args)
                    return layer

                x = torch.linspace(
                    -1, 1, 32, device=device, dtype=torch.float32
                ).view(4, 1, 8)
                coeff = torch.linspace(
                    0.5, 1.5, 32, device=device, dtype=torch.float32
                ).view_as(x)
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

                def check(actual, expected, name):
                    torch.testing.assert_close(
                        actual,
                        expected,
                        # TP changes the accumulation order of FP32 gradients.
                        rtol=2e-4,
                        atol=4e-5,
                        msg=lambda details: (
                            f"{name} ({placement=}, {parallel=}, {sequence_parallel=}, "
                            f"{rank=})\n{details}"
                        ),
                    )

                check(output, local_sequence(expected), "output")
                check(local_x.grad, local_sequence(full_x.grad), "input.grad")
                reference_params = dict(reference.named_parameters())
                for name, param in layer.named_parameters():
                    ref_grad = reference_params[name].grad
                    if param.shape != ref_grad.shape:
                        dim = 1 if name in (
                            "attention.dense.weight", "mlp.linear2.weight"
                        ) else 0
                        ref_grad = ref_grad.chunk(world_size, dim=dim)[rank]
                    check(param.grad, ref_grad, f"{name}.grad")


def test_native_norm_placement_tp_and_sp(tmp_path):
    from tests.unit.test_qk_layernorm import _spawn_two_ranks

    _spawn_two_ranks(_run_distributed_norm_placement, tmp_path)


@pytest.mark.parametrize(
    "config,message",
    [
        ({"norm-placement": SANDWICH_INSIDE}, "only supports pre_norm"),
        ({"final-norm": False}, "requires final_norm=True"),
    ],
)
def test_hf_export_rejects_unrepresentable_norm_layout(config, message):
    from tools.ckpts.convert_neox_to_hf import create_config

    with pytest.raises(NotImplementedError, match=message):
        create_config(config)
