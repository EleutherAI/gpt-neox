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
import os

import deepspeed
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology

import pytest
import torch
import torch.nn.functional as F

from megatron import mpu
import megatron.model.transformer as transformer
from megatron.model.gpt2_model import GPT2ModelPipe, gpt2_attention_mask_func
from megatron.checkpointing import check_checkpoint_args, save_ds_checkpoint
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import _validate_norm_placement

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
        attention_dropout=0.0,
        pos_emb="none",
        use_cpu_initialization=True,
        mlp_multiple_of=4,
    )
    config.update(overrides)
    return config


@pytest.fixture(scope="module")
def single_rank():
    """Initialize the native attention RNG, collectives and pipeline on one rank."""
    device = (
        torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    )
    backend = "nccl" if device.type == "cuda" else "gloo"
    previous_rank = os.environ.get("LOCAL_RANK")
    os.environ["LOCAL_RANK"] = "0"
    torch.distributed.init_process_group(
        backend, store=torch.distributed.HashStore(), rank=0, world_size=1
    )
    try:
        deepspeed.init_distributed(dist_backend=backend, auto_mpi_discovery=False)
        topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
        mpu.initialize_model_parallel(1, topology=topology)
        deepspeed.checkpointing.configure(mpu)
        mpu.model_parallel_cuda_manual_seed(31)
        yield device, topology
    finally:
        mpu.destroy_model_parallel()
        torch.distributed.destroy_process_group()
        if previous_rank is None:
            del os.environ["LOCAL_RANK"]
        else:
            os.environ["LOCAL_RANK"] = previous_rank


def make_layer(
    device, placement, norm="layernorm", pipe=False, use_cache=False, **overrides
):
    args = NeoXArgs.from_dict(
        arg_config(norm=norm, norm_placement=placement, **overrides)
    )
    cls = (
        transformer.ParallelTransformerLayerPipe
        if pipe
        else transformer.ParallelTransformerLayer
    )
    init = torch.nn.init.xavier_uniform_
    return cls(args, gpt2_attention_mask_func, init, init, 0, use_cache=use_cache).to(
        device
    )


def assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


def reference_forward(layer, x, mask):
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
    a, ab = layer.attention(attention_input, mask)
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
# fused/unfused dropout, train/eval, sequential/parallel/tied residuals.
@pytest.mark.parametrize(
    "placement,norm,residual,biases,fused,training",
    [
        ("pre_norm", "layernorm", "seq", (False, True), False, True),
        ("pre_norm", "rmsnorm", "seq", (True, False), True, False),
        ("pre_norm", "rmsnorm", "tied", (False, False), False, True),
        ("pre_norm", "layernorm", "parallel", (True, True), True, True),
        (OUTSIDE, "layernorm", "seq", (True, True), True, True),
        (INSIDE, "rmsnorm", "seq", (False, True), True, False),
        (SANDWICH_INSIDE, "layernorm", "seq", (True, True), True, True),
        (SANDWICH_INSIDE, "rmsnorm", "tied", (False, True), True, False),
        (SANDWICH_INSIDE, "scalenorm", "parallel", (True, True), True, True),
        (
            SANDWICH_INSIDE,
            "non_parametric_layernorm",
            "seq",
            (False, True),
            False,
            True,
        ),
        (
            SANDWICH_INSIDE,
            "non_parametric_rmsnorm",
            "tied",
            (True, False),
            False,
            False,
        ),
        (SANDWICH_OUTSIDE, "layernorm", "seq", (True, True), True, True),
        (SANDWICH_OUTSIDE, "rmsnorm", "seq", (False, False), False, False),
        (SANDWICH_OUTSIDE, "scalenorm", "seq", (True, False), False, True),
        (
            SANDWICH_OUTSIDE,
            "non_parametric_layernorm",
            "seq",
            (False, True),
            True,
            False,
        ),
        (
            SANDWICH_OUTSIDE,
            "non_parametric_rmsnorm",
            "seq",
            (False, False),
            False,
            True,
        ),
    ],
)
@pytest.mark.cpu
@pytest.mark.unforked
def test_norm_placement_forward_backward(
    single_rank, placement, norm, residual, biases, fused, training
):
    device, _ = single_rank
    torch.manual_seed(61)
    layer = make_layer(
        device,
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
    ).train(training)
    # Nonzero projection biases and distinct gains expose misplaced additions and norms.
    with torch.no_grad():
        for projection in (layer.attention.dense, layer.mlp.linear2):
            if projection.bias is not None:
                projection.bias.copy_(torch.linspace(-0.2, 0.3, 4, device=device))
    norms = [layer.input_layernorm, layer.post_attention_layernorm]
    if placement in SANDWICH_PLACEMENTS:
        norms += [layer.attention_output_layernorm, layer.mlp_output_layernorm]
    gain_attr = {"rmsnorm": "scale", "scalenorm": "g", "layernorm": "weight"}.get(
        norm, "weight"
    )
    with torch.no_grad():
        for i, module in enumerate(norms):
            gain = getattr(module, gain_attr, None)
            if gain is None:
                assert not list(module.parameters())
                continue
            assert_close(gain, torch.ones_like(gain))
            gain.copy_(
                torch.linspace(0.7, 1.3, gain.numel(), device=device).reshape_as(gain)
                + i * 0.2
            )

    reference = copy.deepcopy(layer)
    x = torch.randn(3, 2, 4, device=device, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    mask = torch.ones(1, 1, 3, 3, dtype=torch.bool, device=device).triu(1)
    torch.manual_seed(31)
    actual = layer(x, mask)
    torch.manual_seed(31)
    expected = reference_forward(reference, y, mask)
    assert_close(actual, expected)

    coeff = torch.linspace(0.2, 1.1, x.numel(), device=device).view_as(x)
    (actual * coeff).sum().backward()
    (expected * coeff).sum().backward()
    assert_close(x.grad, y.grad)
    for param, ref in zip(layer.parameters(), reference.parameters()):
        if ref.grad is None:
            assert param.grad is None
        else:
            assert_close(param.grad, ref.grad)


@pytest.mark.unforked
@pytest.mark.skipif(
    "not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()",
    reason="the BF16 dropless MoE test requires a BF16-capable CUDA device",
)
def test_moe_norm_placement_forward_backward(single_rank):
    pytest.importorskip("megablocks.ops")
    pytest.importorskip("grouped_gemm")
    from megatron.model.moe import ParallelDroplessMoE

    device, _ = single_rank
    torch.manual_seed(61)
    layer = make_layer(
        device, INSIDE, hidden_size=64, num_attention_heads=4, gpt_j_residual=True,
        gpt_j_tied=True, moe_num_experts=2, moe_top_k=2, moe_router_type="sinkhorn",
        activation="swiglu", use_bias_in_mlp=False, use_bias_in_attn_linear=False,
        precision="bfloat16", bf16={"enabled": True},
    ).bfloat16()
    assert isinstance(layer.mlp, ParallelDroplessMoE)
    x = torch.randn(8, 1, 64, device=device, dtype=torch.bfloat16, requires_grad=True)
    mask = torch.ones(1, 1, 8, 8, device=device, dtype=torch.bool).triu(1)
    actual = layer(x, mask)
    expected = reference_forward(layer, x, mask)
    assert_close(actual, expected)
    weights = torch.randn_like(x)
    inputs = (x, *layer.parameters())
    actual_grads = torch.autograd.grad(actual, inputs, weights, allow_unused=True)
    expected_grads = torch.autograd.grad(expected, inputs, weights, allow_unused=True)
    for grad, ref in zip(actual_grads, expected_grads):
        if ref is None:
            assert grad is None
        else:
            assert_close(grad, ref)
    gradients = dict(zip(inputs, actual_grads))
    for param in layer.mlp.parameters():
        grad = gradients[param]
        assert grad is not None and grad.isfinite().all() and grad.count_nonzero() > 0


@torch.no_grad()
@pytest.mark.cpu
@pytest.mark.unforked
def test_norm_cache_and_pipeline_metadata(single_rank):
    device, _ = single_rank
    # Compare single-token and batched GEMMs at the same precision on both backends.
    layer = (
        make_layer(device, SANDWICH_INSIDE, pipe=True, gpt_j_residual=True)
        .double()
        .eval()
    )
    x = torch.randn(4, 1, 4, device=device, dtype=torch.float64)
    mask = torch.ones(1, 1, 4, 4, dtype=torch.bool, device=device).triu(1)
    expected, returned_mask = layer((x, mask))
    assert returned_mask is mask
    metadata = (
        torch.tensor([0, 4], dtype=torch.int32, device=device),
        torch.tensor(1, device=device),
        torch.tensor(4, device=device),
    )
    packed, *returned = layer((x, *metadata, mask))
    assert len(returned) == 4 and all(
        a is b for a, b in zip(returned, (*metadata, mask))
    )
    assert_close(packed, expected)

    layer.use_cache = layer.attention.use_cache = True
    with pytest.raises(
        AssertionError, match="packed sequences do not support use_cache"
    ):
        layer((x, *metadata, mask))
    prefix, _ = layer((x[:3], mask[..., :3, :3]))
    past = layer.layer_past
    assert past.shape == (2, 3, 1, 2, 2)
    last, _ = layer((x[3:], mask[..., -1:, :]))
    assert_close(torch.cat((prefix, last)), expected)
    assert layer.layer_past.shape[1] == 4
    # An explicit prefix cache takes precedence over the four-token internal cache.
    last = transformer.ParallelTransformerLayer.forward(
        layer, x[3:], mask[..., -1:, :], layer_past=past
    )
    assert_close(last, expected[3:])
    assert layer.layer_past.shape[1] == 4


@pytest.mark.cpu
@pytest.mark.unforked
def test_post_norm_checkpoint_layout(single_rank):
    device, _ = single_rank
    args = NeoXArgs.from_dict(arg_config())
    assert args.norm_placement == "pre_norm" and args.final_norm
    pre = make_layer(device, "pre_norm", norm="rmsnorm").state_dict()
    for post_placement in (OUTSIDE, INSIDE):
        layer = make_layer(device, post_placement, norm="rmsnorm")
        assert layer.state_dict().keys() == pre.keys()
        layer.load_state_dict(pre, strict=True)


@pytest.mark.parametrize("placement", SANDWICH_PLACEMENTS)
@pytest.mark.cpu
@pytest.mark.unforked
def test_sandwich_depth_init_and_restore(single_rank, placement):
    device, _ = single_rank
    gains = {"attention": 0.283, "mlp": 0.432}
    layer = make_layer(
        device,
        placement,
        norm="rmsnorm",
        num_layers=9,
        sandwich_norm_depth_init=gains,
    )
    post = make_layer(device, INSIDE, norm="rmsnorm").state_dict()
    assert layer.state_dict().keys() == post.keys() | {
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
        assert_close(norm.scale, torch.full_like(norm.scale, gain))
    with torch.no_grad():
        layer.attention_output_layernorm.scale.fill_(0.37)
        layer.mlp_output_layernorm.scale.fill_(-0.12)
    restored = make_layer(device, placement, norm="rmsnorm", num_layers=16)
    restored.load_state_dict(layer.state_dict(), strict=True)
    torch.testing.assert_close(restored.state_dict(), layer.state_dict(), rtol=0, atol=0)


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
@pytest.mark.cpu
@pytest.mark.unforked
def test_checkpoint_norm_settings(
    single_rank, tmp_path, saved_settings, resume_settings, mismatch
):
    def args(settings):
        config = NeoXArgs.from_dict(
            arg_config(norm="rmsnorm", no_save_rng=True, tokenizer_type="CharLevelTokenizer", **settings)
        )
        config.build_tokenizer()
        return config

    _, topology = single_rank
    saved = args(saved_settings)
    saved.save = str(tmp_path)
    model = GPT2ModelPipe(saved, topology=topology).to_sequential()
    engine, *_ = deepspeed.initialize(model=model, config={"train_batch_size": 1})
    save_ds_checkpoint(1, engine, saved)
    state = torch.load(
        tmp_path / "global_step1" / "mp_rank_00_model_states.pt",
        map_location="cpu", weights_only=False,
    )
    metadata = state["args"]
    assert metadata["norm_placement"] == saved.norm_placement
    assert metadata["final_norm"] is saved.final_norm
    check_checkpoint_args(saved, metadata)

    requested = args(resume_settings)
    if mismatch:
        with pytest.raises(AssertionError, match=mismatch):
            check_checkpoint_args(requested, metadata)
        # Legacy checkpoints predate both layout fields.
        del metadata["norm_placement"], metadata["final_norm"]
    check_checkpoint_args(requested, metadata)


@pytest.mark.parametrize("placement", SANDWICH_PLACEMENTS)
@pytest.mark.cpu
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
        (dict(norm_placement=SANDWICH_INSIDE, num_layers=2,
              attention_config=[[["global", "gmlp"], 1]]), "global/flash"),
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
        (
            dict(norm_placement=SANDWICH_INSIDE, norm="rmsnorm", num_layers=0,
                 sandwich_norm_depth_init={"attention": 1, "mlp": 1}),
            "positive `num_layers`",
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
@pytest.mark.cpu
def test_invalid_norm_configuration(overrides, message):
    with pytest.raises(ValueError, match=message):
        NeoXArgs.from_dict(arg_config(**overrides))


ZERO_ATTENTION_GAIN = {"sandwich_norm_depth_init": {"attention": 0, "mlp": 1}}
ZERO_MLP_GAIN = {"sandwich_norm_depth_init": {"attention": 1, "mlp": 0}}
POSITIVE_GAINS = {"sandwich_norm_depth_init": {"attention": 0.5, "mlp": 1}}


@pytest.mark.parametrize(
    "placement,fused,overrides,warns",
    [
        (SANDWICH_INSIDE, True, ZERO_ATTENTION_GAIN, True),
        (SANDWICH_INSIDE, True, ZERO_MLP_GAIN, True),
        (SANDWICH_INSIDE, True, dict(load="checkpoint"), True),
        (SANDWICH_INSIDE, False, ZERO_MLP_GAIN, False),
        (SANDWICH_INSIDE, True, POSITIVE_GAINS, False),
        (SANDWICH_OUTSIDE, False, ZERO_ATTENTION_GAIN, True),
        (SANDWICH_OUTSIDE, True, ZERO_MLP_GAIN, True),
        (SANDWICH_OUTSIDE, False, POSITIVE_GAINS | dict(load="checkpoint"), True),
        (SANDWICH_OUTSIDE, True, dict(load="checkpoint"), True),
        (SANDWICH_OUTSIDE, True, {}, False),
        (SANDWICH_OUTSIDE, True, POSITIVE_GAINS, False),
        (SANDWICH_OUTSIDE, True, dict(norm="layernorm", load="checkpoint"), False),
        ("pre_norm", True, dict(load="checkpoint"), False),
    ],
)
@pytest.mark.cpu
def test_sandwich_gain_warnings(caplog, placement, fused, overrides, warns):
    config = arg_config(norm_placement=placement, norm="rmsnorm", rmsnorm_fusion=fused)
    args = NeoXArgs.from_dict(config | copy.deepcopy(overrides))
    fused_warning = (
        "Set rmsnorm_fusion=False when training with a zero gain. "
        "Fused RMSNorm can leave that gain frozen."
    )
    assert (fused_warning in caplog.messages) == (
        warns and placement == SANDWICH_INSIDE
    )
    assert ("Use positive attention and MLP gains" in caplog.text) == (
        warns and placement == SANDWICH_OUTSIDE
    )
    assert args.rmsnorm_fusion == fused
    assert args.sandwich_norm_depth_init == overrides.get("sandwich_norm_depth_init")


@pytest.mark.cpu
def test_direct_validation():
    _validate_norm_placement("pre_norm", True, True)
    for invalid in ("post_norm", "sandwich_norm"):
        with pytest.raises(ValueError, match="Invalid norm_placement"):
            _validate_norm_placement(invalid, False, False)
        with pytest.raises(ValueError):
            NeoXArgs.from_dict(arg_config(norm_placement=invalid))
    args = NeoXArgs.from_dict(arg_config())
    args.final_norm = 1
    with pytest.raises(ValueError, match="final_norm must be a boolean"):
        transformer.ParallelTransformerLayer(args, None, None, None, 0)


@pytest.mark.parametrize("final_norm", (False, True))
@pytest.mark.cpu
@pytest.mark.unforked
def test_final_norm_switch_keeps_pipeline_layer_slot(single_rank, final_norm):
    device, topology = single_rank
    args = NeoXArgs.from_dict(
        arg_config(final_norm=final_norm, tokenizer_type="CharLevelTokenizer")
    )
    args.build_tokenizer()
    model = GPT2ModelPipe(args, topology=topology)
    layer = model.forward_funcs[-2]
    x = torch.randn(2, 4, device=device)
    assert len(model.specs) == args.num_layers + 5
    if final_norm:
        assert isinstance(layer, transformer.NormPipe)
        assert_close(layer(x), layer.norm(x))
    else:
        assert isinstance(layer, torch.nn.Identity)
        assert layer(x) is x
        assert not list(layer.parameters())


def _distributed_comparisons(rank, world_size, store_path, dtype=torch.float32):
    """Yield native TP/SP tensors and their matching slices from a TP=1 run."""
    from megatron.model.utils import mark_norms_for_sequence_parallel_grad_sync
    from tests.unit.test_qk_layernorm import _tp_rank

    # Cover both collective paths and all supported placement/topology pairs
    # without repeating equivalent sequential and parallel combinations.
    cases = (
        ("pre_norm", False, False),
        ("pre_norm", True, True),
        (OUTSIDE, False, True),
        (INSIDE, False, False),
        (INSIDE, True, True),
        (SANDWICH_INSIDE, False, True),
        (SANDWICH_INSIDE, True, False),
        (SANDWICH_OUTSIDE, False, True),
    )
    with _tp_rank(rank, world_size, store_path) as device:
        backend = torch.distributed.get_backend()
        deepspeed.init_distributed(dist_backend=backend, auto_mpi_discovery=False)
        deepspeed.checkpointing.configure(mpu)
        mpu.model_parallel_cuda_manual_seed(31)
        x = torch.linspace(-1, 1, 32, device=device, dtype=dtype).view(4, 1, 8)
        coeff = torch.linspace(0.5, 1.5, 32, device=device, dtype=dtype).view_as(x)
        mask = torch.ones(1, 1, 4, 4, dtype=torch.bool, device=device).triu(1)

        def run_layer(placement, parallel, sp):
            tp = mpu.get_model_parallel_world_size()
            args = NeoXArgs.from_dict(
                arg_config(
                    hidden_size=8,
                    num_attention_heads=4,
                    seq_length=4,
                    max_position_embeddings=4,
                    norm="scalenorm" if placement == SANDWICH_OUTSIDE else "layernorm",
                    norm_placement=placement,
                    gpt_j_residual=parallel,
                    use_bias_in_attn_linear=placement != "pre_norm",
                    use_bias_in_mlp=placement != "pre_norm",
                    global_num_gpus=world_size,
                    model_parallel_size=tp,
                    sequence_parallel=sp,
                    mlp_multiple_of=8,
                    bias_dropout_fusion=False,
                    bias_gelu_fusion=False,
                )
            )
            # Both topologies create the same master weights before sharding.
            torch.manual_seed(101)

            def init(weight):
                return torch.nn.init.normal_(weight, std=0.1)

            layer = transformer.ParallelTransformerLayer(
                args, gpt2_attention_mask_func, init, init, 0
            ).to(device=device, dtype=dtype)
            mark_norms_for_sequence_parallel_grad_sync(layer, args)
            tokens = x.chunk(tp)[rank] if sp else x
            weights = coeff.chunk(tp)[rank] if sp else coeff
            inputs = tokens.detach().contiguous().requires_grad_(True)
            output = layer(inputs, mask)
            (output * weights).sum().backward()
            return {
                "output": output.detach(),
                "input.grad": inputs.grad,
                **{
                    name + ".grad": param.grad
                    for name, param in layer.named_parameters()
                },
            }

        # Each rank first runs an independent full model in a singleton TP group.
        mpu.destroy_model_parallel()
        mpu.initialize_model_parallel(1)
        references = [
            run_layer(placement, parallel, False) for placement, parallel, _ in cases
        ]
        mpu.destroy_model_parallel()
        mpu.initialize_model_parallel(world_size)
        for (placement, parallel, sp), reference in zip(cases, references):
            actual = run_layer(placement, parallel, sp)
            assert actual.keys() == reference.keys()
            for name, value in actual.items():
                expected = reference[name]
                if value.shape != expected.shape:
                    dim = (
                        1
                        if name
                        in ("attention.dense.weight.grad", "mlp.linear2.weight.grad")
                        else 0
                    )
                    expected = expected.chunk(world_size, dim=dim)[rank]
                label = f"{name} ({placement=}, {parallel=}, sequence_parallel={sp}, {rank=})"
                yield label, value, expected


def _run_distributed_norm_placement(rank, world_size, store_path):
    for label, actual, expected in _distributed_comparisons(
        rank, world_size, store_path
    ):
        # Tensor parallelism changes the accumulation order of FP32 gradients.
        torch.testing.assert_close(
            actual,
            expected,
            rtol=2e-4,
            atol=4e-5,
            msg=lambda details: f"{label}\n{details}",
        )


@pytest.mark.cpu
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
@pytest.mark.cpu
def test_hf_export_rejects_unrepresentable_norm_layout(config, message):
    from tools.ckpts.convert_neox_to_hf import create_config

    with pytest.raises(NotImplementedError, match=message):
        create_config(config)


@pytest.mark.cpu
def test_hf_export_accepts_explicit_pre_norm():
    from tools.ckpts.convert_neox_to_hf import create_config

    config = arg_config(
        norm_placement="pre_norm", final_norm=True, model_parallel_size=1,
        tokenizer_type="CharLevelTokenizer",
    )
    converted = create_config(config)
    assert converted.hidden_size == config["hidden_size"]
    assert converted.num_hidden_layers == config["num_layers"]
