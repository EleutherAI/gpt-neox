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

"""alibi_slope_scale multiplies the ALiBi slopes in every ALiBi attention path.

Falcon-RW adds its ALiBi bias before scaling the attention scores by
1 / sqrt(head_dim), so it needs alibi_slope_scale = 1 / sqrt(head_dim).
"""

import math
import os
import socket
from copy import deepcopy
from time import monotonic

import pytest
import torch
import torch.multiprocessing as mp

from megatron.model.positional_embeddings import AliBi
from megatron.model.transformer import ParallelSelfAttention
from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG

# Falcon-RW 1B and 7B both have head_dim 64, so their scale is 1 / 8.
HEAD_DIM = 64
FALCON_RW_SCALE = 1 / math.sqrt(HEAD_DIM)
# HF Falcon builds its ALiBi tensor in bf16. With 8 heads the slopes are powers
# of two and, for short sequences, slope * position is exact in bf16, so HF's
# eager attention is exact ALiBi and the comparison below can be tight.
NUM_HEADS = 8
HIDDEN_SIZE = NUM_HEADS * HEAD_DIM
SEQ_LENGTH = 16
BATCH_SIZE = 2
_TP_TEST_TIMEOUT_SECONDS = 300


def _config(**updates):
    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=1,
        use_cpu_initialization=True,
        precision="fp32",
        num_layers=1,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_HEADS,
        seq_length=SEQ_LENGTH,
        max_position_embeddings=SEQ_LENGTH,
        pos_emb="alibi",
        attention_config=[[["global"], "all"]],
        scaled_upper_triang_masked_softmax_fusion=False,
        scaled_masked_softmax_fusion=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    config.update(updates)
    return config


def _make_neox_args(**updates):
    return NeoXArgs.from_dict(_config(**updates))


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------


@pytest.mark.cpu
def test_alibi_slope_scale_defaults_to_one():
    assert _make_neox_args().alibi_slope_scale == 1.0


@pytest.mark.cpu
@pytest.mark.parametrize("scale", [FALCON_RW_SCALE, 0.5, 2.0])
def test_positive_scale_is_accepted_with_alibi(scale):
    assert _make_neox_args(alibi_slope_scale=scale).alibi_slope_scale == scale


@pytest.mark.cpu
@pytest.mark.parametrize("scale", [0.0, -FALCON_RW_SCALE])
def test_non_positive_scale_is_rejected(scale):
    with pytest.raises(ValueError, match="alibi_slope_scale must be greater"):
        _make_neox_args(alibi_slope_scale=scale)


@pytest.mark.cpu
@pytest.mark.parametrize("pos_emb", ["rotary", "learned", "none"])
def test_scale_without_alibi_is_rejected(pos_emb):
    with pytest.raises(ValueError, match="only applies with pos_emb='alibi'"):
        _make_neox_args(pos_emb=pos_emb, alibi_slope_scale=FALCON_RW_SCALE)


@pytest.mark.cpu
@pytest.mark.parametrize("pos_emb", ["rotary", "learned", "none"])
def test_default_scale_is_accepted_without_alibi(pos_emb):
    assert _make_neox_args(pos_emb=pos_emb).alibi_slope_scale == 1.0


# ---------------------------------------------------------------------------
# AliBi module: every path reads the scaled slopes
# ---------------------------------------------------------------------------

SHARDS = pytest.mark.parametrize(
    ("num_heads", "mp_size", "mp_rank"),
    [(8, 1, 0), (12, 1, 0), (32, 1, 0), (32, 2, 0), (32, 2, 1)],
    ids=["8h", "12h", "32h", "32h-tp2-rank0", "32h-tp2-rank1"],
)


@pytest.mark.cpu
@SHARDS
def test_default_scale_keeps_the_standard_slopes(num_heads, mp_size, mp_rank):
    alibi = AliBi(num_heads, mp_size, mp_rank)
    slice_size = num_heads // mp_size
    standard = torch.Tensor(alibi._get_slopes(num_heads))[
        mp_rank * slice_size : (mp_rank + 1) * slice_size
    ]
    assert torch.equal(alibi.slopes, standard)
    assert torch.equal(AliBi(num_heads, mp_size, mp_rank, 1.0).slopes, standard)


@pytest.mark.cpu
@SHARDS
@pytest.mark.parametrize("scale", [FALCON_RW_SCALE, 0.3])
def test_slopes_are_scaled(num_heads, mp_size, mp_rank, scale):
    standard = AliBi(num_heads, mp_size, mp_rank).slopes
    scaled = AliBi(num_heads, mp_size, mp_rank, slope_scale=scale).slopes
    torch.testing.assert_close(scaled, standard * scale, rtol=0, atol=0)


def _bias_from_forward(alibi, seq_len_q, seq_len_k):
    # forward() adds the bias to the scores it is given: [b, np, sq, sk]
    zeros = torch.zeros(1, alibi.slopes.shape[0], seq_len_q, seq_len_k)
    return alibi(zeros)[0]


@pytest.mark.cpu
@pytest.mark.parametrize("scale", [1.0, FALCON_RW_SCALE])
def test_bias_paths_use_the_scaled_slopes(scale):
    num_heads = 4
    standard = AliBi(num_heads, 1, 0)
    scaled = AliBi(num_heads, 1, 0, slope_scale=scale)

    # Exact ALiBi: -slope * (i - j) for keys j <= i, 0 above the diagonal.
    i = torch.arange(SEQ_LENGTH).view(-1, 1)
    j = torch.arange(SEQ_LENGTH).view(1, -1)
    distance = torch.tril(i - j).float()
    expected = -scale * standard.slopes.view(-1, 1, 1) * distance

    # Non-flash training path (forward with sq == sk).
    torch.testing.assert_close(
        _bias_from_forward(scaled, SEQ_LENGTH, SEQ_LENGTH), expected
    )
    # Inference with a KV cache (forward with sq == 1), from the cached matrix.
    torch.testing.assert_close(
        _bias_from_forward(scaled, 1, SEQ_LENGTH), expected[:, -1:, :]
    )
    # bias(), used by the Triton flash path.
    fresh = AliBi(num_heads, 1, 0, slope_scale=scale)
    torch.testing.assert_close(
        fresh.bias(SEQ_LENGTH, SEQ_LENGTH, "cpu", torch.float32), expected
    )
    torch.testing.assert_close(
        fresh.bias(1, SEQ_LENGTH, "cpu", torch.float32), expected[:, -1:, :]
    )


@pytest.mark.cpu
@pytest.mark.parametrize("scale", [1.0, FALCON_RW_SCALE])
def test_flash_attention_gets_the_scaled_slopes(scale):
    # The flash-attn path passes alibi_embed.slopes to flash-attn as alibi_slopes.
    attention = ParallelSelfAttention.__new__(ParallelSelfAttention)
    torch.nn.Module.__init__(attention)
    attention.__dict__.update(
        sliding_window_width=None,
        pos_emb="alibi",
        alibi_embed=AliBi(NUM_HEADS, 1, 0, slope_scale=scale),
    )
    kwargs = attention._flash_attention_kwargs(torch.device("cpu"))
    expected = AliBi(NUM_HEADS, 1, 0).slopes * scale
    torch.testing.assert_close(kwargs["alibi_slopes"], expected, rtol=0, atol=0)
    assert kwargs["alibi_slopes"].dtype == torch.float32


# ---------------------------------------------------------------------------
# Attention output against HF FalconAttention (eager, ALiBi)
# ---------------------------------------------------------------------------


def _init_distributed(rank, world_size, port, backend="gloo"):
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology

    from megatron import mpu

    torch.set_num_threads(1)
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
    )
    deepspeed.init_distributed(dist_backend=backend, auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=world_size, num_dp=1)
    mpu.initialize_model_parallel(world_size, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)


def _neox_attention(**updates):
    from megatron.model.gpt2_model import gpt2_attention_mask_func

    neox_args = _make_neox_args(**updates)
    init = lambda weight: torch.nn.init.normal_(weight, std=0.02)
    return ParallelSelfAttention(
        neox_args=neox_args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=init,
        output_layer_init_method=init,
        layer_number=0,
    )


def _copy_falcon_weights(neox, falcon, tp, rank):
    # Both fuse Q/K/V as [heads, (q, k, v), head_dim], so the QKV rows for a
    # tensor-parallel rank's heads are one contiguous chunk of Falcon's rows.
    with torch.no_grad():
        qkv = neox.query_key_value
        qkv.weight.copy_(falcon.query_key_value.weight.chunk(tp, dim=0)[rank])
        qkv.bias.copy_(falcon.query_key_value.bias.chunk(tp, dim=0)[rank])
        neox.dense.weight.copy_(falcon.dense.weight.chunk(tp, dim=1)[rank])
        neox.dense.bias.copy_(falcon.dense.bias)


def _falcon_rw_attention():
    from transformers import FalconConfig
    from transformers.models.falcon.modeling_falcon import FalconAttention

    # Falcon-RW: ALiBi, fused MHA QKV with biases, no new decoder architecture.
    config = FalconConfig(
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_HEADS,
        alibi=True,
        bias=True,
        multi_query=False,
        new_decoder_architecture=False,
        parallel_attn=False,
        attention_dropout=0.0,
        hidden_dropout=0.0,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    falcon = FalconAttention(config).eval()
    with torch.no_grad():
        for param in falcon.parameters():
            param.normal_(std=0.05)
    return falcon


def _falcon_output(falcon, hidden_states, alibi_multiplier=1.0):
    from transformers.models.falcon.modeling_falcon import build_alibi_tensor

    batch, seq = hidden_states.shape[:2]
    alibi = build_alibi_tensor(
        torch.ones(batch, seq, dtype=torch.long), NUM_HEADS, torch.float32
    )
    causal = torch.full((seq, seq), torch.finfo(torch.float32).min).triu(1)
    with torch.no_grad():
        output, _ = falcon(
            hidden_states,
            alibi=alibi * alibi_multiplier,
            attention_mask=causal.expand(batch, 1, seq, seq),
        )
    return output


def _neox_output(neox, hidden_states):
    seq = hidden_states.shape[1]
    mask = torch.ones(1, 1, seq, seq).triu(1).bool()
    with torch.no_grad():
        output, bias = neox(hidden_states.transpose(0, 1).contiguous(), mask)
    return (output + bias).transpose(0, 1)


def _check_matches_falcon(rank, tp, port):
    from megatron import mpu

    _init_distributed(rank, tp, port)
    assert mpu.get_model_parallel_world_size() == tp

    falcon = _falcon_rw_attention()
    hidden_states = torch.randn(
        BATCH_SIZE, SEQ_LENGTH, HIDDEN_SIZE, generator=torch.Generator().manual_seed(1)
    )
    reference = _falcon_output(falcon, hidden_states)

    outputs = {}
    for scale in (None, 1.0, FALCON_RW_SCALE):
        updates = {"global_num_gpus": tp, "model_parallel_size": tp}
        if scale is not None:
            updates["alibi_slope_scale"] = scale
        neox = _neox_attention(**updates).eval()
        _copy_falcon_weights(neox, falcon, tp, rank)
        outputs[scale] = _neox_output(neox, hidden_states)

    # With Falcon-RW's scale, NeoX matches HF Falcon's eager ALiBi attention.
    torch.testing.assert_close(
        outputs[FALCON_RW_SCALE], reference, atol=1e-5, rtol=1e-5
    )
    # Without it, it doesn't: the standard slopes are sqrt(head_dim) too steep.
    assert not torch.allclose(outputs[1.0], reference, atol=1e-3, rtol=1e-3)
    # A scale of 1.0 is the default and gives standard ALiBi, which HF's eager
    # attention also computes when its ALiBi tensor is multiplied by sqrt(head_dim).
    assert torch.equal(outputs[1.0], outputs[None])
    torch.testing.assert_close(
        outputs[1.0],
        _falcon_output(falcon, hidden_states, alibi_multiplier=math.sqrt(HEAD_DIM)),
        atol=1e-5,
        rtol=1e-5,
    )


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(fn, nprocs, *args):
    deadline = monotonic() + _TP_TEST_TIMEOUT_SECONDS
    context = mp.spawn(
        fn, args=(nprocs, _free_port(), *args), nprocs=nprocs, join=False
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


@pytest.mark.cpu
@pytest.mark.parametrize("tp", [1, 2], ids=["tp1", "tp2"])
def test_attention_matches_hf_falcon_rw(tp):
    pytest.importorskip("transformers")
    _spawn(_check_matches_falcon, tp)


# ---------------------------------------------------------------------------
# Flash and non-flash paths agree with the scale applied
# ---------------------------------------------------------------------------


def _check_flash_matches_global(rank, world_size, port):
    _init_distributed(rank, world_size, port, backend="nccl")
    torch.cuda.set_device(rank)

    hidden_states = torch.randn(
        SEQ_LENGTH,
        BATCH_SIZE,
        HIDDEN_SIZE,
        generator=torch.Generator().manual_seed(1),
    ).cuda()
    mask = torch.ones(1, 1, SEQ_LENGTH, SEQ_LENGTH, device="cuda").triu(1).bool()

    flash_outputs = {}
    for scale in (1.0, FALCON_RW_SCALE):
        torch.manual_seed(0)
        reference = _neox_attention(alibi_slope_scale=scale).cuda()
        with torch.no_grad():
            for param in reference.parameters():
                param.normal_(std=0.05)
        flash = _neox_attention(
            alibi_slope_scale=scale, attention_config=[[["flash"], "all"]]
        )
        flash.load_state_dict(reference.state_dict())
        flash = flash.cuda().half()
        assert flash.use_flash_attention and not flash.use_triton

        with torch.no_grad():
            output, bias = reference.eval()(hidden_states, mask)
            expected = output + bias
            # Training uses flash_attn_func, eval uses flash_attn_varlen_func.
            for training in (True, False):
                flash.train(training)
                output, bias = flash(hidden_states.half(), mask)
                actual = (output + bias).float()
                torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
        flash_outputs[scale] = actual

    # The scale changes the flash path's output, so it is not ignored there.
    assert not torch.allclose(
        flash_outputs[1.0], flash_outputs[FALCON_RW_SCALE], atol=1e-2, rtol=1e-2
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_flash_and_non_flash_attention_agree_with_scale():
    flash_attn = pytest.importorskip("flash_attn")
    from packaging.version import Version

    if Version(flash_attn.__version__) < Version("2.4.0.post1"):
        pytest.skip("flash-attn ALiBi support needs flash-attn >= 2.4.0.post1")
    _spawn(_check_flash_matches_global, 1)
