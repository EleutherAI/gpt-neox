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

"""alibi_slope_scale multiplies the ALiBi slopes.

Falcon-RW adds its ALiBi bias before scaling the attention scores by
1 / sqrt(head_dim), so it needs alibi_slope_scale = 1 / sqrt(head_dim).
"""

import math
import os
import socket
from copy import deepcopy

import pytest
import torch
import torch.multiprocessing as mp

from megatron.model.positional_embeddings import AliBi
from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG

# Falcon-RW 1B and 7B both have head_dim 64.
HEAD_DIM = 64
FALCON_RW_SCALE = 1 / math.sqrt(HEAD_DIM)
# HF Falcon builds its ALiBi tensor in bf16. With 8 heads and 16 tokens that
# tensor is still exact, so the comparison with HF can be tight.
NUM_HEADS = 8
HIDDEN_SIZE = NUM_HEADS * HEAD_DIM
SEQ_LENGTH = 16
BATCH_SIZE = 2


def _neox_args(**updates):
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
        attention_dropout=0.0,
    )
    config.update(updates)
    return NeoXArgs.from_dict(config)


@pytest.mark.cpu
def test_default_scale_keeps_the_standard_slopes():
    alibi = AliBi(NUM_HEADS, 1, 0)
    assert torch.equal(alibi.slopes, torch.Tensor(alibi._get_slopes(NUM_HEADS)))


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("updates", "match"),
    [
        ({"alibi_slope_scale": 0.0}, "must be greater than 0"),
        (
            {"alibi_slope_scale": FALCON_RW_SCALE, "pos_emb": "rotary"},
            "only applies with pos_emb='alibi'",
        ),
    ],
)
def test_invalid_scale_is_rejected(updates, match):
    with pytest.raises(ValueError, match=match):
        _neox_args(**updates)


def _spawn(fn):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(fn, args=(port,), nprocs=1)


def _neox_attention(backend, port, **updates):
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology

    from megatron import mpu
    from megatron.model.gpt2_model import gpt2_attention_mask_func
    from megatron.model.transformer import ParallelSelfAttention

    if not torch.distributed.is_initialized():
        os.environ.update(
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            RANK="0",
            LOCAL_RANK="0",
            WORLD_SIZE="1",
        )
        deepspeed.init_distributed(dist_backend=backend, auto_mpi_discovery=False)
        topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
        mpu.initialize_model_parallel(1, topology=topology)
        checkpointing.mpu = mpu
        mpu.model_parallel_cuda_manual_seed(1234)

    init = lambda weight: torch.nn.init.normal_(weight, std=0.05)
    return ParallelSelfAttention(
        neox_args=_neox_args(**updates),
        attention_mask_func=gpt2_attention_mask_func,
        init_method=init,
        output_layer_init_method=init,
        layer_number=0,
    )


def _check_matches_hf_falcon(rank, port):
    from transformers import FalconConfig
    from transformers.models.falcon.modeling_falcon import (
        FalconAttention,
        build_alibi_tensor,
    )

    config = FalconConfig(
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_HEADS,
        alibi=True,
        bias=True,
        multi_query=False,
        new_decoder_architecture=False,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    falcon = FalconAttention(config).eval()
    with torch.no_grad():
        for param in falcon.parameters():
            param.normal_(std=0.05)

    hidden_states = torch.randn(BATCH_SIZE, SEQ_LENGTH, HIDDEN_SIZE)
    alibi = build_alibi_tensor(
        torch.ones(BATCH_SIZE, SEQ_LENGTH, dtype=torch.long), NUM_HEADS, torch.float32
    )
    causal = torch.full((SEQ_LENGTH, SEQ_LENGTH), torch.finfo(torch.float32).min)
    mask = torch.ones(1, 1, SEQ_LENGTH, SEQ_LENGTH).triu(1).bool()

    outputs = {}
    with torch.no_grad():
        expected, _ = falcon(
            hidden_states,
            alibi=alibi,
            attention_mask=causal.triu(1).expand(BATCH_SIZE, 1, -1, -1),
        )
        for scale in (FALCON_RW_SCALE, 1.0):
            neox = _neox_attention("gloo", port, alibi_slope_scale=scale).eval()
            # Both fuse Q/K/V per head as [heads, (q, k, v), head_dim].
            neox.query_key_value.weight.copy_(falcon.query_key_value.weight)
            neox.query_key_value.bias.copy_(falcon.query_key_value.bias)
            neox.dense.weight.copy_(falcon.dense.weight)
            neox.dense.bias.copy_(falcon.dense.bias)
            output, bias = neox(hidden_states.transpose(0, 1).contiguous(), mask)
            outputs[scale] = (output + bias).transpose(0, 1)

    torch.testing.assert_close(outputs[FALCON_RW_SCALE], expected)
    assert not torch.allclose(outputs[1.0], expected, atol=1e-3, rtol=1e-3)


@pytest.mark.cpu
def test_attention_matches_hf_falcon_rw():
    _spawn(_check_matches_hf_falcon)


def _check_flash_matches_non_flash(rank, port):
    torch.manual_seed(0)
    reference = _neox_attention("nccl", port, alibi_slope_scale=FALCON_RW_SCALE)
    flash = _neox_attention(
        "nccl",
        port,
        alibi_slope_scale=FALCON_RW_SCALE,
        attention_config=[[["flash"], "all"]],
    )
    flash.load_state_dict(reference.state_dict())
    reference, flash = reference.cuda().eval(), flash.cuda().half()

    hidden_states = torch.randn(SEQ_LENGTH, BATCH_SIZE, HIDDEN_SIZE, device="cuda")
    mask = torch.ones(1, 1, SEQ_LENGTH, SEQ_LENGTH, device="cuda").triu(1).bool()
    with torch.no_grad():
        output, bias = reference(hidden_states, mask)
        # Training uses flash_attn_func, eval uses flash_attn_varlen_func.
        for training in (True, False):
            flash_output, flash_bias = flash.train(training)(hidden_states.half(), mask)
            torch.testing.assert_close(
                (flash_output + flash_bias).float(),
                output + bias,
                atol=2e-3,
                rtol=2e-3,
            )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_flash_and_non_flash_attention_agree_with_scale():
    pytest.importorskip("flash_attn")
    _spawn(_check_flash_matches_non_flash)
