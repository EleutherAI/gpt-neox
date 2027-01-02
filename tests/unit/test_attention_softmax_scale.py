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

from contextlib import nullcontext

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelSelfAttention
from megatron.neox_arguments import NeoXArgs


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


def _attention(monkeypatch, args):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Dropout is off, so the CPU path needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    init = torch.nn.init.xavier_uniform_
    return ParallelSelfAttention(args, gpt2_attention_mask_func, init, init, LAYER)


def _qkv(device="cpu", dtype=torch.float32):
    generator = torch.Generator(device=device).manual_seed(1234)
    return tuple(
        torch.randn(SEQ, 2, HEADS, DIM, device=device, dtype=dtype, generator=generator)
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
