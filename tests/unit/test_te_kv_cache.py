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
from megatron.model.positional_embeddings import RotaryEmbedding
from megatron.model.transformer import ParallelTransformerLayer
from megatron.model.utils import _set_use_cache
from megatron.neox_arguments import NeoXArgs

pytestmark = [
    pytest.mark.unforked,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]

HIDDEN_SIZE = 32
NUM_HEADS = 4
PROMPT_LENGTH = 8
SEQ_LENGTH = PROMPT_LENGTH + 3


def _causal_mask():
    mask = torch.ones(SEQ_LENGTH, SEQ_LENGTH, dtype=torch.bool, device="cuda")
    return mask.triu(1)[None, None]


def _decode_steps():
    """(start, end) of the prompt, then of each generated token."""
    ends = range(PROMPT_LENGTH, SEQ_LENGTH + 1)
    return zip((0, *ends[:-1]), ends)


@pytest.mark.parametrize(
    "rotary_dim", [8, 4, None], ids=["rotary-full", "rotary-partial", "none"]
)
@pytest.mark.parametrize("num_gqa_groups", [None, 2], ids=["mha", "gqa"])
@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no-bias"])
@torch.no_grad()
def test_te_attention_kv_cache_matches_full_forward(rotary_dim, num_gqa_groups, bias):
    pytest.importorskip("transformer_engine")
    from megatron.model.transformer_engine import TEMultiheadAttention, te

    torch.manual_seed(1234)
    attention = TEMultiheadAttention.__new__(TEMultiheadAttention)
    te.pytorch.MultiheadAttention.__init__(
        attention,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_HEADS,
        num_gqa_groups=num_gqa_groups,
        attention_dropout=0.0,
        layer_number=1,
        params_dtype=torch.bfloat16,
        device="cuda",
        qkv_format="sbhd",
        fuse_qkv_params=True,
        bias=bias,
        return_bias=bias,
    )
    attention.rope_emb = (
        rotary_dim
        and RotaryEmbedding(
            rotary_dim, max_seq_len=SEQ_LENGTH, precision=torch.bfloat16
        ).get_emb()
    )
    hidden_states = (
        torch.randn(SEQ_LENGTH, 2, HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
        * 0.2
    )
    mask = _causal_mask()

    attention.use_cache = False
    expected, _ = attention(hidden_states, mask)

    attention.use_cache = True
    layer_past = None
    for start, end in _decode_steps():
        (output, presents), _ = attention(
            hidden_states[start:end], mask, layer_past=layer_past
        )
        torch.testing.assert_close(output, expected[start:end], atol=1e-2, rtol=1e-2)
        kv_heads = num_gqa_groups or NUM_HEADS
        assert presents.shape == (2, end, 2, kv_heads, HIDDEN_SIZE // NUM_HEADS)
        if layer_past is not None:
            torch.testing.assert_close(presents[:, :start], layer_past, rtol=0, atol=0)
        layer_past = presents


@torch.no_grad()
def test_te_decoder_block_kv_cache_matches_full_forward(monkeypatch):
    pytest.importorskip("transformer_engine")
    from megatron.model import transformer_engine

    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    monkeypatch.setattr(
        transformer_engine, "get_tensor_model_parallel_group", lambda: None
    )
    # Dropout is disabled, so no model-parallel CUDA RNG stream is needed.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_HEADS,
        seq_length=SEQ_LENGTH,
        max_position_embeddings=SEQ_LENGTH,
        precision="bfloat16",
        pos_emb="rotary",
        te_mha=True,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )
    torch.manual_seed(1234)
    layer = ParallelTransformerLayer(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
    )
    layer = layer.cuda().eval()
    x = torch.randn(SEQ_LENGTH, 1, HIDDEN_SIZE, device="cuda", dtype=torch.bfloat16)
    mask = _causal_mask()
    expected = layer(x, mask)

    # Turns on the cache the way GPT2ModelPipe.inference_mode does.
    _set_use_cache([layer], True)
    for start, end in _decode_steps():
        output = layer(x[start:end], mask)
        torch.testing.assert_close(output, expected[start:end], atol=2e-2, rtol=2e-2)
        assert layer.layer_past.shape[:3] == (2, end, 1)
