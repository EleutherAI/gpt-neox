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
from megatron.model import transformer
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.positional_embeddings import rotate_half
from megatron.model.transformer import ParallelSelfAttention
from megatron.neox_arguments import NeoXArgs

PROMPT_LENGTH = 9
DECODE_STEPS = 3


def _reference_fused_rope_cached(t, cos, sin, transpose_output_memory=False):
    """CPU stand-in for fused_rotary_positional_embedding.forward_cached.

    It keeps the kernel's shape contract (one cos/sin row per input row) and
    rotates the first cos.size(-1) channels, passing the rest through.
    """
    if t.size(0) != cos.size(0):
        raise RuntimeError(
            "expected input and cos tensor have the same sequence length"
        )
    if t.size(0) != sin.size(0):
        raise RuntimeError(
            "expected input and sin tensor have the same sequence length"
        )
    rot_dim = cos.size(-1)
    t_rot, t_pass = t[..., :rot_dim], t[..., rot_dim:]
    return torch.cat((t_rot * cos + rotate_half(t_rot) * sin, t_pass), dim=-1)


def _make_attention(monkeypatch, rope_fusion, rotary_pct, device):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so the test needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    total_length = PROMPT_LENGTH + DECODE_STEPS
    args = NeoXArgs(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        precision="fp32",
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        seq_length=total_length,
        max_position_embeddings=total_length,
        pos_emb="rotary",
        rotary_pct=rotary_pct,
        rope_fusion=rope_fusion,
        attention_dropout=0.0,
    )
    attention = ParallelSelfAttention(
        args,
        attention_mask_func=gpt2_attention_mask_func,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
        rotary=True,
        use_cache=True,
    )
    return attention.to(device).eval()


@torch.no_grad()
def _assert_cached_decode_matches_full_forward(attention, device):
    torch.manual_seed(1234)
    total_length = PROMPT_LENGTH + DECODE_STEPS
    hidden_states = torch.randn(total_length, 2, 32, device=device)
    mask = torch.ones(total_length, total_length, dtype=torch.bool, device=device)
    mask = mask.triu(1)[None, None]

    (full_output, _), _ = attention(hidden_states, mask)

    (prompt_output, layer_past), _ = attention(
        hidden_states[:PROMPT_LENGTH], mask[..., :PROMPT_LENGTH, :PROMPT_LENGTH]
    )
    torch.testing.assert_close(prompt_output, full_output[:PROMPT_LENGTH])

    for position in range(PROMPT_LENGTH, total_length):
        (step_output, layer_past), _ = attention(
            hidden_states[position : position + 1],
            mask[..., position : position + 1, : position + 1],
            layer_past=layer_past,
        )
        torch.testing.assert_close(step_output, full_output[position : position + 1])


ROTARY_PCTS = pytest.mark.parametrize(
    "rotary_pct", [1.0, 0.5], ids=["rotary-full", "rotary-partial"]
)


@pytest.mark.cpu
@ROTARY_PCTS
@pytest.mark.parametrize("rope_fusion", [False, True], ids=["unfused", "fused"])
def test_cached_decode_matches_full_forward(monkeypatch, rope_fusion, rotary_pct):
    monkeypatch.setattr(
        transformer, "fused_apply_rotary_pos_emb_cached", _reference_fused_rope_cached
    )
    attention = _make_attention(monkeypatch, rope_fusion, rotary_pct, device="cpu")
    _assert_cached_decode_matches_full_forward(attention, device="cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@ROTARY_PCTS
def test_fused_kernel_cached_decode_matches_full_forward(monkeypatch, rotary_pct):
    pytest.importorskip("fused_rotary_positional_embedding")
    attention = _make_attention(
        monkeypatch, rope_fusion=True, rotary_pct=rotary_pct, device="cuda"
    )
    _assert_cached_decode_matches_full_forward(attention, device="cuda")
