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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rotary_pct", [1.0, 0.5])
@torch.no_grad()
def test_fused_rope_cached_decode_matches_full_forward(monkeypatch, rotary_pct):
    pytest.importorskip("fused_rotary_positional_embedding")
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    # Attention dropout is disabled, so the test needs no CUDA RNG stream.
    monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
    prompt_length, total_length = 9, 12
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
        rope_fusion=True,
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
    attention = attention.cuda().eval()
    torch.manual_seed(0)
    x = torch.randn(total_length, 2, 32, device="cuda")
    mask = torch.ones(total_length, total_length, dtype=torch.bool, device="cuda")
    mask = mask.triu(1)[None, None]

    (full_output, _), _ = attention(x, mask)
    (_, layer_past), _ = attention(
        x[:prompt_length], mask[..., :prompt_length, :prompt_length]
    )
    # Each decode step must rotate the new token at its own position.
    for position in range(prompt_length, total_length):
        (step_output, layer_past), _ = attention(
            x[position : position + 1],
            mask[..., position : position + 1, : position + 1],
            layer_past=layer_past,
        )
        torch.testing.assert_close(step_output, full_output[position : position + 1])
