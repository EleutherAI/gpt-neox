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
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron import mpu
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelSelfAttention
from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG


def _attention(monkeypatch, device="cpu", **overrides):
    config = deepcopy(BASE_CONFIG)
    # Four heads of width 8 give a query width of 32, not hidden_size.
    config.update(
        global_num_gpus=1,
        hidden_size=12,
        num_attention_heads=4,
        head_dim=8,
        pos_emb="rotary",
        rotary_pct=0.5,
        precision="fp32",
        seq_length=8,
        max_position_embeddings=8,
        use_cpu_initialization=True,
    )
    config.update(overrides)
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device(device))
    monkeypatch.setattr(
        mpu, "get_cuda_rng_tracker", lambda: SimpleNamespace(fork=nullcontext)
    )
    init = torch.nn.init.xavier_uniform_
    return ParallelSelfAttention(
        NeoXArgs.from_dict(config),
        gpt2_attention_mask_func,
        init,
        init,
        layer_number=0,
        rotary=True,
        use_cache=True,
    ).to(device)


def _causal_mask(length, device="cpu"):
    return torch.ones(1, 1, length, length, dtype=torch.bool, device=device).triu(1)


@pytest.mark.cpu
@pytest.mark.parametrize("num_kv_heads", [None, 2])
def test_cached_decode_matches_full_forward(monkeypatch, num_kv_heads):
    torch.manual_seed(0)
    attention = _attention(monkeypatch, num_kv_heads=num_kv_heads)
    x = torch.randn(5, 2, 12)
    (full, _), _ = attention(x, _causal_mask(5))
    (_, cache), _ = attention(x[:4], _causal_mask(4))
    decode_mask = torch.zeros(1, 1, 1, 5, dtype=torch.bool)
    (decoded, _), _ = attention(x[4:], decode_mask, layer_past=cache)
    torch.testing.assert_close(decoded, full[4:])


@pytest.mark.unforked
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_kv_heads", [None, 2])
def test_flash_attention_matches_global(monkeypatch, num_kv_heads):
    pytest.importorskip("flash_attn")
    torch.manual_seed(0)
    kwargs = dict(device="cuda", num_kv_heads=num_kv_heads, precision="bfloat16")
    reference = _attention(monkeypatch, **kwargs).bfloat16()
    flash = _attention(
        monkeypatch, attention_config=[[["flash"], "all"]], **kwargs
    ).bfloat16()
    flash.load_state_dict(reference.state_dict())
    reference.use_cache = flash.use_cache = False
    x = torch.randn(6, 2, 12, device="cuda", dtype=torch.bfloat16)
    expected, _ = reference(x, _causal_mask(6, "cuda"))
    actual, _ = flash(x, _causal_mask(6, "cuda"))
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)
