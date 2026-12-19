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

import pytest
import torch

from megatron.model.positional_embeddings import AliBi


@pytest.mark.cpu
def test_alibi_default_mp_rank_and_bounds():
    alibi = AliBi(num_heads=8)
    assert alibi.mp_size == 1
    assert alibi.mp_rank == 0
    assert alibi.slopes.shape == (8,)

    x = torch.zeros(2, 8, 4, 4)
    out = alibi(x)
    assert out.shape == (2, 8, 4, 4)

    with pytest.raises(AssertionError):
        AliBi(num_heads=8, mp_size=2, mp_rank=2)
    with pytest.raises(AssertionError):
        AliBi(num_heads=8, mp_size=2, mp_rank=-1)


@pytest.mark.cpu
def test_alibi_cache_growth_beyond_4x():
    alibi = AliBi(num_heads=8, mp_size=1, mp_rank=0)
    reference = AliBi(num_heads=8, mp_size=1, mp_rank=0)

    # Warm cache with a short sequence (length 4 -> 4x would be 16 < 32).
    _ = alibi(torch.zeros(1, 8, 4, 4))
    assert alibi.cached_seq_len == 4

    # Grow past 4 * cached_seq_len in both prefill (sq == sk) and decode (sq == 1).
    x_prefill = torch.zeros(2, 8, 32, 32)
    out_prefill = alibi(x_prefill)
    expected_prefill = reference(x_prefill)
    assert out_prefill.shape == (2, 8, 32, 32)
    assert alibi.cached_seq_len >= 32
    torch.testing.assert_close(out_prefill, expected_prefill)

    x_decode = torch.zeros(2, 8, 1, 200)
    out_decode = alibi(x_decode)
    expected_decode = reference(x_decode)
    assert out_decode.shape == (2, 8, 1, 200)
    assert alibi.cached_seq_len >= 200
    torch.testing.assert_close(out_decode, expected_decode)

    bias_decode = alibi.bias(1, 900, x_decode.device, x_decode.dtype)
    expected_bias = reference.bias(1, 900, x_decode.device, x_decode.dtype)
    assert bias_decode.shape == (8, 1, 900)
    torch.testing.assert_close(bias_decode, expected_bias)


@pytest.mark.cpu
def test_alibi_cache_dtype_matches_request():
    alibi = AliBi(num_heads=4, mp_size=1, mp_rank=0)

    bias_f32 = alibi.bias(8, 8, torch.device("cpu"), torch.float32)
    assert bias_f32.dtype == torch.float32

    bias_bf16 = alibi.bias(4, 4, torch.device("cpu"), torch.bfloat16)
    assert bias_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(bias_bf16, bias_f32[:, :4, :4].to(torch.bfloat16))

    x_bf16 = torch.zeros(1, 4, 4, 4, dtype=torch.bfloat16)
    out_bf16 = alibi(x_bf16)
    assert out_bf16.dtype == torch.bfloat16
    torch.testing.assert_close(out_bf16, bias_bf16.unsqueeze(0))
