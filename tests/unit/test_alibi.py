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
def test_alibi_bias_matches_closed_form_as_the_cache_grows():
    alibi = AliBi(num_heads=4)
    slopes = alibi.slopes.view(-1, 1, 1)
    # Prefill, growth past 4x the cached length, a decode step, then a cache hit
    # in another dtype.
    for seq_len_q, seq_len_k, dtype in [
        (4, 4, torch.float32),
        (32, 32, torch.float32),
        (1, 200, torch.float32),
        (3, 3, torch.bfloat16),
    ]:
        distance = torch.arange(seq_len_k).view(-1, 1) - torch.arange(seq_len_k)
        expected = -slopes * distance.clamp(min=0)
        torch.testing.assert_close(
            alibi.bias(seq_len_q, seq_len_k, torch.device("cpu"), dtype),
            expected[:, -seq_len_q:].to(dtype),
        )
