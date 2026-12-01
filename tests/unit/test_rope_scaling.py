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
from transformers import LlamaConfig
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from megatron.model.positional_embeddings import RotaryEmbedding


@pytest.mark.cpu
@pytest.mark.parametrize(
    "rope_scaling",
    [
        {"rope_type": "linear", "factor": 4.0},
        {
            "rope_type": "llama3",
            "factor": 32.0,
            "low_freq_factor": 1.0,
            "high_freq_factor": 4.0,
            "original_max_position_embeddings": 8192,
        },
    ],
)
def test_rope_scaling_matches_hf(rope_scaling):
    config = LlamaConfig(
        hidden_size=2048,
        num_attention_heads=32,
        rope_theta=500000.0,
        max_position_embeddings=131072,
        rope_scaling=rope_scaling,
    )
    hf_inv_freq, attention_factor = ROPE_INIT_FUNCTIONS[rope_scaling["rope_type"]](
        config, "cpu"
    )
    rotary = RotaryEmbedding(
        64, 16, base=500000, precision=torch.float32, rope_scaling=rope_scaling
    )
    assert attention_factor == 1.0
    torch.testing.assert_close(rotary.inv_freq, hf_inv_freq)
