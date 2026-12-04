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

from megatron import mpu
from megatron.model.transformer import ParallelSelfAttention
from megatron.neox_arguments import NeoXArgs


def _args(**overrides):
    config = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=1024,
        num_attention_heads=2,
        seq_length=4,
        max_position_embeddings=4,
        pos_emb="rotary",
        rotary_emb_base=1_000_000,
        rotary_pct=0.25,
        rotary_save_freqs_buffer=True,
    )
    return NeoXArgs(**{**config, **overrides})


@pytest.mark.cpu
@pytest.mark.parametrize(
    "overrides, frequency_width", [({}, 128), ({"rotary_proportional": True}, 512)]
)
def test_partial_rotary_frequencies(monkeypatch, overrides, frequency_width):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    args = _args(**overrides)
    attention = ParallelSelfAttention(
        args,
        attention_mask_func=None,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        layer_number=0,
        rotary=True,
    )

    assert attention.rotary_ndims == 128
    rotary = attention.rotary_emb
    pairs = torch.arange(64, dtype=torch.float64)
    expected = (1_000_000.0 ** (-2 * pairs / frequency_width)).float()
    torch.testing.assert_close(rotary.state_dict()["inv_freq"], expected)

    positions = torch.arange(3, dtype=torch.float32)
    angles = torch.outer(positions, expected).repeat(1, 2)[:, None, None, :]
    cos, sin = rotary(positions)
    torch.testing.assert_close(cos, angles.cos())
    torch.testing.assert_close(sin, angles.sin())
    torch.testing.assert_close(rotary.emb[:3], angles)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"pos_emb": "learned"}, "pos_emb"),
        ({"rotary_pct": 1.0}, "0 < rotary_pct < 1"),
        ({"rotary_pct": 0.0}, "0 < rotary_pct < 1"),
        ({"rotary_pct": 0.001}, "positive, even"),
        ({"rotary_pct": 0.01}, "positive, even"),
    ],
)
def test_invalid_rotary_proportional(overrides, message):
    with pytest.raises(ValueError, match=message):
        _args(rotary_proportional=True, **overrides)
