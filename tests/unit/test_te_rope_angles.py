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

import math

import pytest
import torch

from megatron.model.positional_embeddings import RotaryEmbedding


@pytest.mark.cpu
@pytest.mark.parametrize(
    "precision, position",
    [
        # First positions that bf16 and fp16 can't hold exactly (257 -> 256, 2049 -> 2048)
        (torch.bfloat16, 257),
        (torch.float16, 2049),
        (torch.float32, 2049),
    ],
    ids=["bf16", "fp16", "fp32"],
)
def test_te_rope_angles_stay_fp32(monkeypatch, precision, position):
    # get_emb moves the angles to the GPU; keep them on the CPU here
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    rotary = RotaryEmbedding(64, position + 1, precision=precision)
    emb = rotary.get_emb()

    # Transformer Engine takes cos/sin of these angles before casting to the
    # model dtype, so they must reach it unrounded
    assert emb.dtype == torch.float32
    # The first frequency pair has inv_freq == 1, so its angle is the position
    angle = emb[position, 0, 0, 0]
    assert angle.item() == position
    assert torch.cos(angle).item() == pytest.approx(math.cos(position), abs=1e-6)

    # TE's rotation matches the cos/sin cache of the non-TE path
    torch.testing.assert_close(torch.cos(emb).to(precision), rotary.cos_cached)
    torch.testing.assert_close(torch.sin(emb).to(precision), rotary.sin_cached)
