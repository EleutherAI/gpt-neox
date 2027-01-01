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
from megatron.model.gmlp import SpatialGatingUnit
from megatron.neox_arguments import NeoXArgs

pytestmark = pytest.mark.cpu


# The gate must be sliced by sequence length, not by microbatch size.
@pytest.mark.parametrize("seq_len,batch", [(16, 2), (5, 3)])
def test_spatial_gating_unit_matches_causal_reference(monkeypatch, seq_len, batch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    args = NeoXArgs(
        global_num_gpus=1,
        use_cpu_initialization=True,
        num_layers=2,
        hidden_size=64,
        num_attention_heads=4,
        attention_config=["global", "gmlp"],
        seq_length=16,
        max_position_embeddings=16,
        train_micro_batch_size_per_gpu=2,
        precision="fp32",
    )
    torch.manual_seed(0)
    d_ff = 8
    sgu = SpatialGatingUnit(args, d_ff, d_attn=None, causal=True)
    # The default init (zero weight, unit bias) hides the mixing over positions.
    torch.nn.init.normal_(sgu.proj.weight)
    torch.nn.init.normal_(sgu.proj.bias)
    x = torch.randn(seq_len, batch, 2 * d_ff)

    out = sgu(x, attention_mask=None)

    # Each position mixes the gates of itself and earlier positions only.
    res, gate = x.chunk(2, dim=-1)
    weight = sgu.proj.weight[:seq_len, :seq_len].tril()
    mixed = torch.einsum("ij,jbd->ibd", weight, sgu.norm(gate))
    expected = (mixed + sgu.proj.bias[:seq_len, None, None]) * res
    torch.testing.assert_close(out, expected)
