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

"""
SpatialGatingUnit receives [sequence, batch, hidden] activations, so its causal
gate must be sliced by the sequence length rather than the microbatch size.
"""

import pytest
import torch

from megatron import mpu
from megatron.model.gmlp import SpatialGatingUnit
from megatron.neox_arguments import NeoXArgs

pytestmark = pytest.mark.cpu

SEQ_LENGTH = 16
HIDDEN_SIZE = 64


@pytest.fixture(autouse=True)
def single_rank(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)


def _make_args():
    return NeoXArgs(
        global_num_gpus=1,
        use_cpu_initialization=True,
        num_layers=4,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=4,
        attention_config=["global", "gmlp", "global", "global"],
        seq_length=SEQ_LENGTH,
        max_position_embeddings=SEQ_LENGTH,
        train_micro_batch_size_per_gpu=2,
        partition_activations=False,
        moe_num_experts=1,
        precision="fp32",
        gmlp_attn_dim=16,
        scaled_upper_triang_masked_softmax_fusion=False,
        scaled_masked_softmax_fusion=False,
    )


# Sequence lengths shorter than, longer than and equal to the microbatch size.
@pytest.mark.parametrize(
    "seq_len,batch", [(SEQ_LENGTH, 2), (SEQ_LENGTH, 1), (5, 3), (4, 8)]
)
def test_spatial_gating_unit_matches_causal_reference(seq_len, batch):
    torch.manual_seed(0)
    d_ff = 8
    sgu = SpatialGatingUnit(_make_args(), d_ff, d_attn=None, causal=True)
    # The default init (zero weight, unit bias) would hide the mixing over
    # sequence positions, so use random weights.
    torch.nn.init.normal_(sgu.proj.weight)
    torch.nn.init.normal_(sgu.proj.bias)
    x = torch.randn(seq_len, batch, 2 * d_ff)

    out = sgu(x, attention_mask=None)

    res, gate = x.chunk(2, dim=-1)
    gate = sgu.norm(gate)
    weight = sgu.proj.weight[:seq_len, :seq_len].tril()
    bias = sgu.proj.bias[:seq_len]
    expected = (torch.einsum("ij,jbd->ibd", weight, gate) + bias[:, None, None]) * res
    assert out.shape == (seq_len, batch, d_ff)
    torch.testing.assert_close(out, expected)
