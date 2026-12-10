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
from megatron.model.gmlp import GMLPBlock, SpatialGatingUnit
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.neox_arguments import NeoXArgs

pytestmark = pytest.mark.cpu

SEQ_LENGTH = 16
HIDDEN_SIZE = 64


@pytest.fixture(autouse=True)
def single_rank(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)


def _make_args(layer_type="gmlp", micro_batch_size=2):
    return NeoXArgs(
        global_num_gpus=1,
        use_cpu_initialization=True,
        num_layers=4,
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=4,
        attention_config=["global", layer_type, "global", "global"],
        seq_length=SEQ_LENGTH,
        max_position_embeddings=SEQ_LENGTH,
        train_micro_batch_size_per_gpu=micro_batch_size,
        partition_activations=False,
        moe_num_experts=1,
        precision="fp32",
        gmlp_attn_dim=16,
        scaled_upper_triang_masked_softmax_fusion=False,
        scaled_masked_softmax_fusion=False,
    )


def _causal_mask(seq_len):
    return torch.ones(1, 1, seq_len, seq_len, dtype=torch.bool).triu(1)


@pytest.mark.parametrize("layer_type", ["gmlp", "amlp"])
@pytest.mark.parametrize("micro_batch_size", [1, 2, SEQ_LENGTH])
def test_gmlp_block_forward_when_microbatch_differs_from_seq_length(
    layer_type, micro_batch_size
):
    torch.manual_seed(0)
    args = _make_args(layer_type, micro_batch_size)
    block = GMLPBlock(
        args,
        init_method=torch.nn.init.xavier_normal_,
        output_layer_init_method=torch.nn.init.xavier_normal_,
        layer_number=1,
        mask_fn=gpt2_attention_mask_func,
    )
    x = torch.randn(SEQ_LENGTH, micro_batch_size, HIDDEN_SIZE)

    out, _ = block((x, _causal_mask(SEQ_LENGTH)))

    assert out.shape == (SEQ_LENGTH, micro_batch_size, HIDDEN_SIZE)
    assert torch.isfinite(out).all()


# (sequence length, microbatch size): shorter than, longer than and equal to
# each other, including sequences shorter than the configured seq_length.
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


def test_spatial_gating_unit_does_not_see_future_tokens():
    torch.manual_seed(0)
    d_ff, batch, t = 8, 2, 6
    sgu = SpatialGatingUnit(_make_args(), d_ff, d_attn=None, causal=True)
    torch.nn.init.normal_(sgu.proj.weight)
    x = torch.randn(SEQ_LENGTH, batch, 2 * d_ff)
    x_future_changed = x.clone()
    x_future_changed[t + 1 :] = torch.randn_like(x_future_changed[t + 1 :])

    out = sgu(x, attention_mask=None)
    out_future_changed = sgu(x_future_changed, attention_mask=None)

    torch.testing.assert_close(out[: t + 1], out_future_changed[: t + 1])
    assert not torch.allclose(out[t + 1 :], out_future_changed[t + 1 :])
