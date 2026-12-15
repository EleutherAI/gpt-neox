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

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from megatron.data.packed_sequence import PackedSequenceModelInputs
from megatron.model.utils import SequentialWrapper
from megatron.training import get_batch_sequential
from megatron.utils import get_ltor_masks_and_position_ids


pytestmark = pytest.mark.unforked


class _CaptureAttentionMaskLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seen_mask = None

    def forward(self, forward_input):
        tokens, position_ids, attention_mask = forward_input
        self.seen_mask = attention_mask
        return tokens, position_ids, attention_mask


@pytest.mark.parametrize("sliding_window_width", [None, 1, 2])
def test_get_batch_sequential_preserves_sliding_window_width(sliding_window_width):
    seq_len = 6
    tokens = torch.arange(1, seq_len + 1).unsqueeze(0)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    neox_args = SimpleNamespace(
        tokenizer=SimpleNamespace(eod=0),
        eod_mask_loss=False,
        sliding_window_width=sliding_window_width,
    )

    expected_mask, _, _ = get_ltor_masks_and_position_ids(
        data=tokens,
        eod_token=0,
        eod_mask_loss=False,
        sliding_window_width=sliding_window_width,
    )

    out_tokens, out_pos, out_mask = get_batch_sequential(
        (tokens, position_ids, expected_mask), neox_args
    )

    assert out_tokens is tokens
    assert out_pos is position_ids
    assert torch.equal(out_mask, expected_mask)
    if sliding_window_width is not None:
        # Positions further back than sliding_window_width must remain masked out (True).
        for i in range(seq_len):
            for j in range(seq_len):
                should_mask = (j > i) or (i - j > sliding_window_width)
                assert bool(out_mask[0, 0, i, j]) is should_mask


def test_sequential_wrapper_delivers_windowed_mask_for_pipe_parallel_zero():
    seq_len = 6
    window = 2
    tokens = torch.arange(1, seq_len + 1).unsqueeze(0)
    position_ids = torch.arange(seq_len).unsqueeze(0)
    neox_args = SimpleNamespace(
        tokenizer=SimpleNamespace(eod=0),
        eod_mask_loss=False,
        sliding_window_width=window,
    )

    expected_mask, _, _ = get_ltor_masks_and_position_ids(
        data=tokens,
        eod_token=0,
        eod_mask_loss=False,
        sliding_window_width=window,
    )

    capture_layer = _CaptureAttentionMaskLayer()
    wrapper = SequentialWrapper(
        layers=[capture_layer],
        activation_checkpoint_interval=0,
        activation_checkpoint_func=lambda fn, *args: fn(*args),
    )
    wrapper.set_batch_fn(partial(get_batch_sequential, neox_args=neox_args))

    wrapper((tokens, position_ids, expected_mask))

    assert capture_layer.seen_mask is not None
    assert torch.equal(capture_layer.seen_mask, expected_mask)


def test_get_batch_sequential_passes_through_packed_sequence_inputs():
    packed = PackedSequenceModelInputs(
        tokens=torch.tensor([[1, 2, 3]]),
        position_ids=torch.tensor([[0, 1, 2]]),
        attention_mask=torch.zeros(1, dtype=torch.bool),
        cu_seqlens=torch.tensor([0, 3], dtype=torch.int32),
        num_documents=torch.tensor(1, dtype=torch.int32),
        max_seqlen=torch.tensor(3, dtype=torch.int32),
    )
    neox_args = SimpleNamespace(
        tokenizer=SimpleNamespace(eod=0),
        eod_mask_loss=False,
        sliding_window_width=2,
    )
    assert get_batch_sequential(packed, neox_args) is packed
