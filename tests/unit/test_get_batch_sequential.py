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

from megatron.model.utils import SequentialWrapper
from megatron.training import get_batch_sequential
from megatron.utils import get_ltor_masks_and_position_ids

pytestmark = pytest.mark.cpu


class _CaptureMask(torch.nn.Module):
    def forward(self, forward_input):
        self.mask = forward_input[2]
        return forward_input


def test_sequential_wrapper_delivers_windowed_mask():
    # Without pipeline parallelism the model runs as a SequentialWrapper, which
    # rebuilds the attention mask with get_batch_sequential.
    tokens = torch.arange(1, 7).unsqueeze(0)
    position_ids = torch.arange(6).unsqueeze(0)
    neox_args = SimpleNamespace(
        tokenizer=SimpleNamespace(eod=0),
        eod_mask_loss=False,
        attention_config=["global"],
        sliding_window_width=2,
    )
    expected_mask, _, _ = get_ltor_masks_and_position_ids(
        data=tokens, eod_token=0, eod_mask_loss=False, sliding_window_width=2
    )
    layer = _CaptureMask()
    wrapper = SequentialWrapper(
        layers=[layer],
        activation_checkpoint_interval=0,
        activation_checkpoint_func=None,
    )
    wrapper.set_batch_fn(partial(get_batch_sequential, neox_args=neox_args))

    wrapper((tokens, position_ids, expected_mask))

    assert torch.equal(layer.mask, expected_mask)
