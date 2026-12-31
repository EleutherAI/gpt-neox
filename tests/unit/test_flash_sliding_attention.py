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
`flash_sliding` layers use a sliding window and every other layer uses full
attention. Configs without `flash_sliding` keep the window on every layer.
"""

from types import SimpleNamespace

import pytest
import torch

from megatron.utils import (
    get_attn_mask,
    get_layer_sliding_window_width,
    get_mask_sliding_window_width,
)

WIDTH = 4095


@pytest.mark.cpu
@pytest.mark.parametrize(
    "attention_config, expected_layers, expected_mask",
    [
        # without flash_sliding, the window applies to every layer, as before
        (["flash", "flash"], [WIDTH, WIDTH], WIDTH),
        (["global", "global"], [WIDTH, WIDTH], WIDTH),
        # with flash_sliding, only those layers get the window
        (["flash_sliding", "flash"], [WIDTH, None], None),
        (["flash_sliding", "global"], [WIDTH, None], None),
        (
            ["flash_sliding", "flash_sliding", "flash_sliding", "flash"],
            [WIDTH, WIDTH, WIDTH, None],
            None,
        ),
    ],
)
def test_sliding_window_width_per_layer(
    attention_config, expected_layers, expected_mask
):
    args = SimpleNamespace(
        attention_config=attention_config, sliding_window_width=WIDTH
    )
    layers = [
        get_layer_sliding_window_width(args, i) for i in range(len(attention_config))
    ]
    assert layers == expected_layers
    assert get_mask_sliding_window_width(args) == expected_mask


@pytest.mark.unforked
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("sliding_window_width", [2, None], ids=["sliding", "full"])
def test_flash_window_matches_attention_mask(sliding_window_width):
    """A flash layer's window covers the same tokens as the shared mask's window."""
    flash_attn = pytest.importorskip("flash_attn.flash_attn_interface")
    from megatron.model.transformer import ParallelSelfAttention

    torch.manual_seed(1234)
    batch, seq_length, heads, head_dim = 2, 8, 2, 16
    query, key, value = (
        torch.randn(
            batch, seq_length, heads, head_dim, device="cuda", dtype=torch.float16
        )
        for _ in range(3)
    )

    attention = SimpleNamespace(
        sliding_window_width=sliding_window_width, pos_emb="none"
    )
    output = flash_attn.flash_attn_func(
        query,
        key,
        value,
        causal=True,
        **ParallelSelfAttention._flash_attention_kwargs(attention, query.device),
    )

    # True marks the positions a token may not attend to
    mask = get_attn_mask(seq_length, query.device, sliding_window_width)
    scores = torch.einsum("bqhd,bkhd->bhqk", query.float(), key.float())
    scores = scores / head_dim**0.5
    scores = scores.masked_fill(mask, float("-inf"))
    reference = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), value.float())

    torch.testing.assert_close(output.float(), reference, atol=2e-3, rtol=2e-3)
