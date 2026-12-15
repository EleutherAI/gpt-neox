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

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments import arguments as neox_arguments
from megatron.utils import (
    get_attn_mask,
    get_layer_sliding_window_width,
    get_ltor_masks_and_position_ids,
    get_mask_sliding_window_width,
)
from tests.common import BASE_CONFIG

WIDTH = 4095
GEMMA2 = [[["flash_sliding", "flash"], "all"]]
COHERE2 = [[["flash_sliding", "flash_sliding", "flash_sliding", "flash"], "all"]]


def _make_neox_args(monkeypatch, flash_version="2.6.3", **updates):
    monkeypatch.setattr(neox_arguments, "version", lambda _: flash_version)
    config = deepcopy(BASE_CONFIG)
    config["global_num_gpus"] = 1
    config.update(updates)
    return NeoXArgs.from_dict(config)


def _window_args(attention_config, sliding_window_width=WIDTH):
    return SimpleNamespace(
        attention_config=attention_config,
        sliding_window_width=sliding_window_width,
    )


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
    args = _window_args(attention_config)
    layers = [
        get_layer_sliding_window_width(args, i) for i in range(len(attention_config))
    ]
    assert layers == expected_layers
    assert get_mask_sliding_window_width(args) == expected_mask


@pytest.mark.cpu
def test_no_window_without_sliding_window_width():
    args = _window_args(["flash", "global"], sliding_window_width=None)
    assert get_layer_sliding_window_width(args, 0) is None
    assert get_layer_sliding_window_width(args, 1) is None
    assert get_mask_sliding_window_width(args) is None


@pytest.mark.cpu
@pytest.mark.parametrize(
    "attention_config, expected_window",
    [
        (["global", "global"], 2),
        (["flash_sliding", "global"], None),
    ],
    ids=["window-only", "flash_sliding"],
)
def test_get_batch_sequential_mask_window(attention_config, expected_window):
    """With pipe_parallel_size 0, get_batch_sequential rebuilds the mask for every
    forward pass, so it must pick the window the same way as get_batch."""
    from megatron.training import get_batch_sequential

    tokens = torch.arange(1, 7).unsqueeze(0)
    position_ids = torch.arange(6).unsqueeze(0)
    neox_args = SimpleNamespace(
        tokenizer=SimpleNamespace(eod=0),
        eod_mask_loss=False,
        attention_config=attention_config,
        sliding_window_width=2,
    )

    _, _, mask = get_batch_sequential((tokens, position_ids, None), neox_args)

    expected, _, _ = get_ltor_masks_and_position_ids(
        data=tokens,
        eod_token=0,
        eod_mask_loss=False,
        sliding_window_width=expected_window,
    )
    assert torch.equal(mask, expected)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "attention_config, num_layers, expected",
    [
        (GEMMA2, 4, ["flash_sliding", "flash"] * 2),
        (COHERE2, 4, ["flash_sliding"] * 3 + ["flash"]),
        (COHERE2, 8, (["flash_sliding"] * 3 + ["flash"]) * 2),
    ],
    ids=["gemma2", "cohere2", "cohere2-8-layers"],
)
def test_flash_sliding_patterns_expand(
    monkeypatch, attention_config, num_layers, expected
):
    neox_args = _make_neox_args(
        monkeypatch,
        num_layers=num_layers,
        attention_config=attention_config,
        sliding_window_width=WIDTH,
    )
    assert neox_args.attention_config == expected


@pytest.mark.cpu
def test_flash_sliding_supports_gqa(monkeypatch):
    neox_args = _make_neox_args(
        monkeypatch,
        num_layers=4,
        num_kv_heads=2,
        attention_config=COHERE2,
        sliding_window_width=WIDTH,
    )
    assert neox_args.num_kv_heads < neox_args.num_attention_heads


@pytest.mark.cpu
def test_flash_sliding_requires_sliding_window_width(monkeypatch):
    with pytest.raises(AssertionError, match="requires sliding_window_width"):
        _make_neox_args(monkeypatch, attention_config=GEMMA2)


@pytest.mark.cpu
def test_flash_sliding_requires_flash_attn_2_3(monkeypatch):
    with pytest.raises(AssertionError, match="must be >= 2.3.0"):
        _make_neox_args(
            monkeypatch,
            flash_version="2.2.0",
            attention_config=GEMMA2,
            sliding_window_width=WIDTH,
        )


@pytest.mark.cpu
def test_sliding_window_rejects_alibi_triton_fallback(monkeypatch):
    # flash-attn < 2.4.0.post1 runs AliBi through a triton kernel that has no window
    with pytest.raises(AssertionError, match="AliBi with sliding window"):
        _make_neox_args(
            monkeypatch,
            flash_version="2.3.6",
            pos_emb="alibi",
            attention_config=GEMMA2,
            sliding_window_width=WIDTH,
        )


@pytest.mark.cpu
def test_attention_softmax_clipping_rejects_flash_sliding(monkeypatch):
    with pytest.raises(ValueError, match="attention types: flash_sliding"):
        _make_neox_args(
            monkeypatch,
            attn_softmax_clipping=True,
            attention_config=[[["flash_sliding"], "all"]],
            sliding_window_width=WIDTH,
        )


@pytest.mark.cpu
@pytest.mark.parametrize("architecture", ["neox", "llama", "mistral"])
@pytest.mark.parametrize(
    "attention_config",
    [GEMMA2, ["flash_sliding", "flash"]],
    ids=["pattern", "expanded"],
)
def test_hf_export_rejects_flash_sliding(architecture, attention_config):
    from tools.ckpts import convert_neox_to_hf

    config = {
        "attention-config": attention_config,
        "sliding-window-width": WIDTH,
        "use-bias-in-attn-linear": "none",
    }
    with pytest.raises(NotImplementedError, match="flash_sliding"):
        convert_neox_to_hf.create_config(config, architecture=architecture)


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
