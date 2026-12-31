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

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from megatron import text_generation_utils as generation

pytestmark = pytest.mark.cpu


@pytest.fixture
def gen_args(monkeypatch):
    monkeypatch.setattr(generation.mpu, "get_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(generation.mpu, "get_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(generation.mpu, "get_model_parallel_src_rank", lambda: 0)
    monkeypatch.setattr(generation.mpu, "get_model_parallel_group", lambda: None)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *args, **kwargs: None)
    return SimpleNamespace(
        tokenizer=SimpleNamespace(eod=0, vocab_size=3),
        seq_length=16,
        padded_vocab_size=5,
        eod_mask_loss=False,
        sliding_window_width=None,
        is_pipe_parallel=False,
        return_logits=True,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_mask_padded_vocab_logits_masks_only_padding_columns(dtype):
    raw = torch.tensor([[1.0, 2.0, 3.0, 50.0, 60.0]], dtype=dtype)
    original = raw.clone()

    out = generation.mask_padded_vocab_logits(raw, vocab_size=3, inplace=False)
    assert torch.equal(raw, original)
    assert torch.equal(out[..., :3], original[..., :3])
    assert torch.all(out[..., 3:] == -float("inf"))

    in_place = generation.mask_padded_vocab_logits(raw, vocab_size=3, inplace=True)
    assert in_place is raw
    assert torch.all(raw[..., 3:] == -float("inf"))


@pytest.mark.parametrize("vocab_size", [None, 0, -1, 5, 8, False, True])
def test_mask_padded_vocab_logits_noop_when_unneeded(vocab_size):
    raw = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
    out = generation.mask_padded_vocab_logits(raw, vocab_size=vocab_size)
    assert torch.equal(out, raw)


@pytest.mark.parametrize(
    "temperature,top_k,top_p,expected_token",
    [
        (0.0, 0, 0.0, 1),
        (1.0, 1, 0.0, 1),
        (1.0, 0, 0.5, 1),
        (1.0, 0, 0.0, None),  # pure sampling must still never sample padding
        (1.0, 4, 0.0, None),  # top_k > vocab_size must still never sample padding
    ],
)
def test_stream_tokens_excludes_padded_vocab_logits(
    gen_args, temperature, top_k, top_p, expected_token
):
    raw_scores = torch.tensor([0.0, 2.0, 0.0, 100.0, 100.0])

    def forward(inputs):
        return raw_scores.expand(*inputs[0].shape, -1)

    model = Mock(device=torch.device("cpu"), module=Mock(side_effect=forward))
    torch.manual_seed(0)
    steps = list(
        generation.stream_tokens(
            gen_args,
            model,
            [[2]],
            maximum_tokens=4,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        )
    )
    assert steps
    for context_tokens, start, end, scores, _ in steps:
        token = context_tokens[0, end[0].item()].item()
        assert 0 <= token < 3
        if expected_token is not None:
            assert token == expected_token
        assert torch.all(scores[:, 3:] == -float("inf"))


@pytest.mark.parametrize("vocab_size,expected_token", [(3, 1), (4, 3)])
def test_stream_tokens_masks_after_tp_gather(
    gen_args, monkeypatch, vocab_size, expected_token
):
    gen_args.padded_vocab_size = 6
    gen_args.tokenizer.vocab_size = vocab_size
    monkeypatch.setattr(generation.mpu, "get_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(
        generation,
        "gather_from_model_parallel_region",
        lambda shard: torch.cat(
            [shard, torch.tensor([50.0, 100.0, 100.0]).expand(*shard.shape)], dim=-1
        ),
    )

    def forward(inputs):
        local = torch.tensor([0.0, 2.0, 0.0]).expand(*inputs[0].shape, -1)
        return local

    model = Mock(device=torch.device("cpu"), module=Mock(side_effect=forward))
    context_tokens, _, end, scores, _ = next(
        generation.stream_tokens(gen_args, model, [[2]], maximum_tokens=1)
    )
    assert context_tokens[0, end[0].item()].item() == expected_token
    assert torch.all(torch.isfinite(scores[0, :vocab_size]))
    assert torch.all(scores[0, vocab_size:] == -float("inf"))


def test_stream_tokens_leaves_logits_unmasked_without_vocab_size(gen_args):
    gen_args.tokenizer = SimpleNamespace(eod=0)
    raw_scores = torch.tensor([0.0, 2.0, 0.0, 100.0, 100.0])

    def forward(inputs):
        return raw_scores.expand(*inputs[0].shape, -1)

    model = Mock(device=torch.device("cpu"), module=Mock(side_effect=forward))
    context_tokens, _, end, scores, _ = next(
        generation.stream_tokens(gen_args, model, [[2]], maximum_tokens=1)
    )
    assert context_tokens[0, end[0].item()].item() == 3
    assert torch.equal(scores[0], raw_scores)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("cont,expected_greedy", [([1], True), ([2], False)])
def test_loglikelihood_tokens_excludes_padded_vocab_logits(
    monkeypatch, dtype, cont, expected_greedy
):
    pytest.importorskip("lm_eval")
    from eval_tasks.eval_adapter import EvalHarnessAdapter

    # Padding dominates raw logits; after masking, log_softmax and argmax must
    # operate strictly over [0, 3).
    raw = torch.tensor([[[0.0, 3.0, 1.0, 50.0, 50.0]]], dtype=dtype)
    adapter = EvalHarnessAdapter.__new__(EvalHarnessAdapter)
    adapter.model = Mock(module=Mock())
    adapter.tokenizer = SimpleNamespace(vocab_size=3)
    adapter._device = torch.device("cpu")
    adapter.batch_size = 1
    adapter.max_length = 8
    adapter.is_main = False
    adapter.is_pipe_parallel = False
    monkeypatch.setattr(adapter, "_model_call", lambda batch: raw.clone())

    (ll, is_greedy) = adapter._loglikelihood_tokens([(None, [2], cont)])[0]
    expected_ll = F.log_softmax(raw[0, 0, :3], dim=-1)[cont[0]].item()
    assert ll == pytest.approx(expected_ll, rel=1e-6, abs=1e-6)
    assert is_greedy is expected_greedy
