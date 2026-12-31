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
from unittest.mock import Mock

import pytest
import torch

from megatron import text_generation_utils as generation
from megatron.model.utils import SequentialWrapper

pytestmark = pytest.mark.cpu


@pytest.fixture
def args(monkeypatch):
    # A single rank needs no communication.
    monkeypatch.setattr(generation.mpu, "get_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(generation.mpu, "get_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(generation.mpu, "get_model_parallel_src_rank", lambda: 0)
    monkeypatch.setattr(generation.mpu, "get_model_parallel_group", lambda: None)
    monkeypatch.setattr(torch.distributed, "broadcast", lambda *args, **kwargs: None)
    return SimpleNamespace(
        tokenizer=SimpleNamespace(eod=0),
        attention_config=["global"],
        seq_length=16,
        padded_vocab_size=2,
        eod_mask_loss=False,
        sliding_window_width=None,
        is_pipe_parallel=False,
        return_logits=True,
    )


@pytest.mark.parametrize("prompt", [[1], [1, 1]], ids=["one-token", "two-token"])
@pytest.mark.parametrize("recompute", [False, True], ids=["cached", "recompute"])
def test_return_logits_starts_at_first_decode_step(args, prompt, recompute):
    def position_logits(inputs):
        positions = inputs[1].float()
        return torch.stack((positions, positions + 1), dim=-1)  # Always pick token 1.

    maximum_tokens = 8
    steps = list(
        generation.stream_tokens(
            args,
            Mock(device=torch.device("cpu"), module=Mock(side_effect=position_logits)),
            [prompt],
            maximum_tokens=maximum_tokens,
            recompute=recompute,
        )
    )
    assert len(steps) == maximum_tokens
    logits = steps[-1][3]
    first_position = len(prompt) - 1
    expected = [
        [p, p + 1] for p in range(first_position, first_position + maximum_tokens)
    ]
    torch.testing.assert_close(logits, logits.new_tensor(expected))


class TokenSum(torch.nn.Module):
    """A stateful layer with deterministic logits that reveal any leaked or lost prefix."""

    def __init__(self):
        super().__init__()
        self.layer_past = 100  # Simulate a model previously used by another caller.

    def forward(self, inputs):
        sums = inputs[0].float().cumsum(dim=1)
        if self.layer_past is not None:
            sums += self.layer_past
        self.layer_past = sums[:, -1:]
        return torch.stack((sums, sums + 1), dim=-1)


@pytest.fixture
def cached_model():
    layer = TokenSum()
    module = SequentialWrapper(
        [layer], activation_checkpoint_interval=0, activation_checkpoint_func=None
    )
    return Mock(device=torch.device("cpu"), module=module), layer


@pytest.mark.parametrize(
    "filters",
    [{"top_p": 1.0}, dict(top_k=1, top_p=0.5)],
    ids=["neutral-top-p", "all-filters"],
)
def test_zero_temperature_ignores_filters_and_rng(args, cached_model, filters):
    model, _ = cached_model
    with torch.random.fork_rng(devices=[]):
        for seed in range(20):
            torch.random.default_generator.manual_seed(seed)
            before = torch.get_rng_state()
            (step,) = generation.stream_tokens(
                args, model, [[1]], temperature=0.0, maximum_tokens=1, **filters
            )
            tokens, start, _, scores, _ = step
            assert tokens[0, start.item()].item() == 1
            torch.testing.assert_close(scores, torch.tensor([[1.0, 2.0]]))
            assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize("top_p,count", [(0.49, 2), (0.5, 2), (0.51, 3)])
def test_top_p_keeps_shortest_prefix_reaching_mass(top_p, count):
    # Test two independent rows: uniform probabilities and a unique top token.
    logits = torch.tensor([[0.0] * 4, [10.0, 0.0, -10.0, 0.0]])
    kept = generation.filter_logits(logits, top_p=top_p).isfinite()
    assert kept[0].sum().item() == count
    assert kept[1].tolist() == [True, False, False, False]


def test_prompt_generation_honors_stop_sequence_on_cpu(args, cached_model):
    args.tokenizer.tokenize = lambda _: [0]
    args.tokenizer.detokenize = lambda tokens: "".join(map(str, tokens))
    model, _ = cached_model  # Generates token 1 at every step.
    results = generation.generate_samples_from_prompt(
        args, model, ["first", "second"], maximum_tokens=4, stop_tokens=[[1, 1]]
    )
    assert [result["context"] for result in results] == ["first", "second"]
    assert all(result["finished"] and len(result["logits"]) == 2 for result in results)
    assert [(result["text"], result["length"]) for result in results] == [("11", 2)] * 2


@pytest.mark.parametrize("recompute", [False, True], ids=["cached", "recompute"])
@pytest.mark.parametrize(
    "prompt,draws,until,expected,steps",
    [
        ("4", "1234", "23", "1", 3),  # Two-token delimiter after an answer.
        ("4", "234", "23", "", 2),  # The completion starts with the delimiter.
        ("4", "1234", ["4", "3"], "12", 3),  # Alternative single-token delimiter.
        ("4", "1234", ["3", "23"], "1", 3),  # Two suffixes match on the same step.
        ("2", "3104", "23", "31", 3),  # The prompt's 2 cannot start a match.
        ("4", "1204", "23", "12", 3),  # EOS after a partial match; keep the 2.
        ("4", "12", "23", "12", 2),  # Token budget after a partial match.
        ("4", "01", "23", "", 1),  # EOS on the first step stays excluded.
    ],
)
def test_lm_eval_strips_complete_stop(
    args, recompute, prompt, draws, until, expected, steps
):
    from eval_tasks.eval_adapter import EvalHarnessAdapter

    args.tokenizer.tokenize = args.tokenizer.encode = lambda text: list(map(int, text))
    args.tokenizer.detokenize = lambda ids: "".join(map(str, ids))
    args.recompute = recompute
    args.padded_vocab_size = 5
    sequence = iter(map(int, draws))

    def next_scores(inputs):
        scores = torch.zeros(*inputs[0].shape, args.padded_vocab_size)
        scores[..., next(sequence)] = 1
        return scores

    model = Mock(device=torch.device("cpu"), module=Mock(side_effect=next_scores))
    adapter = EvalHarnessAdapter.__new__(EvalHarnessAdapter)
    adapter.model, adapter.neox_args, adapter.tokenizer = model, args, args.tokenizer
    adapter.max_gen_toks, adapter.is_main = len(draws), True
    adapter.generate = partial(generation.generate_samples_from_prompt, args, model)
    request = SimpleNamespace(args=(prompt, {"until": until}))
    assert adapter.generate_until([request]) == [expected]
    assert model.module.call_count == steps


@pytest.mark.parametrize("recompute", [False, True], ids=["cached", "recompute"])
def test_stop_suffix_must_be_generated_by_each_row(args, cached_model, recompute):
    model, _ = cached_model  # Generates only ones.
    steps = list(
        generation.stream_tokens(
            args,
            model,
            [[0], [1, 1, 1]],
            maximum_tokens=5,
            recompute=recompute,
            stop_tokens=[[], [1, 1]],
        )
    )
    assert [done.tolist() for *_, done in steps] == [
        [False, False],  # Second row contains a stop inside its prompt.
        [True, False],  # Only the first row has generated two ones.
        [True, False],  # A prompt token plus one generated token is not a stop.
        [True, True],
    ]
    # The first row's inclusive end stays put while the second finishes.
    tokens, starts, ends, *_ = steps[-1]
    assert ends.tolist() == [2, 4]
    assert [row[a : b + 1].tolist() for row, a, b in zip(tokens, starts, ends)] == [
        [1, 1],
        [1, 1],
    ]


@pytest.mark.parametrize("recompute", [False, True], ids=["cached", "recompute"])
def test_cache_is_scoped_to_one_prompt(args, cached_model, recompute):
    model, layer = cached_model
    for prompt in [[1, 1], [1]]:
        *_, last = generation.stream_tokens(
            args, model, [prompt], maximum_tokens=3, recompute=recompute
        )
        scores = last[3][:, 0]
        expected = [sum(prompt) + i for i in range(3)]
        torch.testing.assert_close(scores, scores.new_tensor(expected))
        assert layer.layer_past is None


@pytest.mark.parametrize("stop", ["eos", "close", "error"])
def test_stream_releases_cache_on_early_exit(args, cached_model, monkeypatch, stop):
    model, layer = cached_model
    stream = generation.stream_tokens(
        args, model, [[1]], maximum_tokens=4, eos_token_id=1 if stop == "eos" else 0
    )
    next(stream)
    assert layer.layer_past is not None
    if stop == "eos":
        with pytest.raises(StopIteration):
            next(stream)
    elif stop == "close":
        stream.close()
    else:
        monkeypatch.setattr(
            layer, "forward", Mock(side_effect=RuntimeError("forward failed"))
        )
        with pytest.raises(RuntimeError, match="forward failed"):
            next(stream)
    assert layer.layer_past is None


def _make_sampling_adapter(args, device, max_gen_toks=6):
    from eval_tasks.eval_adapter import EvalHarnessAdapter

    args.tokenizer.tokenize = args.tokenizer.encode = lambda text: list(map(int, text))
    args.tokenizer.detokenize = lambda ids: "".join(map(str, ids))
    args.recompute = False
    args.padded_vocab_size = 5

    def uniform_non_eos_logits(inputs):
        scores = torch.zeros(
            *inputs[0].shape, args.padded_vocab_size, device=inputs[0].device
        )
        scores[..., 0] = -1e9
        return scores

    model = Mock(device=device, module=Mock(side_effect=uniform_non_eos_logits))
    adapter = EvalHarnessAdapter.__new__(EvalHarnessAdapter)
    adapter.model, adapter.neox_args, adapter.tokenizer = model, args, args.tokenizer
    adapter.max_gen_toks, adapter.is_main = max_gen_toks, True
    adapter.generate = partial(generation.generate_samples_from_prompt, args, model)
    return adapter, model


_RNG_DEVICES = [
    torch.device("cpu"),
    pytest.param(
        torch.device("cuda"),
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    ),
]


@pytest.mark.parametrize("device", _RNG_DEVICES, ids=["cpu", "cuda"])
def test_lm_eval_generate_until_preserves_rng_and_advances_across_requests(
    args, device
):
    adapter, model = _make_sampling_adapter(args, device)
    requests = [
        SimpleNamespace(args=("1", {"do_sample": True, "temperature": 1.0}))
        for _ in range(4)
    ]

    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(1234)
        if device.type == "cuda":
            torch.cuda.manual_seed(1234)
        cpu_before = torch.get_rng_state()
        cuda_before = (
            torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        )

        first = adapter.generate_until(requests)
        assert torch.equal(torch.get_rng_state(), cpu_before)
        if cuda_before is not None:
            assert torch.equal(torch.cuda.get_rng_state(device), cuda_before)
        assert len(set(first)) > 1
        model.module.inference_mode.assert_called_once_with(use_cache=True)
        model.module.train_mode.assert_called_once()

        second = adapter.generate_until(requests)
        assert second == first
        assert torch.equal(torch.get_rng_state(), cpu_before)
        if cuda_before is not None:
            assert torch.equal(torch.cuda.get_rng_state(device), cuda_before)
        assert model.module.inference_mode.call_count == 2
        assert model.module.train_mode.call_count == 2


@pytest.mark.parametrize("device", _RNG_DEVICES, ids=["cpu", "cuda"])
def test_lm_eval_generate_until_restores_rng_and_train_mode_on_error(args, device):
    adapter, model = _make_sampling_adapter(args, device)
    requests = [
        SimpleNamespace(args=("1", {"do_sample": True, "temperature": 1.0})),
        SimpleNamespace(args=("1", {"do_sample": True, "temperature": 0.0})),
    ]

    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(1234)
        if device.type == "cuda":
            torch.cuda.manual_seed(1234)
        cpu_before = torch.get_rng_state()
        cuda_before = (
            torch.cuda.get_rng_state(device) if device.type == "cuda" else None
        )

        with pytest.raises(ValueError, match="positive temperature"):
            adapter.generate_until(requests)

        assert torch.equal(torch.get_rng_state(), cpu_before)
        if cuda_before is not None:
            assert torch.equal(torch.cuda.get_rng_state(device), cuda_before)
        model.module.inference_mode.assert_called_once_with(use_cache=True)
        model.module.train_mode.assert_called_once()
