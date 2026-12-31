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

import pytest
import torch
import torch.nn.functional as F
from deepspeed.runtime.pipe.engine import PipelineEngine

from eval_tasks import eval_adapter
from eval_tasks.eval_adapter import EvalHarnessAdapter

pytestmark = pytest.mark.cpu


class FakeModule:
    def __init__(self):
        self.mode_history = []

    def inference_mode(self, use_cache=False):
        self.mode_history.append(("inference", use_cache))

    def train_mode(self):
        self.mode_history.append(("train", None))


class FakePipelineModel:
    def __init__(self):
        # Keep model.is_pipe_parallel False so CPU-only tests exercise
        # neox_args.is_pipe_parallel paths without calling .cuda().
        self.is_pipe_parallel = False
        self.module = FakeModule()
        self.reset_calls = 0
        self.events = []

        self.first_output_send = True
        self.pipe_recv_buf = None
        self.grad_layer = None
        self._grad_layer_buf = []
        self.meta_buffer = None
        self.pipe_partition_input_meta_cache = None
        self.pipe_partition_output_meta_cache = None
        self.pipe_partition_grad_meta_cache = None
        self.grad_partition_grad_layer_meta_cache = None

    def populate_caches(self, shape):
        self.first_output_send = False
        self.pipe_recv_buf = torch.empty(shape)
        self.grad_layer = torch.empty(shape)
        self._grad_layer_buf = [torch.empty(shape)]
        self.meta_buffer = torch.empty(4)
        self.pipe_partition_input_meta_cache = shape
        self.pipe_partition_output_meta_cache = shape
        self.pipe_partition_grad_meta_cache = shape
        self.grad_partition_grad_layer_meta_cache = shape

    def reset_activation_shape(self):
        self.reset_calls += 1
        self.events.append("reset")
        PipelineEngine.reset_activation_shape(self)


def assert_caches_reset(model):
    assert model.first_output_send is True
    assert model.pipe_recv_buf is None
    assert model.grad_layer is None
    assert model._grad_layer_buf == []
    assert model.meta_buffer is None
    assert model.pipe_partition_input_meta_cache is None
    assert model.pipe_partition_output_meta_cache is None
    assert model.pipe_partition_grad_meta_cache is None
    assert model.grad_partition_grad_layer_meta_cache is None


@pytest.fixture
def single_dp(monkeypatch):
    monkeypatch.setattr(eval_adapter.mpu, "get_data_parallel_world_size", lambda: 1)
    monkeypatch.setattr(eval_adapter.mpu, "get_data_parallel_rank", lambda: 0)
    monkeypatch.setattr(eval_adapter.mpu, "get_data_parallel_group", lambda: None)

    def fake_all_gather(tensor_list, tensor, group=None):
        tensor_list[0].copy_(tensor)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)


def _make_args(is_pipe_parallel=True):
    return SimpleNamespace(
        tokenizer=SimpleNamespace(eod_id=0),
        local_rank=0,
        rank=0,
        max_position_embeddings=32,
        batch_size=2,
        recompute=False,
        is_pipe_parallel=is_pipe_parallel,
    )


def _make_logits(tokens, vocab_size=8):
    # Deterministic logits: boost (token_id + position) % vocab_size at each step.
    batch, seq_len = tokens.shape
    logits = torch.zeros(batch, seq_len - 1, vocab_size, dtype=torch.float32)
    for b in range(batch):
        for t in range(seq_len - 1):
            logits[b, t, (int(tokens[b, t]) + t) % vocab_size] = 2.0
    return logits


def _check_pipeline_cache_shape(model, shape):
    if (
        model.pipe_partition_input_meta_cache is not None
        and model.pipe_partition_input_meta_cache != shape
    ):
        raise RuntimeError(
            f"stale pipe_partition_input_meta_cache "
            f"{model.pipe_partition_input_meta_cache} != {shape}"
        )
    if model.pipe_recv_buf is not None and tuple(model.pipe_recv_buf.shape) != shape:
        raise RuntimeError(
            f"stale pipe_recv_buf {tuple(model.pipe_recv_buf.shape)} != {shape}"
        )


def test_pipeline_loglikelihood_resets_activation_shape_across_variable_batches_and_training_handoff(
    single_dp,
):
    model = FakePipelineModel()
    # Simulate stale activation caches left behind by a prior training step.
    model.populate_caches((4, 16))
    args = _make_args(is_pipe_parallel=True)

    def forward_step_fn(model, data_iterator, neox_args, timers, return_logits):
        text = next(data_iterator)["text"]
        shape = tuple(text.shape)
        _check_pipeline_cache_shape(model, shape)
        model.events.append(("forward", shape))
        model.populate_caches(shape)
        return None, _make_logits(text)

    adapter = EvalHarnessAdapter(model, forward_step_fn, args, batch_size=2)
    adapter._device = torch.device("cpu")

    requests = [
        (None, [1, 2, 3], [4, 5]),
        (None, [1, 2], [3, 4]),
        (None, [1], [2]),
    ]
    results = adapter._loglikelihood_tokens(requests)

    # Batch 1 (longest first): req 0 len 4, req 1 len 3 -> padded to 4, F.pad -> (2, 5)
    # Batch 2: req 2 len 1 -> F.pad -> (1, 2)
    assert model.events == [
        "reset",
        ("forward", (2, 5)),
        "reset",
        ("forward", (1, 2)),
        "reset",
    ]
    assert_caches_reset(model)
    assert model.module.mode_history == [("inference", False), ("train", None)]

    expected = []
    for _, ctx, cont in requests:
        inp = (ctx + cont)[-(args.max_position_embeddings + 1) :][:-1]
        padded = torch.tensor([inp], dtype=torch.long)
        logprobs = F.log_softmax(_make_logits(F.pad(padded, (0, 1)))[0], dim=-1)
        cont_t = torch.tensor(cont, dtype=torch.long)
        lp = logprobs[len(inp) - len(cont) : len(inp)]
        expected.append(
            (
                lp.gather(1, cont_t.unsqueeze(-1)).sum().item(),
                bool((lp.argmax(dim=-1) == cont_t).all()),
            )
        )
    assert len(results) == len(expected)
    for (got_ll, got_greedy), (exp_ll, exp_greedy) in zip(results, expected):
        assert got_ll == pytest.approx(exp_ll)
        assert got_greedy is exp_greedy

    # A subsequent training batch with the original shape must not hit stale eval caches.
    _check_pipeline_cache_shape(model, (4, 16))
    model.populate_caches((4, 16))


def test_pipeline_loglikelihood_resets_on_non_last_stage(single_dp):
    model = FakePipelineModel()
    model.populate_caches((4, 16))
    args = _make_args(is_pipe_parallel=True)

    def forward_step_fn(model, data_iterator, neox_args, timers, return_logits):
        text = next(data_iterator)["text"]
        shape = tuple(text.shape)
        _check_pipeline_cache_shape(model, shape)
        model.events.append(("forward", shape))
        model.populate_caches(shape)
        return None, None

    adapter = EvalHarnessAdapter(model, forward_step_fn, args, batch_size=2)
    adapter._device = torch.device("cpu")

    requests = [
        (None, [1, 2, 3], [4, 5]),
        (None, [1, 2], [3, 4]),
        (None, [1], [2]),
    ]
    results = adapter._loglikelihood_tokens(requests)

    assert results == [(0.0, False)] * len(requests)
    assert model.events == [
        "reset",
        ("forward", (2, 5)),
        "reset",
        ("forward", (1, 2)),
        "reset",
    ]
    assert_caches_reset(model)
    assert model.module.mode_history == [("inference", False), ("train", None)]


def test_pipeline_loglikelihood_resets_and_restores_train_mode_on_error(single_dp):
    model = FakePipelineModel()
    model.populate_caches((4, 16))
    args = _make_args(is_pipe_parallel=True)
    calls = 0

    def forward_step_fn(model, data_iterator, neox_args, timers, return_logits):
        nonlocal calls
        calls += 1
        text = next(data_iterator)["text"]
        shape = tuple(text.shape)
        _check_pipeline_cache_shape(model, shape)
        model.events.append(("forward", shape))
        model.populate_caches(shape)
        if calls == 2:
            raise RuntimeError("forward failed")
        return None, _make_logits(text)

    adapter = EvalHarnessAdapter(model, forward_step_fn, args, batch_size=2)
    adapter._device = torch.device("cpu")

    requests = [
        (None, [1, 2, 3], [4, 5]),
        (None, [1, 2], [3, 4]),
        (None, [1], [2]),
    ]
    with pytest.raises(RuntimeError, match="forward failed"):
        adapter._loglikelihood_tokens(requests)

    assert model.events == [
        "reset",
        ("forward", (2, 5)),
        "reset",
        ("forward", (1, 2)),
        "reset",
    ]
    assert_caches_reset(model)
    assert model.module.mode_history == [("inference", False), ("train", None)]


def test_pipeline_loglikelihood_empty_requests_skips_activation_reset(single_dp):
    model = FakePipelineModel()
    model.populate_caches((4, 16))
    args = _make_args(is_pipe_parallel=True)

    def forward_step_fn(model, data_iterator, neox_args, timers, return_logits):
        raise AssertionError("forward_step_fn must not be called for empty requests")

    adapter = EvalHarnessAdapter(model, forward_step_fn, args, batch_size=2)
    adapter._device = torch.device("cpu")

    assert adapter._loglikelihood_tokens([]) == []
    assert model.reset_calls == 0
    assert model.pipe_partition_input_meta_cache == (4, 16)
    assert model.module.mode_history == [("inference", False), ("train", None)]


@pytest.mark.parametrize("fail_forward", [False, True])
def test_non_pipeline_loglikelihood_without_reset_activation_shape(
    single_dp, fail_forward
):
    model = SimpleNamespace(module=FakeModule())
    args = _make_args(is_pipe_parallel=False)

    def forward_step_fn(model, data_iterator, neox_args, timers, return_logits):
        text = next(data_iterator)["text"]
        if fail_forward:
            raise RuntimeError("non-pipeline forward failed")
        return None, _make_logits(text), None

    adapter = EvalHarnessAdapter(model, forward_step_fn, args, batch_size=2)
    adapter._device = torch.device("cpu")

    requests = [(None, [1, 2], [3])]
    if fail_forward:
        with pytest.raises(RuntimeError, match="non-pipeline forward failed"):
            adapter._loglikelihood_tokens(requests)
    else:
        results = adapter._loglikelihood_tokens(requests)
        assert len(results) == 1

    assert model.module.mode_history == [("inference", False), ("train", None)]
