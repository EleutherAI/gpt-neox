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
from unittest.mock import MagicMock, patch

import pytest
import torch

from megatron.training import evaluate_eval_tasks_and_print_results, train


def training_args(**overrides):
    args = dict(
        iteration=0,
        train_iters=4,
        eval_interval=2,
        extra_eval_iters=[0],
        do_valid=0,
        eval_tasks=["lambada_openai"],
        eval_tasks_limit=None,
        profile=False,
        precision="bf16",
        log_gradient_noise_scale=False,
        save=None,
        exit_interval=None,
        use_wandb=False,
        tensorboard_writer=None,
        comet_experiment=None,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def run_train(neox_args):
    """Run the training loop with the training step mocked out, and return the eval mocks."""
    with patch("megatron.training.train_step", return_value=({}, 0)), patch(
        "megatron.training.training_log", return_value=False
    ), patch("megatron.training.get_noise_scale_logger"), patch(
        "megatron.training.OverflowMonitor"
    ), patch(
        "megatron.training.evaluate_eval_tasks_and_print_results"
    ) as eval_tasks_only, patch(
        "megatron.training.evaluate_and_print_results"
    ) as valid_eval:
        train(
            neox_args=neox_args,
            timers=MagicMock(),
            model=MagicMock(),
            reference_model=None,
            optimizer=SimpleNamespace(param_groups=[]),
            lr_scheduler=None,
            train_data_iterator=None,
            valid_data_iterator=None,
        )
    return eval_tasks_only, valid_eval


def called_iterations(mock):
    return [c.kwargs["iteration"] for c in mock.call_args_list]


@pytest.mark.cpu
def test_eval_tasks_run_on_eval_schedule_without_validation_data():
    eval_tasks_only, valid_eval = run_train(training_args())

    # iteration 0 from extra_eval_iters, then every eval_interval
    assert called_iterations(eval_tasks_only) == [0, 2, 4]
    valid_eval.assert_not_called()


@pytest.mark.cpu
def test_eval_tasks_run_with_validation_loss_when_validation_data_exists():
    eval_tasks_only, valid_eval = run_train(training_args(do_valid=1))

    assert called_iterations(valid_eval) == [0, 2, 4]
    eval_tasks_only.assert_not_called()


@pytest.mark.cpu
@pytest.mark.parametrize("eval_tasks", [None, []])
def test_no_evaluation_without_validation_data_or_eval_tasks(eval_tasks):
    eval_tasks_only, valid_eval = run_train(training_args(eval_tasks=eval_tasks))

    eval_tasks_only.assert_not_called()
    valid_eval.assert_not_called()


@pytest.mark.cpu
def test_eval_tasks_only_results_are_logged_like_validation_results():
    neox_args = training_args(eval_tasks_limit=8)
    model, forward_step = object(), object()
    harness_results = {
        "results": {"lambada_openai": {"acc,none": 0.5, "perplexity,none": 12.0}}
    }

    with patch(
        "eval_tasks.run_eval_harness", return_value=harness_results
    ) as run_eval_harness, patch("megatron.training.tb_wandb_log") as tb_wandb_log:
        evaluate_eval_tasks_and_print_results(
            neox_args=neox_args,
            prefix="iteration 2",
            forward_step_func=forward_step,
            model=model,
            iteration=2,
        )

    run_eval_harness.assert_called_once_with(
        model,
        forward_step,
        neox_args,
        eval_tasks=["lambada_openai"],
        limit=8,
    )
    logged = {c.args[0]: (c.args[1], c.args[2]) for c in tb_wandb_log.call_args_list}
    assert logged == {
        "validation/lambada_openai_acc,none": (0.5, 2),
        "validation/lambada_openai_perplexity,none": (12.0, 2),
    }


@pytest.mark.cpu
@pytest.mark.parametrize("named", [False, True], ids=["blended", "named"])
def test_final_task_results_are_reused_with_test_data(monkeypatch, named):
    from megatron import training

    args = training_args(
        iteration=3,
        do_train=False,
        do_test=True,
        coord_check=False,
        serve_model_weights=False,
        eval_iters=1,
        eval_interval=0,
        extra_eval_iters=[],
        eval_loss_logging="blended_and_separate" if named else "blended",
        log_interval=1,
        char_level_ppl=False,
        is_pipe_parallel=False,
        gradient_accumulation_steps=1,
        deepspeed=False,
    )
    test_data = {"a": iter([2.0]), "b": iter([4.0])} if named else iter([3.0])
    monkeypatch.setattr(training, "Timers", MagicMock())
    monkeypatch.setattr(training, "init_wandb", lambda **kwargs: None)
    monkeypatch.setattr(training, "initialize_megatron", lambda **kwargs: None)
    monkeypatch.setattr(
        training, "build_train_valid_test_data_loaders", lambda **kw: {}
    )
    monkeypatch.setattr(
        training, "shift_and_wrap_data_loaders", lambda **kw: (None, None, test_data)
    )
    monkeypatch.setattr(
        training,
        "setup_model_and_optimizer",
        lambda **kw: (torch.nn.Identity(), None, None, None),
    )
    monkeypatch.setattr(
        training,
        "forward_step",
        lambda data_iterator, **kw: (torch.tensor(next(data_iterator)), {}),
    )
    monkeypatch.setattr(training, "reduce_losses", torch.stack)
    task_results = {"lambada_openai": {"acc,none": 0.5}}
    with patch(
        "megatron.training.run_eval_tasks", return_value=task_results
    ) as tasks, patch("megatron.training.tb_wandb_log") as log:
        training.pretrain(args)

    tasks.assert_called_once()
    metrics = {call.args[0]: call.args[1:] for call in log.call_args_list}
    assert metrics["validation/lambada_openai_acc,none"] == (0.5, 3)
    assert "validation/lm_loss" not in metrics
    test_losses = {"test/a": 2.0, "test/b": 4.0} if named else {"test": 3.0}
    for chart, loss in test_losses.items():
        assert metrics[f"{chart}/lambada_openai_acc,none"] == (0.5, 3)
        assert metrics[f"{chart}/lm_loss"] == (loss, 3)
    if named:
        assert metrics["test/blended/lm_loss"] == (3.0, 3)


@pytest.mark.cpu
@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed"])
@pytest.mark.parametrize(
    "label_paths", [None, ["train_labels"]], ids=["text", "labeled"]
)
def test_harness_scoring_preserves_request_labels_and_logits(
    monkeypatch, packed, label_paths
):
    from eval_tasks import EvalHarnessAdapter
    from megatron import mpu
    from megatron.training import get_batch

    # On one rank the model receives the local batch and gathers its own logits.
    monkeypatch.setattr(
        mpu,
        "broadcast_data",
        lambda keys, data, dtype: {key: data[key] for key in keys},
    )
    monkeypatch.setattr(mpu, "get_data_parallel_group", lambda: None)
    monkeypatch.setattr(
        torch.distributed, "all_gather", lambda out, x, group: out[0].copy_(x)
    )
    args = SimpleNamespace(
        inter_document_attention_masking=packed,
        is_pipe_parallel=False,
        eod_mask_loss=False,
        sliding_window_width=None,
        tokenizer=SimpleNamespace(eod=0),
        train_impl="normal",
        train_label_data_paths=label_paths,
    )
    requests = torch.tensor([[3, 5, 7], [11, 13, 0]])

    def forward_step(model, data_iterator):
        batch = get_batch(args, data_iterator)
        tokens, labels = batch[:2]
        assert labels.reshape_as(requests).tolist() == [[5, 7, 0], [13, 0, 0]]
        if packed:
            assert batch.cu_seqlens.dtype == batch.max_seqlen.dtype == torch.int32
            assert batch.cu_seqlens[: batch.num_documents + 1].tolist() == [0, 3, 6]
            assert batch.max_seqlen.item() == 3
            assert batch.position_ids.tolist() == [[0, 1, 2, 0, 1, 2]]
        return None, tokens.unsqueeze(-1).float(), {}

    adapter = EvalHarnessAdapter.__new__(EvalHarnessAdapter)
    adapter.neox_args, adapter.model = args, None
    adapter.dp_world_size, adapter.dp_rank = 1, 0
    adapter._forward_step_fn = forward_step
    logits = adapter._model_call(requests)
    torch.testing.assert_close(logits.squeeze(-1), requests.float())
