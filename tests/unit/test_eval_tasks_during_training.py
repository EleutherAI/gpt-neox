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
