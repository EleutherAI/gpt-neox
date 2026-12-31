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

import math
from types import SimpleNamespace

import pytest

from megatron.learning_rates import AnnealingLR
from megatron.training import get_learning_rate_scheduler


def build_scheduler(
    warmup_iter, decay_style="cosine", *, start_lr=1.0, total_iters=100, min_lr=0.1
):
    optimizer = SimpleNamespace(param_groups=[{}])
    return AnnealingLR(
        optimizer,
        start_lr=start_lr,
        warmup_iter=warmup_iter,
        total_iters=total_iters,
        decay_style=decay_style,
        last_iter=0,
        min_lr=min_lr,
    )


def build_scheduler_args(
    *,
    lr=0.001,
    min_lr=0.0,
    train_iters=100,
    lr_decay_iters=10,
    warmup=0.01,
    lr_decay_style="cosine",
):
    return SimpleNamespace(
        no_load_optim=False,
        deepspeed=True,
        optimizer_type="adam",
        lr_decay_iters=lr_decay_iters,
        lr_decay_fraction=None,
        train_iters=train_iters,
        warmup=warmup,
        lr=lr,
        lr_decay_style=lr_decay_style,
        min_lr=min_lr,
        use_checkpoint_lr_scheduler=True,
        override_lr_scheduler=False,
        wsd_decay_ratio=0.1,
    )


@pytest.mark.cpu
@pytest.mark.parametrize("warmup_iter", [0, 10])
def test_cosine_lr_stays_at_min_lr_after_decay_iters(warmup_iter):
    # lr_decay_iters / lr_decay_fraction can make the decay window shorter
    # than training, so the scheduler keeps stepping past total_iters.
    scheduler = build_scheduler(warmup_iter)
    scheduler.step(100)
    assert scheduler.get_lr() == pytest.approx(0.1)
    for step in (101, 150, 190, 250):
        scheduler.step(step)
        assert scheduler.get_lr() == pytest.approx(0.1)
        assert scheduler.optimizer.param_groups[0]["lr"] == pytest.approx(0.1)


@pytest.mark.cpu
@pytest.mark.parametrize("warmup_iter", [0, 10])
def test_cosine_lr_unchanged_inside_decay_window(warmup_iter):
    scheduler = build_scheduler(warmup_iter)
    midpoint = warmup_iter + (100 - warmup_iter) // 2
    for step, expected in ((warmup_iter + 1, 1.0), (midpoint, 0.55), (100, 0.1)):
        scheduler.step(step)
        assert scheduler.get_lr() == pytest.approx(expected, abs=1e-3)


@pytest.mark.cpu
@pytest.mark.parametrize("warmup_iter", [0, 0.1, 10, 100, 120])
@pytest.mark.parametrize(
    "decay_style", ["constant", "linear", "cosine", "exponential", "wsd"]
)
def test_lr_never_increases_after_warmup(decay_style, warmup_iter):
    scheduler = build_scheduler(warmup_iter, decay_style)
    scheduler.step(math.ceil(warmup_iter))
    prev = scheduler.get_lr()
    # step() with no argument is how DeepSpeed drives the scheduler
    for _ in range(300):
        scheduler.step()
        lr = scheduler.get_lr()
        assert 0.1 <= lr <= prev
        prev = lr


@pytest.mark.cpu
def test_sub_iteration_warmup_issue_1695_caps_at_peak_lr():
    # Direct AnnealingLR with issue #1695 values (warmup_iter=0.1, start_lr=0.001).
    direct = build_scheduler(0.1, start_lr=0.001, total_iters=10, min_lr=0.0)
    assert direct.get_lr() == pytest.approx(0.001)
    for step in range(21):
        direct.step(step)
        assert 0.0 <= direct.get_lr() <= 0.001

    # Via get_learning_rate_scheduler (warmup=0.01 * lr_decay_iters=10 -> 0.1).
    optimizer = SimpleNamespace(param_groups=[{}])
    via_args = get_learning_rate_scheduler(
        optimizer, build_scheduler_args(lr=0.001, lr_decay_iters=10, warmup=0.01)
    )
    assert via_args.get_lr() == pytest.approx(0.001)
    for step in range(21):
        via_args.step(step)
        assert 0.0 <= via_args.get_lr() <= 0.001


@pytest.mark.cpu
@pytest.mark.parametrize("warmup_iter", [1e-9, 0.1, 0.5, 1.0, 1.5, 10])
def test_warmup_boundaries_preserve_peak_and_step_zero(warmup_iter):
    start_lr = 0.001
    scheduler = build_scheduler(
        warmup_iter, start_lr=start_lr, total_iters=100, min_lr=0.0
    )
    expected_step_0 = start_lr if warmup_iter <= 1.0 else start_lr / warmup_iter
    assert scheduler.get_lr() == pytest.approx(expected_step_0)
    for step in range(int(warmup_iter) + 5):
        scheduler.step(step)
        assert 0.0 <= scheduler.get_lr() <= start_lr


@pytest.mark.cpu
@pytest.mark.parametrize("decay_style", ["linear", "cosine", "exponential", "wsd"])
@pytest.mark.parametrize(
    "warmup_iter,total_iters",
    [(10, 10), (15, 10), (10.5, 10.5)],
)
def test_zero_or_negative_decay_window_returns_min_lr(
    decay_style, warmup_iter, total_iters
):
    scheduler = build_scheduler(
        warmup_iter,
        decay_style,
        start_lr=1.0,
        total_iters=total_iters,
        min_lr=0.1,
    )
    prev = scheduler.get_lr()
    warmup_end = math.floor(warmup_iter)
    for step in range(1, warmup_end + 1):
        scheduler.step(step)
        lr = scheduler.get_lr()
        assert prev <= lr <= 1.0
        prev = lr
    if warmup_iter == int(warmup_iter):
        assert prev == pytest.approx(1.0)

    for step in range(warmup_end + 1, 101):
        scheduler.step(step)
        lr = scheduler.get_lr()
        assert lr == pytest.approx(0.1)


@pytest.mark.cpu
@pytest.mark.parametrize("decay_style", ["linear", "cosine", "exponential", "wsd"])
def test_full_warmup_issue_1696_via_scheduler_factory(decay_style):
    optimizer = SimpleNamespace(param_groups=[{}])
    scheduler = get_learning_rate_scheduler(
        optimizer,
        build_scheduler_args(
            lr=0.001,
            min_lr=0.0001,
            train_iters=100,
            lr_decay_iters=10,
            warmup=1.0,
            lr_decay_style=decay_style,
        ),
    )
    for step in range(11):
        scheduler.step(step)
        assert scheduler.get_lr() <= 0.001
    assert scheduler.get_lr() == pytest.approx(0.001)
    for step in range(11, 101):
        scheduler.step(step)
        assert scheduler.get_lr() == pytest.approx(0.0001)


@pytest.mark.cpu
@pytest.mark.parametrize("warmup_iter", [10, 15])
def test_constant_schedule_holds_start_lr_when_warmup_consumes_total_iters(warmup_iter):
    scheduler = build_scheduler(
        warmup_iter, "constant", start_lr=1.0, total_iters=10, min_lr=0.1
    )
    for step in range(1, warmup_iter + 1):
        scheduler.step(step)
    assert scheduler.get_lr() == pytest.approx(1.0)
    for step in range(warmup_iter + 1, 50):
        scheduler.step(step)
        assert scheduler.get_lr() == pytest.approx(1.0)
