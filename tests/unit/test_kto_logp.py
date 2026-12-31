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
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from megatron import training
from tests.unit.test_qk_layernorm import _spawn_two_ranks, _tp_rank

pytestmark = pytest.mark.cpu


def _make_kto_args(kto_fp32=True):
    return SimpleNamespace(
        is_pipe_parallel=False,
        memory_profiling=False,
        train_impl="kto",
        kto_fp32=kto_fp32,
        kto_desirable_weight=1.3,
        kto_undesirable_weight=0.7,
        kto_beta=0.2,
    )


def _make_kto_inputs(device, dtype):
    # B=4, S=4, V=8 (V_part=4 per TP rank when world_size=2).
    torch.manual_seed(1234)
    full_policy_logits = torch.randn(4, 4, 8, device=device, dtype=dtype)
    full_ref_logits = torch.randn(4, 4, 8, device=device, dtype=dtype)
    # Labels cover both TP rank 0 (0..3) and TP rank 1 (4..7) plus -100 masks.
    labels = torch.tensor(
        [
            [0, 5, -100, 3],
            [6, 1, 7, -100],
            [2, 4, 0, 7],
            [-100, 3, 5, 6],
        ],
        device=device,
        dtype=torch.long,
    )
    loss_mask = (labels != -100).to(dtype=torch.float32)
    rewards = torch.tensor(
        [
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [-1.0, -1.0, -1.0, -1.0],
            [0.0, -1.0, -1.0, -1.0],
        ],
        device=device,
        dtype=torch.float32,
    )
    tokens = torch.zeros_like(labels)
    attention_mask = torch.zeros(1, 1, 4, 4, device=device, dtype=torch.bool)
    position_ids = torch.arange(4, device=device).unsqueeze(0).expand(4, -1).clone()
    return (
        full_policy_logits,
        full_ref_logits,
        tokens,
        labels,
        loss_mask,
        attention_mask,
        position_ids,
        rewards,
    )


def _full_vocab_logp(logits, labels, force_fp32):
    if force_fp32:
        logits = logits.float()
    log_probs = F.log_softmax(logits, dim=-1)
    safe_labels = labels.clone()
    safe_labels[safe_labels == -100] = 0
    return torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)


def _reference_kto(
    full_policy_logits,
    full_ref_logits,
    labels,
    loss_mask,
    rewards,
    neox_args,
    precomputed_ref_logp=None,
):
    policy = full_policy_logits.detach().clone().requires_grad_(True)
    with torch.no_grad():
        if precomputed_ref_logp is None:
            ref_logp = _full_vocab_logp(full_ref_logits, labels, neox_args.kto_fp32)
        else:
            ref_logp = precomputed_ref_logp.detach().clone()
        ref_logp = ref_logp * loss_mask
        scaling = (rewards.sum(-1) > 0.001).float() * neox_args.kto_desirable_weight
        scaling += (rewards.sum(-1) < -0.001).float() * neox_args.kto_undesirable_weight
        pos_mask = (rewards > 0.001).float()
        neg_mask = (rewards < -0.001).float()

    chosen_logp = _full_vocab_logp(policy, labels, neox_args.kto_fp32) * loss_mask
    with torch.no_grad():
        policy_rewards = (
            neox_args.kto_beta * rewards * (chosen_logp.detach() - ref_logp.detach())
        )
        metrics = {
            "ref_logp": ref_logp.detach().sum(-1).mean(),
            "policy_logp": chosen_logp.detach().sum(-1).mean(),
            "pos_ref_logp": (ref_logp * pos_mask).detach().sum(-1).mean(),
            "neg_ref_logp": (ref_logp * neg_mask).detach().sum(-1).mean(),
            "pos_policy_logp": (chosen_logp * pos_mask).detach().sum(-1).mean(),
            "neg_policy_logp": (chosen_logp * neg_mask).detach().sum(-1).mean(),
            "kl": (chosen_logp.detach() - ref_logp.detach()).sum() / loss_mask.sum(),
            "reward_acc": (policy_rewards.sum(-1) > 0.0).float().mean(),
            "policy_rewards": policy_rewards.sum(),
        }

    pol_logp1, pol_logp2 = torch.chunk(chosen_logp, 2, 0)
    ref_logp1, ref_logp2 = torch.chunk(ref_logp, 2, 0)
    reward1, reward2 = torch.chunk(rewards, 2, 0)
    scaling1, scaling2 = torch.chunk(scaling, 2, 0)
    kl1 = torch.clamp((pol_logp1 - ref_logp1).sum(-1), min=0).mean()
    kl2 = torch.clamp((pol_logp2 - ref_logp2).sum(-1), min=0).mean()
    log_ratio1 = pol_logp1 - ref_logp1
    log_ratio2 = pol_logp2 - ref_logp2

    loss = (
        0.5
        * scaling1.mean(-1)
        * (
            1
            - F.sigmoid(
                neox_args.kto_beta
                * reward1.mean(-1)
                * (log_ratio1.sum(-1) - kl2.detach())
            )
        )
    ) + (
        0.5
        * scaling2.mean(-1)
        * (
            1
            - F.sigmoid(
                neox_args.kto_beta
                * reward2.mean(-1)
                * (log_ratio2.sum(-1) - kl1.detach())
            )
        )
    )
    loss = loss.mean()
    loss.backward()
    return loss.detach(), metrics, policy.grad.detach()


def _check_kto_case(
    rank,
    world_size,
    device,
    *,
    dtype=torch.float32,
    kto_fp32=True,
    use_precomputed_ref=False,
    return_tuples=False,
):
    neox_args = _make_kto_args(kto_fp32=kto_fp32)
    (
        full_policy_logits,
        full_ref_logits,
        tokens,
        labels,
        loss_mask,
        attention_mask,
        position_ids,
        rewards,
    ) = _make_kto_inputs(device, dtype)

    precomputed_ref_logp = None
    if use_precomputed_ref:
        precomputed_ref_logp = _full_vocab_logp(
            full_ref_logits, labels, force_fp32=True
        ).detach()

    expected_loss, expected_metrics, expected_full_grad = _reference_kto(
        full_policy_logits,
        full_ref_logits,
        labels,
        loss_mask,
        rewards,
        neox_args,
        precomputed_ref_logp=precomputed_ref_logp,
    )
    expected_local_grad = expected_full_grad.chunk(world_size, dim=-1)[rank]

    local_policy_logits = (
        full_policy_logits.chunk(world_size, dim=-1)[rank]
        .detach()
        .clone()
        .requires_grad_(True)
    )
    local_ref_logits = (
        None
        if use_precomputed_ref
        else full_ref_logits.chunk(world_size, dim=-1)[rank].detach().clone()
    )

    def _wrap(tensor):
        # vocab_parallel_cross_entropy always mutates its input tensor in-place
        # (get_logp copies non-FP32 inputs only when kto_fp32=True); clone avoids
        # mutating the caller's tensors while staying differentiable.
        out = tensor.clone()
        if return_tuples:
            return out, torch.tensor(0.0, device=device, dtype=tensor.dtype)
        return out

    def fake_policy_model(_inputs, neox_args):
        return _wrap(local_policy_logits)

    def fake_ref_model(_inputs, neox_args):
        return _wrap(local_ref_logits)

    batch = (
        tokens,
        labels,
        loss_mask,
        attention_mask,
        position_ids,
        rewards,
        precomputed_ref_logp,
    )
    with patch("megatron.training.get_batch", return_value=batch):
        loss, metrics = training.forward_step(
            data_iterator=None,
            model=fake_policy_model,
            neox_args=neox_args,
            timers=None,
            reference_model=None if use_precomputed_ref else fake_ref_model,
        )
    loss.backward()

    atol, rtol = (
        (2e-2, 2e-2) if (dtype == torch.bfloat16 and not kto_fp32) else (1e-5, 1e-5)
    )
    grad_atol, grad_rtol = (5e-4, 2e-2) if dtype == torch.bfloat16 else (atol, rtol)
    torch.testing.assert_close(
        loss.detach().float(), expected_loss.float(), atol=atol, rtol=rtol
    )
    metric_keys = (
        "ref_logp",
        "policy_logp",
        "pos_ref_logp",
        "neg_ref_logp",
        "pos_policy_logp",
        "neg_policy_logp",
        "kl",
        "reward_acc",
        "policy_rewards",
    )
    for key in metric_keys:
        torch.testing.assert_close(
            metrics[key].float(), expected_metrics[key].float(), atol=atol, rtol=rtol
        )
    torch.testing.assert_close(
        local_policy_logits.grad.float(),
        expected_local_grad.float(),
        atol=grad_atol,
        rtol=grad_rtol,
    )


def _run_kto_tp_live_ref(rank, world_size, store_path):
    with _tp_rank(rank, world_size, store_path) as device:
        _check_kto_case(rank, world_size, device, dtype=torch.float32, kto_fp32=True)
        _check_kto_case(rank, world_size, device, dtype=torch.float32, kto_fp32=False)
        _check_kto_case(rank, world_size, device, dtype=torch.bfloat16, kto_fp32=True)
        _check_kto_case(rank, world_size, device, dtype=torch.bfloat16, kto_fp32=False)


def _run_kto_tp_precomputed_ref(rank, world_size, store_path):
    with _tp_rank(rank, world_size, store_path) as device:
        _check_kto_case(
            rank,
            world_size,
            device,
            dtype=torch.float32,
            kto_fp32=True,
            use_precomputed_ref=True,
        )


def _run_kto_tp_tuple_outputs(rank, world_size, store_path):
    with _tp_rank(rank, world_size, store_path) as device:
        _check_kto_case(
            rank,
            world_size,
            device,
            dtype=torch.float32,
            kto_fp32=True,
            return_tuples=True,
        )


def test_kto_forward_step_matches_full_vocab_tp2_live_ref(tmp_path):
    _spawn_two_ranks(_run_kto_tp_live_ref, tmp_path)


def test_kto_forward_step_matches_full_vocab_tp2_precomputed_ref(tmp_path):
    _spawn_two_ranks(_run_kto_tp_precomputed_ref, tmp_path)


def test_kto_forward_step_matches_full_vocab_tp2_tuple_outputs(tmp_path):
    _spawn_two_ranks(_run_kto_tp_tuple_outputs, tmp_path)
