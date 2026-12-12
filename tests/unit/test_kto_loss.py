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

import torch
import torch.nn.functional as F

from megatron.training import kto_loss


def _batch(lengths, labels, seq_len, seed=0):
    """Per-token log probs and rewards as forward_step sees them: each document's
    reward on its tokens, 0 on padding, and the loss on the second half of it."""
    gen = torch.Generator().manual_seed(seed)
    batch = len(lengths)
    rewards = torch.zeros(batch, seq_len)
    loss_mask = torch.zeros(batch, seq_len)
    for i, (length, label) in enumerate(zip(lengths, labels)):
        rewards[i, :length] = label
        loss_mask[i, length // 2 : length] = 1
    policy = -2 * torch.rand(batch, seq_len, generator=gen) * loss_mask
    ref = (policy - 0.3 * torch.randn(batch, seq_len, generator=gen)) * loss_mask
    return policy, ref, rewards, loss_mask


def _reference_kto(policy, ref, labels, weights, beta):
    log_ratio = (policy - ref).sum(-1)
    half = len(labels) // 2
    kl = [log_ratio[half:].mean().clamp(min=0), log_ratio[:half].mean().clamp(min=0)]
    losses = []
    for i, (label, weight) in enumerate(zip(labels, weights)):
        z = kl[i // half]
        margin = log_ratio[i] - z if label > 0 else z - log_ratio[i]
        losses.append(weight * (1 - torch.sigmoid(beta * margin)))
    return torch.stack(losses).mean()


def test_kto_loss_matches_reference_with_per_sample_weights():
    lengths, labels = [32, 8, 16, 24], [1.0, -1.0, -1.0, 1.0]
    policy, ref, rewards, loss_mask = _batch(lengths, labels, seq_len=32)
    loss = kto_loss(
        policy,
        ref,
        rewards,
        loss_mask,
        beta=0.1,
        desirable_weight=1.0,
        undesirable_weight=2.0,
    )
    expected = _reference_kto(policy, ref, labels, [1.0, 2.0, 2.0, 1.0], beta=0.1)
    torch.testing.assert_close(loss, expected)


def test_kto_loss_does_not_depend_on_padding():
    lengths, labels = [8, 6, 8, 4], [1.0, -1.0, -1.0, 1.0]
    policy, ref, rewards, loss_mask = _batch(lengths, labels, seq_len=8)
    pad = lambda t: F.pad(t, (0, 24))
    args = dict(beta=0.1, desirable_weight=1.0, undesirable_weight=2.0)
    short = kto_loss(policy, ref, rewards, loss_mask, **args)
    padded = kto_loss(pad(policy), pad(ref), pad(rewards), pad(loss_mask), **args)
    torch.testing.assert_close(short, padded)
