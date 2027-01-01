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

import ast
import os
import socket
import sys
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

pytestmark = pytest.mark.cpu

ROOT = Path(__file__).resolve().parents[2]


def _plain_vocab_cross_entropy(output, labels, compute_z_loss=False):
    losses = F.cross_entropy(output.transpose(1, 2), labels, reduction="none")
    if compute_z_loss:
        return losses, output.logsumexp(dim=-1).square()
    return losses


# Model-parallel size 1, so the vocab-parallel loss equals the plain loss and the
# data-parallel group is the whole world.
_mpu = SimpleNamespace(
    vocab_parallel_cross_entropy=_plain_vocab_cross_entropy,
    get_data_parallel_world_size=lambda: dist.get_world_size(),
    get_data_parallel_group=lambda: dist.group.WORLD,
)


def _load_functions(relative_path, names):
    """Compile the named top-level functions from a source file.

    Importing `megatron` needs DeepSpeed and more. These functions need only torch
    and `mpu`, so the test runs the real source without the full package.
    """
    tree = ast.parse((ROOT / relative_path).read_text())
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in nodes} == set(names)
    namespace = {"torch": torch, "mpu": _mpu}
    if "cross_entropy" in names:
        nodes.insert(0, _function_node(tree, "add_z_loss"))
    exec(compile(ast.Module(nodes, []), relative_path, "exec"), namespace)
    return namespace


def _function_node(tree, name):
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


cross_entropy = _load_functions("megatron/model/gpt2_model.py", ["cross_entropy"])[
    "cross_entropy"
]
token_loss_normalizer = _load_functions(
    "megatron/training.py", ["token_loss_normalizer"]
)["token_loss_normalizer"]

VOCAB = 8
MASK_ROWS = (
    (1.0, 1.0, 0.0, 0.0),
    (1.0, 1.0, 1.0, 1.0),
    (0.0, 0.0, 0.0, 1.0),
    (1.0, 0.0, 1.0, 1.0),
)


def _data():
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(4, 4, VOCAB, generator=generator, dtype=torch.float64)
    labels = torch.randint(0, VOCAB, (4, 4), generator=generator)
    return logits, labels, torch.tensor(MASK_ROWS, dtype=torch.float64)


def _reference_grad(logits, labels, mask, coefficient=0.0):
    logits = logits.clone().requires_grad_()
    token_losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    token_losses = token_losses + coefficient * logits.logsumexp(-1).square()
    ((token_losses * mask).sum() / mask.sum()).backward()
    return logits.grad


def _accumulated_grad(splits, normalizer=None, coefficient=0.0):
    """Emulate DeepSpeed: scale each micro-batch loss by 1 / number of splits."""
    logits, labels, mask = _data()
    logits = logits.clone().requires_grad_()
    total = mask.sum()
    for rows in splits:
        local_normalizer = None
        if normalizer:
            local_normalizer = total / len(splits)
        loss = cross_entropy(
            logits[rows],
            (labels[rows], mask[rows]),
            z_loss=coefficient,
            normalizer=local_normalizer,
        )
        (loss / len(splits)).backward()
    return logits.grad


def test_split_invariance_reproduced_case():
    logits, labels, mask = _data()
    reference = _reference_grad(logits, labels, mask)
    split_a = _accumulated_grad([[0, 1], [2, 3]], normalizer=True)
    split_b = _accumulated_grad([[0, 2], [1, 3]], normalizer=True)
    torch.testing.assert_close(split_a, reference, rtol=0, atol=1e-6)
    torch.testing.assert_close(split_b, reference, rtol=0, atol=1e-6)
    # Rows with few or many unmasked tokens get the same weight as in the reference.
    torch.testing.assert_close(
        split_a[0].norm() / reference[0].norm(), torch.tensor(1.0, dtype=torch.float64)
    )


def test_default_normalizer_unchanged():
    logits, labels, mask = _data()
    loss = cross_entropy(logits, (labels, mask))
    token_losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    torch.testing.assert_close(loss, (token_losses * mask).sum() / mask.sum())
    # The split gradients differ from the reference without the normalizer.
    reference = _reference_grad(logits, labels, mask)
    default = _accumulated_grad([[0, 1], [2, 3]])
    assert (default - reference).abs().max() > 1e-3


def test_fully_masked_micro_batch():
    logits, labels, mask = _data()
    mask = torch.cat([torch.zeros(2, 4, dtype=mask.dtype), mask[2:]])
    full = logits.clone().requires_grad_()
    cross_entropy(full, (labels, mask), normalizer=mask.sum()).backward()
    reference = _reference_grad(logits, labels, mask)
    torch.testing.assert_close(full.grad, reference)

    empty = logits.clone().requires_grad_()
    loss = cross_entropy(
        empty, (labels, torch.zeros_like(mask)), normalizer=torch.tensor(1.0)
    )
    loss.backward()
    assert loss.item() == 0.0
    assert torch.count_nonzero(empty.grad) == 0


def test_z_loss_uses_normalizer():
    logits, labels, mask = _data()
    metrics = {}
    normalizer = torch.tensor(3.0, dtype=torch.float64)
    loss = cross_entropy(
        logits, (labels, mask), z_loss=0.1, metrics=metrics, normalizer=normalizer
    )
    token_losses = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    penalty = logits.logsumexp(-1).square()
    expected_lm = (token_losses * mask).sum() / normalizer
    expected_z = (penalty * mask).sum() / normalizer
    torch.testing.assert_close(metrics["lm_loss"], expected_lm)
    torch.testing.assert_close(metrics["z_loss"], expected_z)
    torch.testing.assert_close(loss, expected_lm + 0.1 * expected_z)


def _free_tcp_port() -> int:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _run_two_rank_normalizer(rank, world_size, master_port):
    # Use an explicit loopback init_method so Windows does not pick a corporate hostname.
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{master_port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        logits, labels, mask = _data()
        steps = 2
        neox_args = SimpleNamespace(gradient_accumulation_steps=steps)
        # Rank 0 sees rows 0 and 1 (counts 2 and 4), rank 1 rows 2 and 3 (1 and 3).
        rows = [[0, 1], [2, 3]][rank]
        normalizer = token_loss_normalizer([mask[r : r + 1] for r in rows], neox_args)
        torch.testing.assert_close(
            normalizer, torch.tensor(10.0 / (world_size * steps))
        )

        local = logits.clone().requires_grad_()
        for row in rows:
            loss = cross_entropy(
                local[row : row + 1],
                (labels[row : row + 1], mask[row : row + 1]),
                normalizer=normalizer.double(),
            )
            (loss / steps).backward()
        # DeepSpeed also averages the gradients over the data-parallel ranks.
        grad = local.grad.clone()
        dist.all_reduce(grad)
        grad /= world_size
        torch.testing.assert_close(
            grad, _reference_grad(logits, labels, mask), rtol=0, atol=1e-6
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@contextmanager
def _simulated_dp_world(dp_size, global_token_count):
    """Replace all_reduce with a fixed global token sum (no live process group)."""

    def _all_reduce(tensor, op=dist.ReduceOp.SUM, group=None):
        del op, group
        tensor.copy_(torch.tensor(float(global_token_count), dtype=tensor.dtype))

    with patch.object(dist, "all_reduce", _all_reduce):
        with patch.object(_mpu, "get_data_parallel_world_size", lambda: dp_size):
            yield


def test_data_parallel_normalizer_simulated_ranks():
    """CPU-local check of the normalizer and gradient scale without live gloo."""
    logits, labels, mask = _data()
    dp_size = 2
    steps = 2
    neox_args = SimpleNamespace(gradient_accumulation_steps=steps)
    rank_masks = (
        [mask[0:1], mask[1:2]],
        [mask[2:3], mask[3:4]],
    )
    global_count = sum(m.sum().item() for masks in rank_masks for m in masks)
    with _simulated_dp_world(dp_size, global_count):
        normals = [token_loss_normalizer(masks, neox_args) for masks in rank_masks]
    expected = global_count / (dp_size * steps)
    for value in normals:
        torch.testing.assert_close(value, torch.tensor(expected, dtype=value.dtype))

    grads = []
    for rows in ([0, 1], [2, 3]):
        local = logits.clone().requires_grad_()
        with _simulated_dp_world(dp_size, global_count):
            normalizer = token_loss_normalizer(
                [mask[r : r + 1] for r in rows], neox_args
            )
        for row in rows:
            loss = cross_entropy(
                local[row : row + 1],
                (labels[row : row + 1], mask[row : row + 1]),
                normalizer=normalizer.double(),
            )
            (loss / steps).backward()
        grads.append(local.grad.clone())
    mean_grad = sum(grads) / dp_size
    torch.testing.assert_close(
        mean_grad, _reference_grad(logits, labels, mask), rtol=0, atol=1e-6
    )


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="gloo multiprocessing is unreliable on Windows when loopback hostnames differ",
)
def test_two_rank_data_parallel_normalizer():
    port = _free_tcp_port()
    mp.spawn(_run_two_rank_normalizer, args=(2, port), nprocs=2, join=True)
