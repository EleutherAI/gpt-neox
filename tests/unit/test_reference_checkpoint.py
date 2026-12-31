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

import random

import pytest
import torch

from megatron import mpu, training
from megatron.checkpointing import delete_old_checkpoints, load_checkpoint, save_ds_checkpoint
from megatron.neox_arguments import NeoXArgs

pytestmark = pytest.mark.cpu


class _StubModel:
    def __init__(self, state_dict=None, zero3=False):
        self.saved, self.load_calls = [], []
        self._state_dict = {"iteration": 10} if state_dict is None else state_dict
        self._zero3, self.save_zero_checkpoint = zero3, True

    def zero_optimization_partition_weights(self):
        return self._zero3

    def save_checkpoint(self, save_dir, tag, client_state):
        self.saved.append((save_dir, tag, client_state))

    def load_checkpoint(
        self, load_dir, load_optimizer_states=True, load_lr_scheduler_states=True,
        load_module_only=False, tag=None, load_module_strict=True,
    ):
        self.load_calls.append(
            (load_dir, tag, load_optimizer_states, load_lr_scheduler_states, load_module_only)
        )
        return f"{load_dir}/{tag or 'global_step10'}", self._state_dict


def _args(**overrides):
    defaults = dict(
        global_num_gpus=1, train_micro_batch_size_per_gpu=1, use_cpu_initialization=True,
        num_layers=1, hidden_size=32, num_attention_heads=4, seq_length=8,
        max_position_embeddings=8, pos_emb="rotary", norm="rmsnorm",
        attention_dropout=0.0, deepspeed=True, train_impl="dpo", no_save_rng=True,
    )
    defaults.update(overrides)
    if defaults.get("save") is not None and "checkpoint_factor" not in defaults:
        defaults["checkpoint_factor"] = 50
    return NeoXArgs(**defaults)


@pytest.fixture(autouse=True)
def _single_rank(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)


def test_resolve_reference_checkpoint_precedence():
    saved_sd = {"reference_checkpoint": {"load": "/saved_ref", "iteration": 7}}
    args = _args(load="/pol", reference_load="/explicit", reference_iteration=3)
    assert training._resolve_reference_checkpoint(args, 20, "/pol/global_step20", saved_sd) == (
        "/explicit", 3, True
    )
    with pytest.raises(ValueError, match="reference_iteration requires"):
        training._resolve_reference_checkpoint(_args(reference_iteration=5), None, None, None)
    args = _args(load="/pol")
    assert training._resolve_reference_checkpoint(args, 20, "/pol/global_step20", saved_sd) == (
        "/saved_ref", 7, True
    )
    args.iteration = 20
    assert training._resolve_reference_checkpoint(args, None, "/pol/global_step20", {}) == ("/pol", 20, True)
    assert training._resolve_reference_checkpoint(args, 100, "/pol/global_step0", {"iteration": 100}) == ("/pol", 0, True)


def test_save_records_and_protects_reference_checkpoint(tmp_path):
    save_dir = tmp_path / "ckpts"
    model = _StubModel()
    args = _args(save=str(save_dir), reference_load=str(save_dir), reference_iteration=10)
    save_ds_checkpoint(20, model, args)
    assert model.saved[0][2]["reference_checkpoint"] == {"load": str(save_dir), "iteration": 10}
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        save_ds_checkpoint(10, model, args)
    for step in (10, 20, 30):
        (save_dir / f"global_step{step}").mkdir(parents=True)
    delete_old_checkpoints(str(save_dir), n_to_keep=1, protected_tags={"global_step10"})
    assert sorted(p.name for p in save_dir.iterdir()) == ["global_step10", "global_step30"]


def test_load_checkpoint_module_only_and_zero3_guard(tmp_path):
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    random.seed(123)
    rng_before = random.getstate()
    model, args = _StubModel({"iteration": 10}), _args(load="/pol", no_load_rng=False)
    result = load_checkpoint(
        args, model, None, None, iteration=10, load_dir=str(ref_dir),
        load_module_only=True, load_rng=False, return_state_dict=True,
    )
    assert result == (10, f"{ref_dir}/global_step10", {"iteration": 10})
    assert model.load_calls == [(str(ref_dir), "global_step10", False, False, True)]
    assert random.getstate() == rng_before
    (ref_dir / "latest").write_text("global_step20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="ZeRO-3 module-only"):
        load_checkpoint(
            args, _StubModel(zero3=True), None, None, iteration=10,
            load_dir=str(ref_dir), load_module_only=True, load_rng=False,
        )
