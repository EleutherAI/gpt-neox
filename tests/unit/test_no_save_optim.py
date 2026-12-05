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

from copy import deepcopy

import pytest
import torch

from megatron.checkpointing import save_ds_checkpoint
from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG


class FakeEngine:
    """
    Stands in for the parts of DeepSpeedEngine.save_checkpoint that decide which
    optimizer states are written: the engine fills in its own keys of the model
    states file and then applies client_state on top, and ZeRO / bf16 optimizer
    states go to a separate file only when save_zero_checkpoint is set.
    """

    def __init__(self, nvme_offload=False, fail=False):
        self.save_zero_checkpoint = True
        self.nvme_offload = nvme_offload
        self.fail = fail
        self.files = {}

    def zero_nvme_offload_optimizer(self):
        return self.nvme_offload

    def save_checkpoint(self, save_dir, tag=None, client_state={}):
        if self.fail:
            raise RuntimeError("save failed")
        state = {
            "module": "model weights",
            "optimizer": "optimizer states",
            "lr_scheduler": "lr scheduler states",
        }
        state.update(client_state)
        self.files["model_states"] = state
        if self.save_zero_checkpoint:
            self.files["optim_states"] = "zero optimizer states"


def make_neox_args(tmp_path, **overrides):
    config = deepcopy(BASE_CONFIG)
    # Avoid hardware discovery in NeoXArgs.calculate_derived on machines without GPUs.
    config["global_num_gpus"] = 1
    config.update(save=str(tmp_path), no_save_rng=True, **overrides)
    return NeoXArgs.from_dict(config)


@pytest.fixture(autouse=True)
def rank_zero(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *args, **kwargs: 0)


@pytest.mark.cpu
def test_optimizer_states_saved_by_default(tmp_path):
    engine = FakeEngine()
    save_ds_checkpoint(1, engine, make_neox_args(tmp_path))

    assert engine.files["model_states"]["optimizer"] == "optimizer states"
    assert engine.files["model_states"]["lr_scheduler"] == "lr scheduler states"
    assert "optim_states" in engine.files


@pytest.mark.cpu
def test_no_save_optim_leaves_out_optimizer_states(tmp_path):
    engine = FakeEngine()
    save_ds_checkpoint(1, engine, make_neox_args(tmp_path, no_save_optim=True))

    model_states = engine.files["model_states"]
    assert model_states["module"] == "model weights"
    assert model_states["iteration"] == 1
    assert model_states["optimizer"] is None
    assert model_states["lr_scheduler"] is None
    assert "optim_states" not in engine.files
    assert engine.save_zero_checkpoint


@pytest.mark.cpu
def test_no_save_optim_restores_engine_after_failed_save(tmp_path):
    engine = FakeEngine(fail=True)
    with pytest.raises(RuntimeError, match="save failed"):
        save_ds_checkpoint(1, engine, make_neox_args(tmp_path, no_save_optim=True))

    assert engine.save_zero_checkpoint


@pytest.mark.cpu
def test_no_save_optim_rejects_nvme_optimizer_offload(tmp_path):
    engine = FakeEngine(nvme_offload=True)
    with pytest.raises(ValueError, match="no_save_optim"):
        save_ds_checkpoint(1, engine, make_neox_args(tmp_path, no_save_optim=True))

    assert engine.files == {}
