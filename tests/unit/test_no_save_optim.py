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
from datetime import timedelta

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

    def __init__(self, nvme_offload=False, fail=False, partition_weights=False):
        self.save_zero_checkpoint = True
        self.nvme_offload = nvme_offload
        self.partition_weights = partition_weights
        self.local_rank = 0
        self.world_size = 1
        self.device = torch.device("cpu")
        self.fail = fail
        self.files = {}

    def zero_nvme_offload_optimizer(self):
        return self.nvme_offload

    def zero_optimization_partition_weights(self):
        return self.partition_weights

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


@pytest.mark.cpu
def test_no_save_optim_rejects_zero3_before_writing(tmp_path):
    engine = FakeEngine(partition_weights=True)
    args = make_neox_args(tmp_path, no_save_optim=True)

    with pytest.raises(ValueError, match="ZeRO-3"):
        save_ds_checkpoint(1, engine, args)
    assert engine.files == {}
    assert engine.save_zero_checkpoint
    assert not list(tmp_path.iterdir())

    args.no_save_optim = False
    save_ds_checkpoint(1, engine, args)
    assert "optim_states" in engine.files


def _check_conflicting_tag(rank, tmp_path):
    # Simulate two nodes with distinct checkpoint roots. Only node 1 has a shard.
    torch.distributed.init_process_group(
        "gloo",
        init_method=(tmp_path / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        engine = FakeEngine()
        engine.world_size = 2
        root = tmp_path / f"node{rank}"
        args = make_neox_args(root, no_save_optim=True)
        with pytest.raises(FileExistsError, match="global_step1.*optimizer shards"):
            save_ds_checkpoint(1, engine, args)
        with pytest.raises(
            NotADirectoryError, match="check for existing optimizer shards"
        ):
            save_ds_checkpoint(3, engine, args)
        assert engine.files == {}
        assert engine.save_zero_checkpoint

        # A shard in step 1 must not prevent a model-only save at another step.
        save_ds_checkpoint(2, engine, args)
        assert engine.files["model_states"]["iteration"] == 2
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.cpu
def test_no_save_optim_rejects_existing_shards_on_all_ranks(tmp_path):
    tag = tmp_path / "node1" / "global_step1"
    tag.mkdir(parents=True)
    shard = tag / "bf16_zero_pp_rank_1_mp_rank_00_optim_states.pt"
    shard.write_bytes(b"original optimizer")
    (tag.parent / "global_step3").write_text("not a checkpoint directory")

    torch.multiprocessing.spawn(_check_conflicting_tag, args=(tmp_path,), nprocs=2)
    assert shard.read_bytes() == b"original optimizer"
