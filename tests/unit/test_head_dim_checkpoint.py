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

from unittest.mock import Mock

import pytest
import torch

from megatron import mpu
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.neox_arguments import NeoXArgs


pytestmark = pytest.mark.cpu


def args(**overrides):
    config = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        num_layers=2,
        hidden_size=16,
        num_attention_heads=4,
        max_position_embeddings=8,
        no_save_rng=True,
        no_load_rng=True,
    )
    return NeoXArgs(**{**config, **overrides})


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)
    return Mock()


def save(engine, config):
    save_ds_checkpoint(3, engine, config)
    state = engine.save_checkpoint.call_args.kwargs["client_state"]
    engine.load_checkpoint.return_value = ("global_step3", state)
    return state["args"]


@pytest.mark.parametrize(
    "saved,requested,width",
    [
        ({}, {"head_dim": 4}, 4),
        ({"head_dim": 4}, {}, 4),
        ({"head_dim": 6}, {"head_dim": 6}, 6),
    ],
)
def test_checkpoint_round_trips_effective_head_dim(engine, saved, requested, width):
    assert save(engine, args(**saved))["head_dim"] == width
    assert load_checkpoint(args(**requested), engine, None, None) == 3


def test_checkpoint_rejects_different_head_dim_but_reads_legacy_metadata(engine):
    fixed_args = save(engine, args(head_dim=6))
    with pytest.raises(
        ValueError,
        match="head_dim mismatch: checkpoint saved 6, current config resolves to 4",
    ):
        load_checkpoint(args(), engine, None, None)
    # Older checkpoints lack this metadata, including early explicit-width runs.
    del fixed_args["head_dim"]
    assert load_checkpoint(args(head_dim=6), engine, None, None) == 3


@pytest.mark.parametrize("kinds,dim", [(["mamba"], None), (["mamba", "global"], 6)])
def test_checkpoint_only_derives_head_width_for_transformer_attention(
    engine, kinds, dim
):
    cfg = args(hidden_size=10, head_dim=dim, attention_config=[[kinds, "all"]])
    assert save(engine, cfg)["head_dim"] == dim
    assert load_checkpoint(cfg, engine, None, None) == 3
