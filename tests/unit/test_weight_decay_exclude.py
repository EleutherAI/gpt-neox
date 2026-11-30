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

import multiprocessing
import os
import socket
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from megatron.model.norms import RMSNorm
from megatron.model.utils import (
    get_params_for_weight_decay_optimization,
    mark_weight_decay_group,
)
from megatron.neox_arguments.arguments import _validate_weight_decay_args

pytestmark = pytest.mark.cpu


def validate(**overrides):
    args = dict(
        weight_decay=0.1,
        weight_decay_exclude=None,
        weight_decay_norms_and_biases=False,
        no_weight_tying=True,
        pos_emb="learned",
        moe_num_experts=1,
    )
    args.update(overrides)
    _validate_weight_decay_args(**args)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"weight_decay": 0.0},
        {"weight_decay_exclude": []},
        {"weight_decay_exclude": ["input_embeddings"]},
        {"weight_decay_exclude": ["non_matrix"], "weight_decay_norms_and_biases": True},
        {
            "weight_decay_exclude": ["input_embeddings", "output_layer"],
            "no_weight_tying": False,
        },
        {"weight_decay_exclude": ["position_embeddings"], "pos_emb": "rpe"},
        {"weight_decay_exclude": ["router"], "moe_num_experts": 8},
    ],
)
def test_validation_accepts(overrides):
    validate(**overrides)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"weight_decay_exclude": ["embeddings"]}, "Unknown"),
        ({"weight_decay": 0.0, "weight_decay_exclude": ["non_matrix"]}, "is 0"),
        ({"weight_decay": 0.0, "weight_decay_norms_and_biases": True}, "is 0"),
        (
            {"weight_decay_exclude": ["input_embeddings"], "no_weight_tying": False},
            "tied embeddings",
        ),
        (
            {"weight_decay_exclude": ["output_layer"], "no_weight_tying": False},
            "tied embeddings",
        ),
        (
            {"weight_decay_exclude": ["position_embeddings"], "pos_emb": "rotary"},
            "pos_emb",
        ),
        ({"weight_decay_exclude": ["router"]}, "moe_num_experts"),
    ],
)
def test_validation_rejects(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate(**overrides)


class _ToyModel(torch.nn.Module):
    """An embedding, a linear with a bias, a norm, a per-channel vector, and a
    parameter flagged in code."""

    def __init__(self, weight_decay_exclude):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 4)
        mark_weight_decay_group(
            [self.embedding.weight], "input_embeddings", weight_decay_exclude
        )
        self.linear = torch.nn.Linear(4, 4)
        self.norm = RMSNorm(4)
        self.vector = torch.nn.Parameter(torch.ones(4))
        self.flagged = torch.nn.Parameter(torch.ones(4, 4))
        self.flagged._no_weight_decay = True


def _decayed(weight_decay_exclude=None, weight_decay_norms_and_biases=False):
    args = SimpleNamespace(
        weight_decay=0.1,
        weight_decay_exclude=weight_decay_exclude,
        weight_decay_norms_and_biases=weight_decay_norms_and_biases,
    )
    model = _ToyModel(weight_decay_exclude)
    names = {id(p): name for name, p in model.named_parameters()}
    decay, no_decay = get_params_for_weight_decay_optimization(model, args)
    assert no_decay["weight_decay"] == 0.0
    assert len(decay["params"]) + len(no_decay["params"]) == len(names)
    return {names[id(p)] for p in decay["params"]}


@pytest.mark.parametrize(
    ("exclude", "norms_and_biases", "decayed"),
    [
        (None, False, {"embedding.weight", "linear.weight", "vector"}),
        (["input_embeddings"], False, {"linear.weight", "vector"}),
        (["non_matrix"], False, {"embedding.weight", "linear.weight"}),
        (
            None,
            True,
            {
                "embedding.weight",
                "linear.weight",
                "linear.bias",
                "norm.scale",
                "vector",
            },
        ),
        # "non_matrix" still exempts the norms and biases it covers
        (["non_matrix"], True, {"embedding.weight", "linear.weight"}),
    ],
)
def test_grouping(exclude, norms_and_biases, decayed):
    assert _decayed(exclude, norms_and_biases) == decayed


def test_zero_weight_decay_returns_one_group():
    args = SimpleNamespace(
        weight_decay=0.0,
        weight_decay_exclude=None,
        weight_decay_norms_and_biases=False,
    )
    model = _ToyModel(None)
    (group,) = get_params_for_weight_decay_optimization(model, args)
    assert len(group["params"]) == len(list(model.parameters()))


def test_logs_group_sizes(capsys):
    _decayed(["input_embeddings", "non_matrix"])
    out = capsys.readouterr().out
    assert "decayed: 1 tensor, 16 parameters" in out
    assert "exempt, input_embeddings: 1 tensor, 64 parameters" in out
    assert "exempt, non_matrix: 1 tensor, 4 parameters" in out
    assert "exempt, flagged in code: 1 tensor, 16 parameters" in out
    assert "exempt, norms: 1 tensor, 4 parameters" in out
    assert "exempt, biases: 1 tensor, 4 parameters" in out


@pytest.mark.parametrize("exclude", [None, ["router"]])
def test_router_is_marked(monkeypatch, exclude):
    from megatron.model.router import TopKTokenChoiceRouter

    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    args = SimpleNamespace(
        hidden_size=8,
        moe_num_experts=4,
        moe_jitter_eps=None,
        moe_top_k=1,
        params_dtype=torch.float32,
        weight_decay_exclude=exclude,
    )
    router = TopKTokenChoiceRouter(args, torch.nn.init.normal_)
    assert router.layer.weight._weight_decay_groups == ("router",)
    assert getattr(router.layer.weight, "_no_weight_decay", False) == bool(exclude)


def _model_weight_decay(topology, overrides):
    """Build a small model and return {parameter name: (weight decay, ndim)}."""
    from megatron.model import GPT2ModelPipe
    from megatron.model.parameterization import get_param_groups
    from megatron.neox_arguments import NeoXArgs
    from tests.common import BASE_CONFIG

    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=1,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        seq_length=32,
        max_position_embeddings=32,
        pipe_parallel_size=0,
        use_cpu_initialization=True,
        precision="fp32",
        checkpoint_activations=False,
        partition_activations=False,
        tokenizer_type="CharLevelTokenizer",
        attention_config=[[["global"], "all"]],
        scaled_upper_triang_masked_softmax_fusion=False,
        bias_gelu_fusion=False,
        rope_fusion=False,
        layernorm_fusion=False,
        weight_decay=0.1,
        optimizer={"type": "adam", "params": {"lr": 1e-3}},
    )
    config.update(overrides)
    args = NeoXArgs.from_dict(config)
    args.build_tokenizer()
    model = GPT2ModelPipe(neox_args=args, topology=topology)
    if not args.is_pipe_parallel:
        model = model.to_sequential()
    names = {id(p): name for name, p in model.named_parameters()}
    return {
        names[id(p)]: (group.get("weight_decay", args.weight_decay), p.ndim)
        for group in get_param_groups(model, args)
        for p in group["params"]
    }


def _run(cases):
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron import mpu

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="1",
    )
    deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)
    return [_model_weight_decay(topology, case) for case in cases]


def _exempt(groups, *patterns, matrices=False):
    """Names of exempt parameters containing any of `patterns` (all if none given)."""
    return {
        name
        for name, (wd, ndim) in groups.items()
        if wd == 0.0
        and (not patterns or any(pattern in name for pattern in patterns))
        and (ndim >= 2 or not matrices)
    }


def test_model_groups():
    cases = [
        # untied, learned positions
        dict(
            no_weight_tying=True,
            pos_emb="learned",
            weight_decay_exclude=[
                "input_embeddings",
                "position_embeddings",
                "output_layer",
            ],
        ),
        # tied, as a PipelineModule with the embedding in tied_modules
        dict(
            no_weight_tying=False,
            pos_emb="rotary",
            pipe_parallel_size=1,
            weight_decay_exclude=["input_embeddings", "output_layer"],
        ),
        # OLMo 3 style, under muP
        dict(
            no_weight_tying=True,
            pos_emb="rotary",
            weight_decay_exclude=["input_embeddings"],
            parameterization="mup",
            mup_base_hidden_size=32,
        ),
        # relative position bias table
        dict(
            no_weight_tying=True,
            pos_emb="rpe",
            weight_decay_exclude=["position_embeddings"],
        ),
        # decay norms and biases, but only matrices
        dict(
            no_weight_tying=True,
            pos_emb="rpe",
            weight_decay_exclude=["non_matrix"],
            weight_decay_norms_and_biases=True,
        ),
        # defaults
        dict(no_weight_tying=True, pos_emb="learned"),
    ]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        untied, tied, mup, rpe, non_matrix, default = pool.submit(_run, cases).result()

    assert _exempt(untied, matrices=True) == _exempt(
        untied, "word_embeddings", "position_embeddings", "final_linear"
    )
    assert len(_exempt(untied, matrices=True)) == 3

    assert _exempt(tied, matrices=True) == _exempt(tied, "word_embeddings")
    assert len(_exempt(tied, matrices=True)) == 1

    assert _exempt(mup, matrices=True) == _exempt(mup, "word_embeddings")
    assert len(_exempt(mup, matrices=True)) == 1

    assert _exempt(rpe, matrices=True) == _exempt(rpe, "rpe")
    assert len(_exempt(rpe, matrices=True)) == 1

    # exactly the vectors are exempt, the RPE table included in the decayed matrices
    assert _exempt(non_matrix) == {
        name for name, (_, ndim) in non_matrix.items() if ndim < 2
    }
    assert any("rpe" in name for name in non_matrix)

    # by default only norms and biases are exempt
    assert not _exempt(default, matrices=True)
    assert _exempt(default, "bias") and _exempt(default, "norm")
