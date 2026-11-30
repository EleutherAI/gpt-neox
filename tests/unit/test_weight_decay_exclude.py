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


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"weight_decay": 0.0}, None),
        (
            {
                "weight_decay_exclude": ["input_embeddings", "output_layer"],
                "no_weight_tying": False,
            },
            None,
        ),
        ({"weight_decay_exclude": ["position_embeddings"], "pos_emb": "rpe"}, None),
        ({"weight_decay_exclude": ["router"], "moe_num_experts": 8}, None),
        ({"weight_decay_exclude": ["embeddings"]}, "Unknown"),
        ({"weight_decay": 0.0, "weight_decay_exclude": ["non_matrix"]}, "is 0"),
        ({"weight_decay": 0.0, "weight_decay_norms_and_biases": True}, "is 0"),
        (
            {"weight_decay_exclude": ["input_embeddings"], "no_weight_tying": False},
            "tied embeddings",
        ),
        (
            {"weight_decay_exclude": ["position_embeddings"], "pos_emb": "rotary"},
            "pos_emb",
        ),
        ({"weight_decay_exclude": ["router"]}, "moe_num_experts"),
    ],
)
def test_validation(overrides, error):
    args = dict(
        weight_decay=0.1,
        weight_decay_exclude=None,
        weight_decay_norms_and_biases=False,
        no_weight_tying=True,
        pos_emb="learned",
        moe_num_experts=1,
    )
    args.update(overrides)
    if error is None:
        _validate_weight_decay_args(**args)
    else:
        with pytest.raises(ValueError, match=error):
            _validate_weight_decay_args(**args)


class _ToyModel(torch.nn.Module):
    """One parameter of each kind the grouping tells apart."""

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
        # a matrix as ZeRO-3 leaves it: partitioned, with the full shape in ds_shape
        self.partitioned = torch.nn.Parameter(torch.empty(0))
        self.partitioned.ds_shape = torch.Size([4, 4])
        self.partitioned.ds_numel = 16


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


MATRICES = {"embedding.weight", "linear.weight", "partitioned"}


@pytest.mark.parametrize(
    ("exclude", "norms_and_biases", "decayed"),
    [
        (None, False, MATRICES | {"vector"}),
        (["input_embeddings"], False, MATRICES - {"embedding.weight"} | {"vector"}),
        (["non_matrix"], False, MATRICES),
        (None, True, MATRICES | {"vector", "linear.bias", "norm.scale"}),
        # the exclusions add to norms_and_biases rather than being overridden by it
        (["non_matrix"], True, MATRICES),
    ],
)
def test_grouping(exclude, norms_and_biases, decayed):
    assert _decayed(exclude, norms_and_biases) == decayed


def test_zero_weight_decay_returns_one_group():
    args = SimpleNamespace(
        weight_decay=0.0, weight_decay_exclude=None, weight_decay_norms_and_biases=False
    )
    model = _ToyModel(None)
    (group,) = get_params_for_weight_decay_optimization(model, args)
    assert len(group["params"]) == len(list(model.parameters()))


def test_logs_group_sizes(capsys):
    _decayed(["input_embeddings", "non_matrix"])
    assert capsys.readouterr().out.splitlines() == [
        "> weight decay groups:",
        "    decayed: 2 tensors, 32 parameters",
        "    exempt, norms: 1 tensor, 4 parameters",
        "    exempt, biases: 1 tensor, 4 parameters",
        "    exempt, flagged in code: 1 tensor, 16 parameters",
        "    exempt, input_embeddings: 1 tensor, 64 parameters",
        "    exempt, non_matrix: 1 tensor, 4 parameters",
    ]


@pytest.mark.parametrize("router_type", ["SinkhornRouter", "TopKTokenChoiceRouter"])
def test_router_is_flagged(monkeypatch, router_type):
    import megatron.model.router as router_module

    # the routers allocate on the current CUDA device and look up the model-parallel group
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(router_module, "get_model_parallel_group", lambda: None)
    monkeypatch.setattr(router_module, "get_model_parallel_rank", lambda: 0)
    args = SimpleNamespace(
        hidden_size=8,
        moe_num_experts=4,
        moe_jitter_eps=None,
        moe_top_k=1,
        params_dtype=torch.float32,
        weight_decay_exclude=["router"],
    )
    router = getattr(router_module, router_type)(args, torch.nn.init.normal_)
    assert router.layer.weight._no_weight_decay


def _exempt_matrices(overrides):
    """Build a small model and return the names of its exempt matrices."""
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron import mpu
    from megatron.model import GPT2ModelPipe
    from megatron.model.parameterization import get_param_groups
    from megatron.neox_arguments import NeoXArgs
    from tests.common import BASE_CONFIG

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
        no_weight_tying=True,
        pos_emb="rotary",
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
        names[id(p)]
        for group in get_param_groups(model, args)
        if group.get("weight_decay", args.weight_decay) == 0.0
        for p in group["params"]
        if p.ndim >= 2
    }


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            dict(
                pos_emb="learned",
                weight_decay_exclude=[
                    "input_embeddings",
                    "position_embeddings",
                    "output_layer",
                ],
            ),
            ["word_embeddings", "position_embeddings", "final_linear"],
        ),
        # one module in tied_modules serves both ends of the pipeline
        (
            dict(
                no_weight_tying=False,
                pipe_parallel_size=1,
                weight_decay_exclude=["input_embeddings", "output_layer"],
            ),
            ["word_embeddings"],
        ),
        (
            dict(
                weight_decay_exclude=["input_embeddings"],
                parameterization="mup",
                mup_base_hidden_size=32,
            ),
            ["word_embeddings"],
        ),
        (
            dict(pos_emb="rpe", weight_decay_exclude=["position_embeddings"]),
            ["rpe"],
        ),
    ],
    ids=["untied", "tied-pipeline", "mup", "rpe"],
)
def test_model_exempts_listed_groups(overrides, expected):
    # a fresh process, since the model needs torch.distributed
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        exempt = pool.submit(_exempt_matrices, overrides).result()
    assert len(exempt) == len(expected)
    assert all(any(part in name for name in exempt) for part in expected)
