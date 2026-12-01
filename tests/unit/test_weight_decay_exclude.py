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
from unittest.mock import Mock

import pytest
import torch

from megatron.model.norms import RMSNorm
from megatron.model.utils import (
    get_params_for_weight_decay_optimization,
    mark_weight_decay_group,
)
from megatron.neox_arguments import NeoXArgs
from megatron.optimizers import SM3

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({}, None),
        ({"weight_decay": 0.0}, None),
        ({"weight_decay_exclude": []}, None),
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
        ({"weight_decay": 0.0, "weight_decay_exclude": []}, "is 0"),
        ({"weight_decay": 0.0, "weight_decay_exclude": None}, "is 0"),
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
def test_validation(overrides, error):
    from tests.common import BASE_CONFIG

    config = deepcopy(BASE_CONFIG)
    config.update(global_num_gpus=1, user_script="train.py", pos_emb="learned")
    config.update(overrides)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            NeoXArgs.from_dict(config)
        return
    args = NeoXArgs.from_dict(config)
    expected = config.get(
        "weight_decay_exclude", ["norms", "biases"] if args.weight_decay else None
    )
    assert args.weight_decay_exclude == expected
    worker = NeoXArgs.consume_neox_args(input_args=args.get_deepspeed_main_args())
    assert worker.weight_decay_exclude == expected


class _ToyModel(torch.nn.Module):
    """One parameter of each kind the grouping tells apart."""

    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 4)
        mark_weight_decay_group([self.embedding.weight], "input_embeddings")
        self.linear = torch.nn.Linear(4, 4)
        self.norm = RMSNorm(4, bias=True)
        self.vector = torch.nn.Parameter(torch.ones(4))
        self.flagged = torch.nn.Parameter(torch.ones(4, 4))
        self.flagged._no_weight_decay = True
        # a matrix as ZeRO-3 leaves it: partitioned, with the full shape in ds_shape
        self.partitioned = torch.nn.Parameter(torch.empty(0))
        self.partitioned.ds_shape = torch.Size([4, 4])
        self.partitioned.ds_numel = 16


def _decayed(exclude):
    args = SimpleNamespace(weight_decay=0.1, weight_decay_exclude=exclude)
    model = _ToyModel()
    names = {id(p): name for name, p in model.named_parameters()}
    decay, no_decay = get_params_for_weight_decay_optimization(model, args)
    assert no_decay["weight_decay"] == 0.0
    assert len(decay["params"]) + len(no_decay["params"]) == len(names)
    return {names[id(p)] for p in decay["params"]}


MATRICES = {"embedding.weight", "linear.weight", "partitioned"}
VECTORS = {"vector", "linear.bias", "norm.scale", "norm.offset"}


@pytest.mark.parametrize(
    ("exclude", "decayed"),
    [
        ([], MATRICES | VECTORS),
        (["norms"], MATRICES | {"vector", "linear.bias"}),
        (["biases"], MATRICES | {"vector", "norm.scale"}),
        (["norms", "biases"], MATRICES | {"vector"}),
        (["non_matrix"], MATRICES),
        (["input_embeddings"], (MATRICES - {"embedding.weight"}) | VECTORS),
    ],
)
def test_grouping(exclude, decayed):
    assert _decayed(exclude) == decayed


def test_zero_weight_decay_returns_one_group():
    args = SimpleNamespace(weight_decay=0.0, weight_decay_exclude=None)
    model = _ToyModel()
    (group,) = get_params_for_weight_decay_optimization(model, args)
    assert len(group["params"]) == len(list(model.parameters()))


def test_logs_group_sizes(capsys):
    _decayed(["norms", "biases", "input_embeddings", "non_matrix"])
    assert capsys.readouterr().out.splitlines() == [
        "> weight decay groups:",
        "    decayed: 2 tensors, 32 parameters",
        "    exempt, norms: 2 tensors, 8 parameters",
        "    exempt, biases: 1 tensor, 4 parameters",
        "    exempt, flagged in code: 1 tensor, 16 parameters",
        "    exempt, input_embeddings: 1 tensor, 64 parameters",
        "    exempt, non_matrix: 1 tensor, 4 parameters",
    ]


@pytest.mark.parametrize(
    ("exclude", "exempt"),
    [
        (["norms"], {"layer_norm_weight", "layer_norm_bias"}),
        (["biases"], {"layer_norm_bias", "fc1_bias", "fc2_bias"}),
        ([], set()),
    ],
)
@pytest.mark.parametrize("optimizer_cls", [torch.optim.SGD, SM3])
def test_fused_mlp_optimizer_update(exclude, exempt, optimizer_cls):
    # Parameter names registered directly on a Transformer Engine LayerNormMLP.
    layer = torch.nn.Module()
    for name in ("layer_norm_weight", "layer_norm_bias", "fc1_bias", "fc2_bias"):
        layer.register_parameter(name, torch.nn.Parameter(torch.ones(4)))
    layer.fc1_weight = torch.nn.Parameter(torch.ones(4, 4))
    layer.fc2_weight = torch.nn.Parameter(torch.ones(4, 4))
    args = SimpleNamespace(weight_decay=0.5, weight_decay_exclude=exclude)
    groups = get_params_for_weight_decay_optimization(layer, args)
    optimizer = optimizer_cls(groups, lr=0.25)
    for param in layer.parameters():
        param.grad = torch.zeros_like(param)
    optimizer.step()
    for name, param in layer.named_parameters():
        expected = 1.0 if name in exempt else 0.875
        torch.testing.assert_close(param, torch.full_like(param, expected))


def test_dummy_optimizer_accepts_fully_exempt_pipeline_stage():
    from megatron.training import get_optimizer

    stage = torch.nn.Sequential(
        torch.nn.LayerNorm(4), torch.nn.Linear(4, 32, bias=False)
    )
    mark_weight_decay_group(stage[1].parameters(), "output_layer")
    args = SimpleNamespace(
        weight_decay=0.1,
        weight_decay_exclude=["norms", "output_layer"],
        parameterization="sp",
        no_load_optim=True,
        deepspeed=True,
        deepspeed_extra_args=None,
    )
    optimizer, _ = get_optimizer(stage, args)
    (group,) = optimizer.param_groups
    assert len(group["params"]) == 1
    assert group["weight_decay"] == 0.0


def test_checkpoint_resume_checks_exclusions(monkeypatch):
    from megatron import checkpointing
    from tests.common import BASE_CONFIG

    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=1,
        no_save_rng=True,
        no_load_rng=True,
        weight_decay_exclude=["norms", "input_embeddings"],
    )
    args = NeoXArgs.from_dict(config)
    engine = Mock()
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(checkpointing.mpu, "get_data_parallel_rank", lambda: 0)
    checkpointing.save_ds_checkpoint(42, engine, args)
    state = engine.save_checkpoint.call_args.kwargs["client_state"]
    engine.load_checkpoint.return_value = ("global_step42", state)

    args.weight_decay_exclude = ["input_embeddings", "norms"]
    assert checkpointing.load_checkpoint(args, engine, None, None) == 42
    args.weight_decay_exclude = ["output_layer", "norms"]
    with pytest.raises(ValueError, match="Cannot resume optimizer state"):
        checkpointing.load_checkpoint(args, engine, None, None)
    args.finetune = True
    assert checkpointing.load_checkpoint(args, engine, None, None) == 0
    assert engine.load_checkpoint.call_args.kwargs["load_module_only"]

    args.finetune = False
    del state["weight_decay_exclude"]
    with pytest.raises(ValueError, match="unrecorded"):
        checkpointing.load_checkpoint(args, engine, None, None)
    args.weight_decay_exclude = ["norms", "biases"]
    assert checkpointing.load_checkpoint(args, engine, None, None) == 42


@pytest.mark.parametrize("router_type", ["SinkhornRouter", "TopKTokenChoiceRouter"])
def test_router_uses_selected_policy(monkeypatch, router_type):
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
        weight_decay=0.1,
        weight_decay_exclude=[],
    )
    router = getattr(router_module, router_type)(args, torch.nn.init.normal_)
    decay, _ = get_params_for_weight_decay_optimization(router, args)
    assert len(decay["params"]) == 1 and decay["params"][0] is router.layer.weight
    args.weight_decay_exclude = ["router"]
    _, exempt = get_params_for_weight_decay_optimization(router, args)
    assert len(exempt["params"]) == 1 and exempt["params"][0] is router.layer.weight


def _exempt_matrices(overrides):
    """Build a small model and return the names of its exempt matrices."""
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron import mpu
    from megatron.model import GPT2ModelPipe
    from megatron.model.parameterization import get_param_groups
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
