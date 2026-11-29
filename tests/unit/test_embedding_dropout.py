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

"""embedding_dropout sets the input embedding dropout apart from hidden_dropout."""

import multiprocessing
import os
import socket
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import pytest

from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG

pytestmark = pytest.mark.cpu

# Phi-2 pretraining dropout: resid_pdrop 0.1, embd_pdrop 0.0, attn_pdrop 0.0
PHI_2_DROPOUT = {
    "hidden_dropout": 0.1,
    "embedding_dropout": 0.0,
    "attention_dropout": 0.0,
}
INHERITED_DROPOUT = {"hidden_dropout": 0.1}

MODEL_CASES = {
    (name, no_weight_tying): dict(dropout, no_weight_tying=no_weight_tying)
    for name, dropout in (("phi_2", PHI_2_DROPOUT), ("inherited", INHERITED_DROPOUT))
    for no_weight_tying in (True, False)
}
TYING = pytest.mark.parametrize(
    "no_weight_tying", [True, False], ids=["untied", "tied"]
)


def _make_neox_args(**updates):
    config = deepcopy(BASE_CONFIG)
    config["global_num_gpus"] = 1
    config.update(updates)
    return NeoXArgs.from_dict(config)


@pytest.mark.parametrize(
    ("updates", "expected"),
    [
        ({"hidden_dropout": 0.1}, 0.1),
        ({"hidden_dropout": 0.1, "embedding_dropout": None}, 0.1),
        ({"hidden_dropout": 0.0}, 0.0),
        (PHI_2_DROPOUT, 0.0),
        ({"hidden_dropout": 0.0, "embedding_dropout": 0.2}, 0.2),
    ],
    ids=["unset", "null", "unset-zero", "phi-2", "embedding-only"],
)
def test_embedding_dropout_resolution(updates, expected):
    neox_args = _make_neox_args(**updates)

    assert neox_args.embedding_dropout == expected
    assert neox_args.hidden_dropout == updates["hidden_dropout"]


def _build_model(topology, updates):
    import torch

    from megatron.model import GPT2ModelPipe
    from megatron.model.transformer import ParallelTransformerLayerPipe
    from megatron.model.word_embeddings import EmbeddingPipe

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
        optimizer={"type": "adam", "params": {"lr": 1e-3}},
    )
    config.update(updates)
    args = NeoXArgs.from_dict(config)
    args.build_tokenizer()
    torch.manual_seed(0)
    model = GPT2ModelPipe(neox_args=args, topology=topology).to_sequential()

    embeddings = [m for m in model.modules() if isinstance(m, EmbeddingPipe)]
    assert len(embeddings) == 1
    embedding = embeddings[0]
    layers = [m for m in model.modules() if isinstance(m, ParallelTransformerLayerPipe)]

    tokens = torch.randint(0, 256, (2, 32), generator=torch.Generator().manual_seed(1))
    inputs = (
        tokens,
        torch.arange(32).expand(2, -1),
        torch.ones(1, 1, 32, 32).tril() < 0.5,
    )
    with torch.no_grad():
        embedding.eval()
        clean = embedding(inputs)[0]
        embedding.train()
        trained = embedding(inputs)[0]

    return {
        "embedding_p": embedding.embedding_dropout.p,
        "embedding_dropout_applied": not torch.equal(clean, trained),
        "hidden_dropout": [layer.hidden_dropout for layer in layers],
    }


def _build_models(cases):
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
    return {key: _build_model(topology, updates) for key, updates in cases.items()}


@pytest.fixture(scope="module")
def models():
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        return pool.submit(_build_models, MODEL_CASES).result()


@TYING
def test_phi_2_settings_drop_residuals_but_not_embeddings(models, no_weight_tying):
    model = models[("phi_2", no_weight_tying)]

    assert model["embedding_p"] == 0.0
    assert not model["embedding_dropout_applied"]
    assert model["hidden_dropout"] == [0.1, 0.1]


@TYING
def test_unset_embedding_dropout_inherits_hidden_dropout(models, no_weight_tying):
    model = models[("inherited", no_weight_tying)]

    assert model["embedding_p"] == 0.1
    assert model["embedding_dropout_applied"]
    assert model["hidden_dropout"] == [0.1, 0.1]
