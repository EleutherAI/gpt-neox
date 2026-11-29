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

import pytest
import torch

from megatron.model.transformer import scale_output_logits
from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG

pytestmark = pytest.mark.cpu


def _make_neox_args(**updates):
    config = deepcopy(BASE_CONFIG)
    config["global_num_gpus"] = 1
    config["use_cpu_initialization"] = True
    config["precision"] = "fp32"
    config.update(updates)
    return NeoXArgs.from_dict(config)


def test_output_logit_scale_defaults_to_one():
    assert _make_neox_args().output_logit_scale == 1.0


@pytest.mark.parametrize("scale", [0.0, -0.0625])
def test_non_positive_scale_is_rejected(scale):
    with pytest.raises(ValueError, match="output_logit_scale must be greater"):
        _make_neox_args(output_logit_scale=scale)


def test_reward_model_head_is_rejected():
    with pytest.raises(ValueError, match="train_impl='rm'"):
        _make_neox_args(output_logit_scale=0.0625, train_impl="rm")


def test_reward_model_head_accepts_default_scale():
    assert _make_neox_args(train_impl="rm").output_logit_scale == 1.0


@pytest.mark.parametrize("scale", [0.0625, 0.125, 2])
def test_positive_scale_is_accepted(scale):
    assert _make_neox_args(output_logit_scale=scale).output_logit_scale == scale


def test_unit_scale_returns_logits_unchanged():
    logits = torch.randn(2, 3, 5)
    assert scale_output_logits(logits, 1.0) is logits


def test_scale_multiplies_logits():
    logits = torch.randn(2, 3, 5)
    torch.testing.assert_close(scale_output_logits(logits, 0.0625), logits * 0.0625)
    # Granite divides by logits_scaling, which a scale of 1 / logits_scaling matches.
    torch.testing.assert_close(scale_output_logits(logits, 1 / 16), logits / 16)


def test_scale_gradient():
    logits = torch.randn(4, 7, requires_grad=True)
    scale_output_logits(logits, 0.0625).sum().backward()
    torch.testing.assert_close(logits.grad, torch.full_like(logits, 0.0625))


def test_hf_export_refuses_scaled_logits(tmp_path):
    pytest.importorskip("transformers")
    from tools.ckpts import convert_neox_to_hf

    config = {"norm": "layernorm", "output-logit-scale": 0.0625}
    with pytest.raises(NotImplementedError, match="output_logit_scale"):
        convert_neox_to_hf.convert(
            str(tmp_path / "ckpt"), config, str(tmp_path / "hf"), sequential=False
        )


def _model_logits(topology, no_weight_tying, output_logit_scale):
    from megatron.model import GPT2ModelPipe

    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=1,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        seq_length=16,
        max_position_embeddings=16,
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
        hidden_dropout=0.0,
        attention_dropout=0.0,
        no_weight_tying=no_weight_tying,
        output_logit_scale=output_logit_scale,
    )
    args = NeoXArgs.from_dict(config)
    args.build_tokenizer()
    torch.manual_seed(0)
    model = GPT2ModelPipe(neox_args=args, topology=topology).to_sequential()
    model.eval()

    tokens = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(1))
    inputs = (
        tokens,
        torch.arange(16).expand(2, -1),
        torch.ones(1, 1, 16, 16).tril() < 0.5,
    )
    with torch.no_grad():
        return model(inputs)


def _run(runs):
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
    return [_model_logits(topology, *run) for run in runs]


@pytest.mark.parametrize(
    "no_weight_tying", [True, False], ids=["untied_output_layer", "tied_embeddings"]
)
def test_model_logits_are_scaled(no_weight_tying):
    scale = 0.0625
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        unscaled, scaled = pool.submit(
            _run, [(no_weight_tying, 1.0), (no_weight_tying, scale)]
        ).result()

    assert unscaled.shape == scaled.shape
    assert unscaled.abs().max() > 0
    torch.testing.assert_close(scaled, unscaled * scale)
