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

from megatron.model.transformer import softcap_final_logits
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


def test_final_logit_softcapping_defaults_to_none():
    assert _make_neox_args().final_logit_softcapping is None


@pytest.mark.parametrize("cap", [0.0, -30.0])
def test_non_positive_cap_is_rejected(cap):
    with pytest.raises(ValueError, match="final_logit_softcapping must be greater"):
        _make_neox_args(final_logit_softcapping=cap)


def test_reward_model_head_is_rejected():
    with pytest.raises(ValueError, match="train_impl='rm'"):
        _make_neox_args(final_logit_softcapping=30.0, train_impl="rm")


def test_positive_cap_is_accepted():
    assert _make_neox_args(final_logit_softcapping=30.0).final_logit_softcapping == 30.0


def test_unset_cap_returns_logits_unchanged():
    logits = torch.randn(2, 3, 5)
    assert softcap_final_logits(logits, None) is logits


def test_cap_matches_formula_and_bounds_logits():
    cap = 30.0
    logits = torch.tensor([-1.0e4, -45.0, -1.0, 0.0, 0.01, 1.0, 45.0, 1.0e4])
    capped = softcap_final_logits(logits, cap)

    torch.testing.assert_close(capped, cap * torch.tanh(logits / cap))
    assert capped.abs().max() <= cap
    # Close to the identity for logits much smaller than the cap.
    torch.testing.assert_close(capped[3:6], logits[3:6], atol=1e-3, rtol=1e-3)
    # Order is preserved, so greedy decoding is unchanged.
    assert torch.equal(capped.argsort(), logits.argsort())


def test_cap_gradient():
    cap = 30.0
    logits = torch.linspace(-90.0, 90.0, 13, requires_grad=True)
    softcap_final_logits(logits, cap).sum().backward()
    expected = 1 - torch.tanh(logits.detach() / cap) ** 2
    torch.testing.assert_close(logits.grad, expected)


def _model_logits(topology, no_weight_tying, final_logit_softcapping):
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
        # A large init makes the uncapped logits exceed the cap.
        init_method="normal",
        output_layer_init_method="normal",
        init_method_std=1.0,
        no_weight_tying=no_weight_tying,
        final_logit_softcapping=final_logit_softcapping,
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
def test_model_logits_are_capped(no_weight_tying):
    cap = 2.0
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        uncapped, capped = pool.submit(
            _run, [(no_weight_tying, None), (no_weight_tying, cap)]
        ).result()

    assert uncapped.shape == capped.shape
    assert uncapped.abs().max() > cap
    assert capped.abs().max() <= cap
    torch.testing.assert_close(capped, cap * torch.tanh(uncapped / cap))
