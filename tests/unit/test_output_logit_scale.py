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

import os
import socket
from copy import deepcopy
from time import monotonic
from unittest.mock import Mock

import pytest
import torch
import torch.multiprocessing as mp

from megatron.checkpointing import check_checkpoint_args, save_ds_checkpoint
from megatron.model.parameterization import output_multiplier
from megatron.model.transformer import scale_output_logits
from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG

pytestmark = pytest.mark.cpu

# Command R+'s logit_scale, which is not a power of two.
SCALE = 0.8333333333333334
HIDDEN_SIZE = 64
MUP_BASE_HIDDEN_SIZE = 32
MUP_OUTPUT_TEMP = 2.0
_TP_TEST_TIMEOUT_SECONDS = 300


def _config(**updates):
    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=1,
        use_cpu_initialization=True,
        precision="fp32",
        init_method="normal",
        output_layer_init_method="normal",
        optimizer={"type": "adam", "params": {"lr": 1e-3}},
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=4,
        mup_base_hidden_size=MUP_BASE_HIDDEN_SIZE,
        mup_output_temp=MUP_OUTPUT_TEMP,
    )
    config.update(updates)
    return config


def _make_neox_args(**updates):
    return NeoXArgs.from_dict(_config(**updates))


def _mup_multiplier():
    return 1.0 / (MUP_OUTPUT_TEMP * HIDDEN_SIZE / MUP_BASE_HIDDEN_SIZE)


def test_output_logit_scale_defaults_to_one():
    assert _make_neox_args().output_logit_scale == 1.0


@pytest.mark.parametrize(
    "scale", [0.0, -0.0625, float("nan"), float("inf"), -float("inf")]
)
def test_invalid_scale_is_rejected(scale):
    with pytest.raises(
        ValueError, match="output_logit_scale must be finite and greater than 0"
    ):
        _make_neox_args(output_logit_scale=scale)


def test_reward_model_head_is_rejected():
    with pytest.raises(ValueError, match="train_impl='rm'"):
        _make_neox_args(output_logit_scale=0.0625, train_impl="rm")


def test_reward_model_head_accepts_default_scale():
    assert _make_neox_args(train_impl="rm").output_logit_scale == 1.0


@pytest.mark.parametrize("scale", [0.0625, 0.125, SCALE, 2])
def test_positive_scale_is_accepted(scale):
    assert _make_neox_args(output_logit_scale=scale).output_logit_scale == scale


def test_checkpoint_validates_output_logit_scale(monkeypatch):
    args = _make_neox_args(output_logit_scale=SCALE, no_save_rng=True)
    model = Mock()
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    save_ds_checkpoint(1, model, args)
    saved_args = model.save_checkpoint.call_args.kwargs["client_state"]["args"]
    assert saved_args["output_logit_scale"] == SCALE
    check_checkpoint_args(args, saved_args)

    default_args = _make_neox_args()
    with pytest.raises(AssertionError, match="output_logit_scale"):
        check_checkpoint_args(default_args, saved_args)

    del saved_args["output_logit_scale"]  # Older checkpoints omit this field.
    check_checkpoint_args(default_args, saved_args)


def test_unit_scale_returns_logits_unchanged():
    logits = torch.randn(2, 3, 5)
    assert scale_output_logits(logits, 1.0) is logits


def test_scale_multiplies_logits():
    logits = torch.randn(2, 3, 5)
    torch.testing.assert_close(scale_output_logits(logits, SCALE), logits * SCALE)
    # Granite divides by logits_scaling, which a scale of 1 / logits_scaling matches.
    torch.testing.assert_close(scale_output_logits(logits, 1 / 16), logits / 16)


@pytest.mark.parametrize("parameterization", ["sp", "mup"])
def test_scale_stays_out_of_output_multiplier(parameterization):
    # output_multiplier scales the output layer's input, which would leave an
    # output-layer bias unscaled, so the logit scale must not be folded into it.
    default = _make_neox_args(parameterization=parameterization)
    scaled = _make_neox_args(
        parameterization=parameterization, output_logit_scale=SCALE
    )
    assert output_multiplier(scaled) == output_multiplier(default)


@pytest.mark.parametrize("scale", [0.0625, float("nan"), float("inf"), -float("inf")])
def test_hf_export_refuses_scaled_logits(tmp_path, scale):
    pytest.importorskip("transformers")
    from tools.ckpts import convert_neox_to_hf

    config = {"norm": "layernorm", "output-logit-scale": scale}
    with pytest.raises(NotImplementedError, match="config sets output_logit_scale"):
        convert_neox_to_hf.convert(
            str(tmp_path / "ckpt"), config, str(tmp_path / "hf"), sequential=False
        )


@pytest.mark.parametrize("architecture", ["neox", "llama", "mistral"])
@pytest.mark.parametrize("scale", [0.25, float("nan"), float("inf"), -float("inf")])
def test_hf_export_checks_checkpoint_scale(tmp_path, architecture, scale):
    pytest.importorskip("transformers")
    from tools.ckpts import convert_neox_to_hf

    config = _config(
        norm="layernorm" if architecture == "neox" else "rmsnorm",
        use_bias_in_attn_linear="none",
        tokenizer_type="CharLevelTokenizer",
        model_parallel_size=2,
        output_logit_scale=1.0,
    )
    # An explicit unit scale in the YAML or the first shard cannot override the second shard.
    torch.save(
        {"args": {"output_logit_scale": 1.0}}, tmp_path / "mp_rank_00_model_states.pt"
    )
    torch.save(
        {"args": {"output_logit_scale": scale}},
        tmp_path / "mp_rank_01_model_states.pt",
        _use_new_zipfile_serialization=False,
    )
    with pytest.raises(
        NotImplementedError, match="mp_rank_01.*sets output_logit_scale"
    ):
        convert_neox_to_hf.convert(
            tmp_path, config, tmp_path / "hf", architecture=architecture
        )


def _readout(
    topology, tp, no_weight_tying, parameterization, output_logit_scale, bias=False
):
    """Returns this rank's final hidden states x, output weight and bias shards W and b,
    and logits shard. With bias=True, the untied output layer gets a random bias."""
    from megatron import mpu
    from megatron.model import GPT2ModelPipe

    config = _config(
        global_num_gpus=tp,
        model_parallel_size=tp,
        pipe_parallel_size=0,
        num_layers=2,
        seq_length=16,
        max_position_embeddings=16,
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
        parameterization=parameterization,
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
    layers = model.sequential
    vocab_shard = args.padded_vocab_size // tp
    bias_shard = torch.zeros(vocab_shard)
    if no_weight_tying:
        weight = layers[-1].final_linear.weight
        if bias:
            full_bias = torch.randn(
                args.padded_vocab_size, generator=torch.Generator().manual_seed(2)
            )
            bias_shard = full_bias.chunk(tp)[mpu.get_model_parallel_rank()].clone()
            layers[-1].final_linear.bias = torch.nn.Parameter(bias_shard)
    else:
        assert not bias, "the tied output layer has no bias"
        weight = layers[0].word_embeddings.weight
    with torch.no_grad():
        x = layers[:-1](inputs)
        logits = model(inputs)
    assert logits.shape[-1] == vocab_shard
    return x, weight.detach(), bias_shard, logits


def _check_readout(rank, tp, port, no_weight_tying):
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron import mpu

    torch.set_num_threads(1)
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(tp),
    )
    deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=tp, num_dp=1)
    mpu.initialize_model_parallel(tp, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)

    biases = (False, True) if no_weight_tying else (False,)
    for parameterization, multiplier in (("sp", 1.0), ("mup", _mup_multiplier())):
        for bias in biases:
            x, weight, b, unscaled = _readout(
                topology, tp, no_weight_tying, parameterization, 1.0, bias
            )
            # The mup multiplier scales the output layer's input, before the bias.
            readout = multiplier * x @ weight.T + b
            torch.testing.assert_close(unscaled, readout)

            scaled_x, scaled_weight, scaled_b, scaled = _readout(
                topology, tp, no_weight_tying, parameterization, SCALE, bias
            )
            assert torch.equal(scaled_x, x) and torch.equal(scaled_weight, weight)
            assert torch.equal(scaled_b, b)
            # The logit scale applies to the whole result, bias included, as in HF.
            torch.testing.assert_close(scaled, SCALE * readout)
            torch.testing.assert_close(scaled, SCALE * unscaled)


@pytest.mark.parametrize(
    "no_weight_tying", [True, False], ids=["untied_output_layer", "tied_embeddings"]
)
@pytest.mark.parametrize("tp", [1, 2], ids=["tp1", "tp2"])
def test_logits_equal_scaled_readout(tp, no_weight_tying):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    deadline = monotonic() + _TP_TEST_TIMEOUT_SECONDS
    context = mp.spawn(
        _check_readout, args=(tp, port, no_weight_tying), nprocs=tp, join=False
    )
    try:
        while not context.join(timeout=max(0, deadline - monotonic())):
            if monotonic() >= deadline:
                pytest.fail(f"timed out after {_TP_TEST_TIMEOUT_SECONDS}s")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.kill()
        for process in context.processes:
            process.join(timeout=5)
