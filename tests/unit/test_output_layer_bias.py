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

"""Tests for use_bias_in_output_layer, the optional LM head bias (Phi-1, Phi-1.5, Phi-2)."""

import multiprocessing
import os
import runpy
import socket
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron import mpu
from megatron.model.parameterization import get_param_groups, output_multiplier
from megatron.model.transformer import ParallelLinear
from megatron.neox_arguments import NeoXArgs

HIDDEN = 8
VOCAB = 32


def make_args(**overrides):
    config = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=HIDDEN,
        num_attention_heads=2,
        max_position_embeddings=4,
        padded_vocab_size=VOCAB,
        no_weight_tying=True,
    )
    config.update(overrides)
    return NeoXArgs(**config)


def make_output_layer(monkeypatch, args, tp_size=1, tp_rank=0):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", tp_size)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", tp_rank)
    # Every rank builds the same full weight on CPU and keeps its own vocab slice
    torch.manual_seed(0)
    return ParallelLinear(args, parallel_output=True, init_method=torch.nn.init.normal_)


@pytest.mark.cpu
def test_output_layer_bias_is_added_to_logits(monkeypatch):
    layer = make_output_layer(monkeypatch, make_args(use_bias_in_output_layer=True))
    linear = layer.final_linear
    assert linear.bias.shape == (VOCAB,)
    assert not linear.bias.any()
    assert linear.bias.model_parallel and linear.bias.partition_dim == 0

    with torch.no_grad():
        linear.bias.normal_()
    x = torch.randn(2, 3, HIDDEN)
    logits, output_bias = layer(x)
    assert output_bias is None
    torch.testing.assert_close(logits, x @ linear.weight.T + linear.bias)


@pytest.mark.cpu
def test_output_layer_has_no_bias_by_default(monkeypatch):
    layer = make_output_layer(monkeypatch, make_args())
    assert layer.final_linear.bias is None
    assert list(layer.state_dict()) == ["final_linear.weight"]


@pytest.mark.cpu
def test_tensor_parallel_output_layer_bias_matches_one_rank(monkeypatch):
    args = make_args(use_bias_in_output_layer=True)
    full = make_output_layer(monkeypatch, args)
    with torch.no_grad():
        full.final_linear.bias.normal_()
    x = torch.randn(2, 3, HIDDEN)
    grad = torch.randn(2, 3, VOCAB)
    logits, _ = full(x)
    logits.backward(grad)

    shard_logits = []
    for rank in range(2):
        shard = make_output_layer(monkeypatch, args, tp_size=2, tp_rank=rank)
        linear = shard.final_linear
        assert linear.bias.shape == (VOCAB // 2,)
        torch.testing.assert_close(
            linear.weight, full.final_linear.weight.chunk(2)[rank]
        )
        with torch.no_grad():
            linear.bias.copy_(full.final_linear.bias.chunk(2)[rank])
        out, _ = shard(x)
        out.backward(grad.chunk(2, dim=-1)[rank])
        torch.testing.assert_close(
            linear.bias.grad, full.final_linear.bias.grad.chunk(2)[rank]
        )
        shard_logits.append(out.detach())
    torch.testing.assert_close(torch.cat(shard_logits, dim=-1), logits.detach())


@pytest.mark.cpu
def test_output_layer_bias_requires_untied_embeddings():
    with pytest.raises(ValueError, match="requires no_weight_tying=True"):
        make_args(use_bias_in_output_layer=True, no_weight_tying=False)


@pytest.mark.cpu
@pytest.mark.parametrize("parameterization", ["mup", "completep"])
def test_output_layer_bias_is_not_scaled_with_width(monkeypatch, parameterization):
    args = make_args(
        use_bias_in_output_layer=True,
        parameterization=parameterization,
        mup_base_hidden_size=HIDDEN // 2,
        mup_base_num_layers=1,
        optimizer={"type": "adam", "params": {"lr": 1e-3}},
    )
    layer = make_output_layer(monkeypatch, args)
    linear = layer.final_linear
    multiplier = output_multiplier(args)
    assert multiplier != 1.0

    with torch.no_grad():
        linear.bias.normal_()
    x = torch.randn(2, 3, HIDDEN)
    logits, _ = layer(x)
    torch.testing.assert_close(logits, (x * multiplier) @ linear.weight.T + linear.bias)

    (group,) = [
        g
        for g in get_param_groups(layer, args)
        if any(p is linear.bias for p in g["params"])
    ]
    assert group["lr_scale"] == 1.0


def _sequential_state_dicts():
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron.model import GPT2ModelPipe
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

    shapes = []
    for use_bias in (False, True):
        config = deepcopy(BASE_CONFIG)
        config.update(
            global_num_gpus=1,
            use_cpu_initialization=True,
            precision="fp32",
            tokenizer_type="CharLevelTokenizer",
            attention_config=[[["global"], "all"]],
            checkpoint_activations=False,
            partition_activations=False,
            use_bias_in_output_layer=use_bias,
        )
        args = NeoXArgs.from_dict(config)
        args.build_tokenizer()
        model = GPT2ModelPipe(neox_args=args, topology=topology).to_sequential()
        shapes.append(
            (
                args.num_layers,
                args.padded_vocab_size,
                {k: tuple(v.shape) for k, v in model.state_dict().items()},
            )
        )
    return shapes


@pytest.mark.cpu
def test_output_layer_bias_in_model_state_dict():
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        without_bias, with_bias = pool.submit(_sequential_state_dicts).result()

    num_layers, vocab, keys = with_bias
    # The converters address the LM head as sequential.{num_layers + 4}
    bias_key = f"sequential.{num_layers + 4}.final_linear.bias"
    assert keys.pop(bias_key) == (vocab,)
    assert keys == without_bias[2]


@pytest.mark.cpu
def test_hf_export_rejects_output_layer_bias():
    from tools.ckpts import convert_neox_to_hf

    config = {
        "num-layers": 1,
        "hidden-size": HIDDEN,
        "num-attention-heads": 2,
        "max-position-embeddings": 16,
        "model-parallel-size": 1,
        "tokenizer-type": "CharLevelTokenizer",
        "no-weight-tying": True,
        "use_bias_in_output_layer": True,
    }
    for architecture in ("neox", "llama"):
        with pytest.raises(NotImplementedError, match="LM head has no bias"):
            convert_neox_to_hf.create_config(config, architecture=architecture)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "biased,shard_size",
    [(False, "1MB"), (True, "1kB")],
    ids=["biasless-single-file", "biased-sharded"],
)
def test_sequential_import_checks_saved_head_bias(
    tmp_path, monkeypatch, biased, shard_size
):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    from tools.ckpts import convert_hf_to_sequential

    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            vocab_size=VOCAB,
            hidden_size=HIDDEN,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
        )
    )
    # An unrelated unused tensor must not prevent a biasless conversion.
    model.register_buffer("unused_buffer", torch.zeros(1))
    if biased:
        model.embed_out.bias = torch.nn.Parameter(torch.ones(VOCAB))
    model.save_pretrained(tmp_path / "EleutherAI" / "tiny", max_shard_size=shard_size)

    # Supply the empty single-rank checkpoint normally created by DeepSpeed.
    def save_template(neox_args, **kwargs):
        checkpoint = Path(neox_args.save) / "global_step0"
        checkpoint.mkdir(parents=True)
        torch.save({"module": {}}, checkpoint / "mp_rank_00_model_states.pt")

    monkeypatch.setattr(NeoXArgs, "from_ymls", Mock())
    monkeypatch.setattr("megatron.initialize.initialize_megatron", Mock())
    monkeypatch.setattr("megatron.training.get_model", Mock())
    monkeypatch.setattr(
        "megatron.training.get_optimizer", Mock(return_value=(None, []))
    )
    monkeypatch.setattr("megatron.training.get_learning_rate_scheduler", Mock())
    monkeypatch.setattr("deepspeed.initialize", Mock(return_value=(None,) * 4))
    monkeypatch.setattr("megatron.checkpointing.save_checkpoint", save_template)
    monkeypatch.setattr("megatron.checkpointing.load_checkpoint", Mock())
    monkeypatch.setattr(torch.distributed, "barrier", Mock())
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "1")
    monkeypatch.setenv("OMPI_COMM_WORLD_RANK", "0")
    monkeypatch.chdir(tmp_path)
    script = convert_hf_to_sequential.__file__
    output = tmp_path / "output" / "global_step0"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            script,
            "--hf-model-name",
            "tiny",
            "--cache-dir",
            str(tmp_path / "cache"),
            "--ckpt-tmp-dir",
            str(tmp_path / "template"),
            "--output-dir",
            str(output),
        ],
    )

    if biased:
        with pytest.raises(ValueError, match=r"embed_out\.bias"):
            runpy.run_path(script, run_name="__main__")
        assert not output.exists()
    else:
        runpy.run_path(script, run_name="__main__")
        shard = torch.load(output / "mp_rank_00_model_states.pt")["module"]
        torch.testing.assert_close(
            shard["sequential.5.final_linear.weight"], model.embed_out.weight.half()
        )


@pytest.mark.cpu
def test_mamba_export_rejects_output_layer_bias():
    from tools.ckpts.convert_neox_to_mamba_ssm import create_config

    with pytest.raises(NotImplementedError, match="LM head has no bias"):
        create_config({"use-bias-in-output-layer": True})


@pytest.mark.cpu
def test_llama_import_splits_lm_head_bias():
    from tools.ckpts.convert_hf_llama_to_neox import convert_model

    hf_config = SimpleNamespace(
        num_hidden_layers=0,
        num_attention_heads=2,
        num_key_value_heads=2,
        hidden_size=4,
        tie_word_embeddings=False,
    )
    state_dict = {
        "model.embed_tokens.weight": torch.randn(VOCAB, 4),
        "model.norm.weight": torch.randn(4),
        "lm_head.weight": torch.randn(VOCAB, 4),
        "lm_head.bias": torch.randn(VOCAB),
    }
    shards = convert_model(state_dict, hf_config, tp_ranks=2)
    for rank, shard in enumerate(shards):
        torch.testing.assert_close(
            shard["sequential.4.final_linear.bias"],
            state_dict["lm_head.bias"].chunk(2)[rank],
        )

    del state_dict["lm_head.bias"]
    shards = convert_model(state_dict, hf_config, tp_ranks=2)
    assert all("sequential.4.final_linear.bias" not in shard for shard in shards)


@pytest.mark.cpu
def test_llama_import_rejects_tied_lm_head_bias():
    from transformers import LlamaConfig, LlamaForCausalLM
    from tools.ckpts.convert_hf_llama_to_neox import convert_model

    config = LlamaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_hidden_layers=0,
        num_attention_heads=2,
        tie_word_embeddings=True,
    )
    state = LlamaForCausalLM(config).state_dict()
    shards = convert_model(state, config, tp_ranks=2)
    assert all("sequential.4.final_linear.weight" not in shard for shard in shards)
    with pytest.raises(ValueError, match="requires no_weight_tying=True"):
        convert_model(state, config, tp_ranks=2, unexpected_keys=["lm_head.bias"])
    state["lm_head.bias"] = torch.zeros(VOCAB)
    with pytest.raises(ValueError, match="requires no_weight_tying=True"):
        convert_model(state, config, tp_ranks=2)


@pytest.mark.cpu
def test_sequential_import_pads_and_splits_lm_head_bias():
    from tools.ckpts.convert_hf_to_sequential import shard_pp, shard_sequential_mp

    # 50 rows over 2 ranks is padded to 128 rows per rank, as for the weight
    vocab = 50
    sequential = {
        "sequential.0.word_embeddings.weight": torch.randn(vocab, 4),
        "sequential.3.norm.weight": torch.randn(4),
        "sequential.3.norm.bias": torch.randn(4),
        "sequential.4.final_linear.weight": torch.randn(vocab, 4),
        "sequential.4.final_linear.bias": torch.randn(vocab).half(),
    }
    ranks = shard_sequential_mp(num_mp_ranks=2, sequential=sequential)
    bias = sequential["sequential.4.final_linear.bias"]
    padded = torch.cat([bias, bias.new_zeros(2 * 128 - vocab)])
    for rank, shard in ranks.items():
        weight, shard_bias = (
            shard["sequential.4.final_linear.weight"],
            shard["sequential.4.final_linear.bias"],
        )
        assert shard_bias.shape == (weight.shape[0],) == (128,)
        assert shard_bias.dtype == torch.float16
        torch.testing.assert_close(shard_bias, padded[128 * rank : 128 * (rank + 1)])

    layers = shard_pp(sequential=ranks[0], mp_rank=0, num_layers=0)
    assert set(layers["layer_04-model_00-model_states.pt"]) == {
        "final_linear.weight",
        "final_linear.bias",
    }
