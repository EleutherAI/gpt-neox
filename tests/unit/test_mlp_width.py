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

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from megatron import mpu
from megatron.model.activations import get_activation
from megatron.model.transformer import ParallelMLP
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.neox_args import (
    GATED_ACTIVATIONS,
    NeoXArgsModel,
    resolve_mlp_widths,
)

LLAMA2_7B_CONFIG = Path(__file__).resolve().parents[2] / "configs/llama2/7B.yml"
MODEL_KEYS = (
    "hidden_size",
    "num_attention_heads",
    "intermediate_size",
    "intermediate_size_mode",
    "mlp_multiple_of",
    "activation",
    "use_bias_in_mlp",
)


@pytest.fixture(autouse=True)
def single_rank(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)


def llama2_7b_config(version):
    """The shipped Llama 2 7B config, or its form before the migration."""
    config = yaml.safe_load(LLAMA2_7B_CONFIG.read_text())
    if version == "legacy":
        config["intermediate_size"] = 32768
        del config["intermediate_size_mode"]
    return config


def make_args(**overrides):
    values = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        max_position_embeddings=16,
    )
    values.update(overrides)
    return NeoXArgs(**values)


def build_mlp(args):
    return ParallelMLP(
        args,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        multiple_of=args.mlp_multiple_of,
    )


@pytest.mark.cpu
@pytest.mark.parametrize("version", ["legacy", "migrated"])
def test_llama2_7b_mlp_widths(version):
    config = llama2_7b_config(version)
    args = make_args(**{key: config[key] for key in MODEL_KEYS if key in config})
    with torch.device("meta"):
        mlp = build_mlp(args)

    assert tuple(mlp.linear1.weight.shape) == (22016, 4096)
    assert tuple(mlp.linear2.weight.shape) == (4096, 11008)


@pytest.mark.cpu
@pytest.mark.parametrize("version", ["legacy", "migrated"])
def test_llama2_7b_hf_export_intermediate_size(version):
    pytest.importorskip("transformers")
    from tools.ckpts import convert_neox_to_hf

    config = llama2_7b_config(version)
    config["tokenizer_type"] = "CharLevelTokenizer"
    hf_config = convert_neox_to_hf.create_config(config, architecture="llama")

    assert hf_config.intermediate_size == 11008


@pytest.mark.cpu
def test_neox_hf_export_uses_built_width():
    pytest.importorskip("transformers")
    from tools.ckpts import convert_neox_to_hf

    config = {
        "num-layers": 1,
        "hidden-size": 8,
        "expansion-factor": 3,
        "num-attention-heads": 2,
        "max-position-embeddings": 16,
        "model-parallel-size": 1,
        "tokenizer-type": "CharLevelTokenizer",
    }
    hf_config = convert_neox_to_hf.create_config(config, architecture="neox")

    assert hf_config.intermediate_size == 24


@pytest.mark.cpu
def test_legacy_mode_keeps_existing_shapes():
    # Checkpoints trained with legacy sizing must still load, so an explicit
    # width keeps being scaled down unless the config opts in to "exact"
    assert resolve_mlp_widths(4096, 11008, multiple_of=256, gated=True) == (7680, 3840)
    assert resolve_mlp_widths(6, None, gated=True) == (16, 8)
    assert resolve_mlp_widths(8, 24, gated=False) == (24, 24)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "intermediate_size, gated, expected",
    [(11008, True, (22016, 11008)), (12, False, (12, 12))],
)
def test_exact_mode_uses_explicit_width(intermediate_size, gated, expected):
    assert (
        resolve_mlp_widths(4096, intermediate_size, gated=gated, mode="exact")
        == expected
    )


@pytest.mark.cpu
@pytest.mark.parametrize(
    "hidden_size, branch_width",
    # Llama 7B, 13B and 65B derive their widths this way
    [(4096, 11008), (5120, 13824), (8192, 22016)],
)
def test_exact_mode_derives_gated_width_like_llama(hidden_size, branch_width):
    assert resolve_mlp_widths(
        hidden_size, None, multiple_of=256, gated=True, mode="exact"
    ) == (2 * branch_width, branch_width)


@pytest.mark.cpu
def test_exact_mode_rounds_derived_ungated_width():
    assert resolve_mlp_widths(
        6, None, expansion_factor=2.5, multiple_of=4, mode="exact"
    ) == (16, 16)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "kwargs, message",
    [
        (
            dict(intermediate_size=11000, multiple_of=256, mode="exact"),
            "multiple of mlp_multiple_of",
        ),
        # int(17 * 2 / 3) = 11 rounds to 12 outputs, but the down projection
        # gets 11 // 2 = 5 inputs
        (dict(intermediate_size=17, gated=True), "cannot run"),
        (dict(intermediate_size=16, expansion_factor=2), "not both"),
        (dict(intermediate_size=16, mode="branch"), "intermediate_size_mode"),
        (dict(intermediate_size=16, multiple_of=0), "at least 1"),
    ],
)
def test_resolve_mlp_widths_rejects_invalid_settings(kwargs, message):
    with pytest.raises(ValueError, match=message):
        resolve_mlp_widths(8, **kwargs)


@pytest.mark.cpu
def test_exact_mode_rejects_unaligned_intermediate_size():
    with pytest.raises(ValueError, match="multiple of mlp_multiple_of"):
        make_args(
            intermediate_size=20,
            intermediate_size_mode="exact",
            mlp_multiple_of=8,
            activation="swiglu",
        )


@pytest.mark.cpu
def test_invalid_intermediate_size_mode_is_rejected():
    with pytest.raises(ValueError):
        make_args(intermediate_size=16, intermediate_size_mode="branch")


@pytest.mark.cpu
def test_legacy_gated_mlp_warns_with_exact_equivalent(caplog):
    with caplog.at_level(logging.WARNING):
        make_args(intermediate_size=48, activation="swiglu")
    assert "intermediate_size: 16" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        make_args(
            intermediate_size=16, intermediate_size_mode="exact", activation="swiglu"
        )
    assert "intermediate_size_mode" not in caplog.text


@pytest.mark.cpu
def test_gated_activations_match_get_activation():
    for activation in NeoXArgsModel.__dataclass_fields__["activation"].type.__args__:
        args = SimpleNamespace(
            activation=activation, onnx_safe=False, bias_gelu_fusion=False
        )
        assert get_activation(args)[1] == (activation in GATED_ACTIVATIONS), activation


@pytest.mark.cpu
def test_exact_swiglu_mlp_matches_hf_llama_mlp():
    pytest.importorskip("transformers")
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaMLP

    args = make_args(
        intermediate_size=12,
        intermediate_size_mode="exact",
        activation="swiglu",
        use_bias_in_mlp=False,
    )
    mlp = build_mlp(args)
    hf_mlp = LlamaMLP(
        LlamaConfig(
            hidden_size=args.hidden_size,
            intermediate_size=args.intermediate_size,
            hidden_act="silu",
            mlp_bias=False,
        )
    )
    # The fused projection holds the up branch, then the gate branch
    up, gate = mlp.linear1.weight.detach().chunk(2)
    with torch.no_grad():
        hf_mlp.up_proj.weight.copy_(up)
        hf_mlp.gate_proj.weight.copy_(gate)
        hf_mlp.down_proj.weight.copy_(mlp.linear2.weight)

    x = torch.randn(3, 2, args.hidden_size)
    output, output_bias = mlp(x)
    assert output_bias is None
    torch.testing.assert_close(output, hf_mlp(x))
