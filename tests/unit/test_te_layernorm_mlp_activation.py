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

import typing
from pathlib import Path

import pytest

from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import (
    TE_LAYERNORM_MLP_ACTIVATIONS,
    _validate_te_layernorm_mlp_activation,
)

ACTIVATIONS = typing.get_args(NeoXArgs.__dataclass_fields__["activation"].type)
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_te_activations_are_neox_activations():
    assert set(TE_LAYERNORM_MLP_ACTIVATIONS) <= set(ACTIVATIONS)


@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_te_layernorm_mlp_only_takes_identical_activations(activation):
    _validate_te_layernorm_mlp_activation(activation, te_layernorm_mlp=False)
    if activation in TE_LAYERNORM_MLP_ACTIVATIONS:
        _validate_te_layernorm_mlp_activation(activation, te_layernorm_mlp=True)
    else:
        with pytest.raises(ValueError, match=f"activation='{activation}'") as error:
            _validate_te_layernorm_mlp_activation(activation, te_layernorm_mlp=True)
        assert "te_layernorm_mlp=False" in str(error.value)


@pytest.mark.parametrize(
    "activation, alternative", [("gelu", "gelu_tanh"), ("geglu", "geglu_tanh")]
)
def test_te_layernorm_mlp_rejects_exact_gelu(activation, alternative):
    with pytest.raises(ValueError, match="tanh approximation") as error:
        _validate_te_layernorm_mlp_activation(activation, te_layernorm_mlp=True)
    assert f"activation='{alternative}'" in str(error.value)
    _validate_te_layernorm_mlp_activation(alternative, te_layernorm_mlp=True)


@pytest.mark.parametrize(
    "activation, valid", [("gelu", False), ("gelu_tanh", True), ("swiglu", True)]
)
def test_neox_args_validate_te_layernorm_mlp_activation(activation, valid):
    kwargs = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        num_layers=1,
        hidden_size=8,
        num_attention_heads=2,
        max_position_embeddings=4,
        te_layernorm_mlp=True,
        activation=activation,
    )
    if valid:
        NeoXArgs(**kwargs)
    else:
        with pytest.raises(ValueError, match="te_layernorm_mlp=True"):
            NeoXArgs(**kwargs)


def test_transformer_engine_example_config_is_valid():
    path = REPO_ROOT / "configs" / "1-3B-transformer-engine.yml"
    neox_args = NeoXArgs.from_ymls([str(path)], overwrite_values={"global_num_gpus": 1})
    assert neox_args.te_layernorm_mlp
    assert neox_args.activation in TE_LAYERNORM_MLP_ACTIVATIONS
