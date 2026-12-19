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

from megatron.model.norms import RMSNorm
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_hf, convert_neox_to_mamba_ssm

pytestmark = pytest.mark.cpu


def k2_horizon_rmsnorm(x, weight, n_groups, eps):
    """K2HorizonRMSNorm.forward from LLM360's modeling_k2_horizon.py."""
    input_dtype = x.dtype
    x = x.float()
    x = x.reshape(*x.shape[:-1], n_groups, -1)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    x = x.reshape(*x.shape[:-2], -1)
    return (weight * x).to(input_dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("hidden_size", "num_groups"),
    [(1536, 1), (2560, 2), (4096, 4)],  # K2-Horizon 0.9B, 3.7B, 7B
)
def test_rmsnorm_matches_k2_horizon(hidden_size, num_groups, dtype):
    norm = RMSNorm(hidden_size, eps=1e-6, num_groups=num_groups)
    with torch.no_grad():
        norm.scale.normal_(1.0, 0.1)
    norm = norm.to(dtype)
    x = torch.randn(5, 2, hidden_size).to(dtype)

    with torch.no_grad():
        expected = k2_horizon_rmsnorm(x, norm.scale, num_groups, 1e-6)
        torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"rmsnorm_num_groups": 0}, "at least 1"),
        ({"rmsnorm_num_groups": 3}, "divisible by `rmsnorm_num_groups`"),
        ({"norm": "layernorm"}, "requires `norm='rmsnorm'`"),
        ({"rmsnorm_fusion": True}, "rmsnorm_fusion"),
        ({"te_layernorm_mlp": True}, "te_layernorm_mlp"),
    ],
)
def test_invalid_grouped_rmsnorm_config_raises(overrides, message):
    args = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        num_layers=2,
        hidden_size=2560,
        num_attention_heads=20,
        max_position_embeddings=16,
        norm="rmsnorm",
        rmsnorm_num_groups=2,
    )
    args.update(overrides)
    with pytest.raises(ValueError, match=message):
        NeoXArgs(**args)


def test_hf_export_rejects_grouped_rmsnorm(tmp_path):
    config = {
        "num-layers": 1,
        "hidden-size": 64,
        "num-attention-heads": 4,
        "norm": "rmsnorm",
        "rmsnorm-num-groups": 2,
    }
    with pytest.raises(ValueError, match="rmsnorm_num_groups=2"):
        convert_neox_to_hf.convert(
            str(tmp_path / "ckpt"), config, str(tmp_path / "hf"), architecture="llama"
        )


@pytest.mark.parametrize("key", ["rmsnorm-num-groups", "rmsnorm_num_groups"])
def test_mamba_export_rejects_grouped_config(tmp_path, key):
    config = tmp_path / "config.yml"
    config.write_text(f"norm: rmsnorm\n{key}: 4\n")
    target = tmp_path / "mamba"
    with pytest.raises(ValueError, match="rmsnorm_num_groups=4.*mamba_ssm"):
        convert_neox_to_mamba_ssm.main(
            [
                "--config_file",
                str(config),
                "--input_dir",
                str(tmp_path),
                "--output_dir",
                str(target),
            ]
        )
    assert not target.exists()


@pytest.mark.parametrize("sequential", [True, False], ids=["sequential", "pipeline"])
@pytest.mark.parametrize("yaml_groups", [None, 1], ids=["omitted", "explicit-one"])
@pytest.mark.parametrize(
    ("convert", "options"),
    [
        pytest.param(convert_neox_to_mamba_ssm.convert, {}, id="mamba"),
        pytest.param(convert_neox_to_hf.convert, {"architecture": "llama"}, id="llama"),
        pytest.param(
            convert_neox_to_hf.convert, {"architecture": "mistral"}, id="mistral"
        ),
    ],
)
def test_export_checks_saved_group_count(
    tmp_path, sequential, yaml_groups, convert, options
):
    torch.save(
        {"args": {"rmsnorm_num_groups": 4}}, tmp_path / "mp_rank_00_model_states.pt"
    )
    if not sequential:
        torch.save({}, tmp_path / "layer_00-model_00-model_states.pt")
    config = {
        "norm": "rmsnorm",
        "model-parallel-size": 1,
        "num-layers": 1,
        "hidden-size": 8,
        "num-attention-heads": 2,
        "max-position-embeddings": 16,
        "tokenizer-type": "CharLevelTokenizer",
        "use-bias-in-attn-linear": "none",
    }
    if yaml_groups is not None:
        config["rmsnorm-num-groups"] = yaml_groups
    with pytest.raises(ValueError, match="checkpoint specifies rmsnorm_num_groups=4"):
        convert(tmp_path, config, tmp_path / "export", sequential=sequential, **options)


def _build_model_and_collect_norm_groups():
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology

    from megatron import mpu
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
        norm="rmsnorm",
        rmsnorm_num_groups=4,
        use_qk_norm=True,
    )
    args = NeoXArgs.from_dict(config)
    args.build_tokenizer()
    model = GPT2ModelPipe(neox_args=args, topology=topology).to_sequential()

    tokens = torch.randint(0, 256, (2, 16))
    mask = torch.ones(1, 1, 16, 16).tril() < 0.5
    assert torch.isfinite(model((tokens, torch.arange(16).expand(2, -1), mask))).all()

    groups = {}
    for name, module in model.named_modules():
        if isinstance(module, RMSNorm):
            groups.setdefault(name.rsplit(".", 1)[-1], set()).add(module.num_groups)
    return groups


def test_model_groups_only_layer_and_final_norms():
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        groups = pool.submit(_build_model_and_collect_norm_groups).result()

    assert groups == {
        "input_layernorm": {4},
        "post_attention_layernorm": {4},
        "norm": {4},  # final norm
        "q_layernorm": {1},  # Q/K norm, shared between Q and K
    }
