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

import pytest
import torch

from megatron.model.norms import RMSNorm
from megatron.neox_arguments import NeoXArgs
from tools.ckpts import convert_neox_to_hf, convert_neox_to_mamba_ssm

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize(("groups", "dtype"), [(1, torch.float32), (4, torch.bfloat16)])
def test_rmsnorm_matches_per_group_reference(groups, dtype):
    norm = RMSNorm(32, eps=1e-6, num_groups=groups).to(dtype)
    with torch.no_grad():
        norm.scale.copy_(torch.linspace(0.5, 1.5, 32))
    x = torch.randn(3, 2, 32, dtype=dtype, requires_grad=True)
    # Apply the K2-Horizon RMSNorm formula independently to each contiguous group.
    chunks = x.float().chunk(groups, dim=-1)
    normalized = [
        g * torch.rsqrt(g.square().mean(-1, keepdim=True) + norm.eps) for g in chunks
    ]
    expected = (torch.cat(normalized, dim=-1) * norm.scale).to(dtype)
    actual = norm(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (x, norm.scale)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs),
        torch.autograd.grad(expected.sum(), inputs),
    )


def _grouped_args(**overrides):
    config = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        num_layers=1,
        hidden_size=32,
        num_attention_heads=4,
        seq_length=8,
        max_position_embeddings=8,
        tokenizer_type="CharLevelTokenizer",
        use_cpu_initialization=True,
        norm="rmsnorm",
        rmsnorm_num_groups=4,
    )
    return NeoXArgs(**{**config, **overrides})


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
    with pytest.raises(ValueError, match=message):
        _grouped_args(**overrides)


def _check_model_norms(rank, store_url):
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology

    from megatron import mpu
    from megatron.model import GPT2ModelPipe

    os.environ["LOCAL_RANK"] = str(rank)
    deepspeed.init_distributed(
        dist_backend="gloo",
        init_method=store_url,
        rank=rank,
        world_size=1,
        auto_mpi_discovery=False,
    )
    topology = PipeModelDataParallelTopology(num_pp=1, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)

    args = _grouped_args(use_qk_norm=True, use_v_norm=True)
    args.build_tokenizer()
    model = GPT2ModelPipe(neox_args=args, topology=topology).to_sequential()
    groups = {
        name.rsplit(".", 1)[-1]: module.num_groups
        for name, module in model.named_modules()
        if isinstance(module, RMSNorm)
    }
    assert groups == {
        "input_layernorm": 4,
        "post_attention_layernorm": 4,
        "norm": 4,  # final norm
        "q_layernorm": 1,  # shared between Q and K
        "v_layernorm": 1,
    }
    tokens = torch.arange(args.seq_length).unsqueeze(0)
    mask = torch.ones(1, 1, args.seq_length, args.seq_length, dtype=torch.bool).triu(1)
    assert torch.isfinite(model((tokens, tokens, mask))).all()


def test_model_groups_only_layer_and_final_norms(tmp_path):
    store_url = (tmp_path / "store").as_uri()
    torch.multiprocessing.spawn(_check_model_norms, args=(store_url,), nprocs=1)


def test_mamba_export_rejects_grouped_config(tmp_path):
    config = {"norm": "rmsnorm", "rmsnorm-num-groups": 4}
    with pytest.raises(
        ValueError, match="configuration specifies rmsnorm_num_groups=4"
    ):
        convert_neox_to_mamba_ssm.convert(tmp_path, config, tmp_path / "export")


def test_hf_export_checks_saved_group_count(tmp_path):
    # Pipeline weights and saved config live in separate files. The YAML omits the count.
    torch.save({}, tmp_path / "layer_00-model_00-model_states.pt")
    torch.save(
        {"args": {"rmsnorm_num_groups": 4}}, tmp_path / "mp_rank_00_model_states.pt"
    )
    config = {
        "norm": "rmsnorm",
        "model-parallel-size": 1,
        "num-layers": 1,
        "hidden-size": 8,
        "num-attention-heads": 2,
        "max-position-embeddings": 16,
        "tokenizer-type": "CharLevelTokenizer",
    }
    with pytest.raises(ValueError, match="checkpoint specifies rmsnorm_num_groups=4"):
        convert_neox_to_hf.convert(
            tmp_path,
            config,
            tmp_path / "export",
            sequential=False,
            architecture="llama",
        )
