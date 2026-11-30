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

import pytest
import torch

from megatron.model.norms import RMSNorm, get_norm
from megatron.neox_arguments import NeoXArgs
from megatron.neox_arguments.arguments import _validate_rmsnorm_num_groups
from tools.ckpts import convert_neox_to_hf

pytestmark = pytest.mark.cpu

EPS = 1.0e-6


def k2_horizon_rmsnorm(x, weight, n_groups, eps):
    """K2HorizonRMSNorm.forward from LLM360's modeling_k2_horizon.py."""
    input_dtype = x.dtype
    x = x.float()
    x = x.reshape(*x.shape[:-1], n_groups, -1)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    x = x.reshape(*x.shape[:-2], -1)
    return (weight * x).to(input_dtype)


def make_norm(hidden_size, num_groups, dtype, seed=0):
    generator = torch.Generator().manual_seed(seed)
    norm = RMSNorm(hidden_size, eps=EPS, num_groups=num_groups)
    with torch.no_grad():
        norm.scale.copy_(1 + 0.1 * torch.randn(hidden_size, generator=generator))
    x = torch.randn(5, 2, hidden_size, generator=generator)
    return norm.to(dtype), x.to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_single_group_matches_ungrouped_rmsnorm(dtype):
    norm, x = make_norm(64, num_groups=1, dtype=dtype)
    with torch.no_grad():
        out = norm(x)
        xf = x.float()
        expected = norm.scale * (
            xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)
        )
    assert out.dtype == dtype
    assert torch.equal(out, expected.to(dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    ("hidden_size", "num_groups"),
    [(2560, 2), (4096, 4), (5120, 4)],  # K2-Horizon 3.7B, 7B, 32B
)
def test_grouped_rmsnorm_matches_k2_horizon(hidden_size, num_groups, dtype):
    norm, x = make_norm(hidden_size, num_groups, dtype)
    with torch.no_grad():
        out = norm(x)
        expected = k2_horizon_rmsnorm(x, norm.scale, num_groups, EPS)
    assert out.dtype == dtype
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_grouped_rmsnorm_normalizes_each_group_separately():
    norm = RMSNorm(8, eps=0.0, num_groups=2)
    x = torch.tensor([1.0, -1.0, 1.0, -1.0, 10.0, 10.0, -10.0, 10.0])
    with torch.no_grad():
        out = norm(x)
    # Both groups have unit RMS, so the second group's 10x larger values don't
    # shrink the first group, as they would in ungrouped RMSNorm.
    torch.testing.assert_close(out, x.sign())
    assert not torch.allclose(RMSNorm(8, eps=0.0)(x), x.sign())


def test_grouped_rmsnorm_gradients_match_k2_horizon():
    norm, x = make_norm(64, num_groups=4, dtype=torch.float32)
    x.requires_grad_(True)
    norm(x).square().sum().backward()
    grads = x.grad, norm.scale.grad

    x_ref = x.detach().clone().requires_grad_(True)
    weight = norm.scale.detach().clone().requires_grad_(True)
    k2_horizon_rmsnorm(x_ref, weight, 4, EPS).square().sum().backward()
    torch.testing.assert_close(grads, (x_ref.grad, weight.grad), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dim", "num_groups"), [(64, 0), (64, 3), (2560, 3), (4096, 3)]
)
def test_rmsnorm_rejects_invalid_num_groups(dim, num_groups):
    with pytest.raises(ValueError, match="divisible by num_groups"):
        RMSNorm(dim, num_groups=num_groups)


def norm_args(**overrides):
    args = dict(
        norm="rmsnorm",
        rms_norm_epsilon=EPS,
        rmsnorm_fusion=False,
        rmsnorm_num_groups=4,
    )
    args.update(overrides)
    return SimpleNamespace(**args)


def test_get_norm_groups_only_when_asked():
    args = norm_args()

    norm_class, eps = get_norm(args, grouped=True)
    norm = norm_class(64, eps=eps)
    assert isinstance(norm, RMSNorm)
    assert norm.num_groups == 4
    assert norm.eps == EPS

    # gMLP, Mamba and Q/K norms call get_norm without `grouped`.
    assert get_norm(args)[0] is RMSNorm
    assert get_norm(args, norm_type="rmsnorm")[0] is RMSNorm


def test_get_norm_single_group_returns_plain_rmsnorm():
    assert get_norm(norm_args(rmsnorm_num_groups=1), grouped=True)[0] is RMSNorm


def validate(**overrides):
    args = dict(
        rmsnorm_num_groups=4,
        norm="rmsnorm",
        rmsnorm_fusion=False,
        te_layernorm_mlp=False,
        hidden_size=4096,
    )
    args.update(overrides)
    _validate_rmsnorm_num_groups(**args)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"rmsnorm_num_groups": 2, "hidden_size": 2560},
        {"rmsnorm_num_groups": 4, "hidden_size": 5120},
        # The default is valid with any norm and kernel.
        {"rmsnorm_num_groups": 1, "norm": "layernorm", "hidden_size": 4095},
        {"rmsnorm_num_groups": 1, "rmsnorm_fusion": True},
        {"rmsnorm_num_groups": 1, "norm": "te_rmsnorm", "te_layernorm_mlp": True},
    ],
)
def test_validation_accepts_supported_configurations(overrides):
    validate(**overrides)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"rmsnorm_num_groups": 0}, "at least 1"),
        ({"hidden_size": 4094}, "divisible by `rmsnorm_num_groups`"),
        ({"norm": "layernorm"}, "requires `norm='rmsnorm'`"),
        ({"norm": "te_rmsnorm"}, "requires `norm='rmsnorm'`"),
        ({"rmsnorm_fusion": True}, "rmsnorm_fusion"),
        ({"te_layernorm_mlp": True}, "te_layernorm_mlp"),
    ],
)
def test_validation_rejects_unsupported_configurations(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate(**overrides)


def test_neox_args_rejects_indivisible_hidden_size():
    with pytest.raises(ValueError, match="divisible by `rmsnorm_num_groups`"):
        NeoXArgs(
            global_num_gpus=1,
            train_micro_batch_size_per_gpu=1,
            num_layers=2,
            hidden_size=2560,
            num_attention_heads=20,
            max_position_embeddings=16,
            norm="rmsnorm",
            rmsnorm_num_groups=3,
        )


@pytest.mark.parametrize("architecture", ["llama", "mistral"])
def test_hf_export_rejects_grouped_rmsnorm(tmp_path, architecture):
    config = {
        "num-layers": 1,
        "hidden-size": 64,
        "num-attention-heads": 4,
        "norm": "rmsnorm",
        "rmsnorm-num-groups": 2,
    }
    with pytest.raises(ValueError, match="rmsnorm_num_groups=2"):
        convert_neox_to_hf.convert(
            str(tmp_path / "ckpt"),
            config,
            str(tmp_path / "hf"),
            architecture=architecture,
        )


def _build_model_and_collect_norms():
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

    tokens = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(0))
    mask = torch.ones(1, 1, 16, 16).tril() < 0.5
    logits = model((tokens, torch.arange(16).expand(2, -1), mask))
    assert torch.isfinite(logits).all()

    return {
        name: module.num_groups
        for name, module in model.named_modules()
        if isinstance(module, RMSNorm)
    }


def test_model_groups_only_layer_and_final_norms():
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context) as pool:
        norms = pool.submit(_build_model_and_collect_norms).result()

    grouped = sorted(name for name, groups in norms.items() if groups == 4)
    ungrouped = sorted(name for name, groups in norms.items() if groups == 1)
    assert len(grouped) + len(ungrouped) == len(norms)

    # 2 layers x (input + post-attention) + final norm.
    assert len(grouped) == 5
    assert sum(name.endswith(".input_layernorm") for name in grouped) == 2
    assert sum(name.endswith(".post_attention_layernorm") for name in grouped) == 2
    assert sum(name.endswith(".norm") for name in grouped) == 1

    # Q/K norms stay ungrouped (shared across Q and K, one per layer).
    assert len(ungrouped) == 2
    assert all(name.endswith(".q_layernorm") for name in ungrouped)
