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


"""Regression tests for attention widths independent of the residual stream."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron import logging as megatron_logging, mpu
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.model.gpt2_model import (
    GPT2ModelPipe,
    PipelineModule,
    gpt2_attention_mask_func,
)
from megatron.model.transformer import ParallelSelfAttention
from megatron.mpu import layers as mpu_layers
from megatron.neox_arguments import NeoXArgs
from tests.common import BASE_CONFIG


def attention_args(*, model_parallel_size=1, **overrides):
    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=model_parallel_size,
        model_parallel_size=model_parallel_size,
        hidden_size=16,
        num_attention_heads=4,
        pos_emb="none",
        precision="fp32",
        seq_length=8,
        max_position_embeddings=8,
        use_cpu_initialization=True,
    )
    config.update(overrides)
    return NeoXArgs.from_dict(config)


@contextmanager
def model_parallel_context(world_size):
    # Only the CPU unit tests simulate the dimensions of a local TP shard.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", world_size)
        patch.setattr(mpu.initialize, "_MPU_RANK", 0)
        yield


def build_attention(neox_args, *, rotary=False, use_cache=False):
    return ParallelSelfAttention(
        neox_args,
        gpt2_attention_mask_func,
        torch.nn.init.xavier_uniform_,
        torch.nn.init.xavier_uniform_,
        layer_number=0,
        rotary=rotary,
        use_cache=use_cache,
    )


@pytest.mark.cpu
@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"hidden_size": 10}, "hidden_size must be divisible"),
        ({"head_dim": 0}, "head_dim must be greater than 0"),
        (
            {"num_attention_heads": 3, "model_parallel_size": 2, "head_dim": 4},
            "num_attention_heads must be divisible",
        ),
        ({"pos_emb": "rotary", "head_dim": 8, "rotary_pct": 1.1}, "rotary_pct must be"),
        (
            {
                "pos_emb": "rotary",
                "head_dim": 5,
                "attention_config": [[["mamba", "global"], "all"]],
            },
            "positive even number",
        ),
    ],
)
def test_invalid_attention_geometry(overrides, error):
    with pytest.raises(ValueError, match=error):
        attention_args(**overrides)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "hidden,heads,kv_heads,dim,tp",
    [
        pytest.param(12, 2, None, 8, 1, id="expanded-mha"),
        pytest.param(22, 4, 2, 4, 2, id="contracted-gqa-tp2"),
    ],
)
def test_native_attention_and_decode(monkeypatch, hidden, heads, kv_heads, dim, tp):
    args = attention_args(
        hidden_size=hidden,
        num_attention_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=dim,
        model_parallel_size=tp,
        pos_emb="rotary",
        rotary_pct=0.5,
        use_qk_norm=(tp == 1),  # Learned norm gradients require a real TP reduction.
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        mpu, "get_cuda_rng_tracker", lambda: SimpleNamespace(fork=nullcontext)
    )
    # Exercise one local shard, without launching a distributed training job.
    monkeypatch.setattr(mpu_layers, "copy_to_model_parallel_region", lambda x: x)
    monkeypatch.setattr(mpu_layers, "reduce_from_model_parallel_region", lambda x: x)
    with model_parallel_context(tp):
        attn = build_attention(args, rotary=True, use_cache=True)
        assert attn.query_key_value.weight.shape == (
            (heads + 2 * (kv_heads or heads)) * dim // tp,
            hidden,
        )
        assert attn.dense.weight.shape == (hidden, heads * dim // tp)
        assert attn.norm_factor == math.sqrt(dim)
        assert attn.rotary_ndims == dim // 2
        x = torch.randn(3, 1, hidden, requires_grad=True)
        mask = torch.ones(1, 1, 3, 3, dtype=torch.bool).triu(1)
        (out, cache), _ = attn(x, mask)
        (decoded, cache), _ = attn(
            x[:1], torch.zeros(1, 1, 1, 4, dtype=torch.bool), layer_past=cache
        )
        (out.sum() + decoded.sum()).backward()
    assert out.shape == x.shape and decoded.shape == x[:1].shape
    assert cache.shape == (2, 4, 1, heads // tp, dim)
    assert (
        attn.query_key_value.weight.grad is not None
        and attn.dense.weight.grad is not None
    )


@pytest.mark.cpu
def test_omitted_width_preserves_legacy_weights():
    with model_parallel_context(1):
        legacy = build_attention(attention_args(num_kv_heads=2))
        explicit = build_attention(attention_args(num_kv_heads=2, head_dim=4))
        assert legacy.query_key_value.weight.shape == (32, 16)
        assert legacy.dense.weight.shape == (16, 16)
        explicit.load_state_dict(legacy.state_dict(), strict=True)


@pytest.mark.cpu
def test_relative_position_bias_scale(monkeypatch):
    # Build real layer specs without starting a DeepSpeed pipeline.
    monkeypatch.setattr(PipelineModule, "__init__", lambda self, **kwargs: None)
    with model_parallel_context(1):
        model = GPT2ModelPipe(attention_args(head_dim=8, pos_emb="rpe"))
    rpe = next(
        spec.module_kwargs["rpe"]
        for spec in model.specs
        if "rpe" in getattr(spec, "module_kwargs", {})
    )
    assert rpe.scale == math.sqrt(8)


@pytest.mark.cpu
def test_checkpoint_validates_effective_width(monkeypatch):
    args = attention_args(no_save_rng=True, no_load_rng=True)
    engine = Mock()
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)
    save_ds_checkpoint(3, engine, args)
    state = engine.save_checkpoint.call_args.kwargs["client_state"]
    engine.load_checkpoint.return_value = ("global_step3", state)
    assert state["args"]["head_dim"] == 4
    args.head_dim = 4  # Same effective width as the omitted setting at save.
    assert load_checkpoint(args, engine, None, None) == 3
    args.head_dim = 8
    with pytest.raises(ValueError, match="head_dim mismatch"):
        load_checkpoint(args, engine, None, None)
    del state["args"]["head_dim"]  # Pre-metadata checkpoints still load.
    assert load_checkpoint(args, engine, None, None) == 3


@pytest.mark.cpu
@pytest.mark.parametrize("layers,dim", [(["mamba"], None), (["mamba", "global"], 6)])
def test_checkpoint_width_for_mixer_models(monkeypatch, layers, dim):
    # A mixer-only checkpoint has no head width; a hybrid must persist its explicit width.
    args = attention_args(
        hidden_size=10,
        head_dim=dim,
        attention_config=[[layers, "all"]],
        no_save_rng=True,
    )
    engine = Mock()
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    save_ds_checkpoint(1, engine, args)
    assert (
        engine.save_checkpoint.call_args.kwargs["client_state"]["args"]["head_dim"]
        == dim
    )


@pytest.mark.cpu
@pytest.mark.parametrize(
    "geometry,q,kv", [({}, 16, 16), ({"head_dim": 8, "num_kv_heads": 2}, 32, 16)]
)
def test_attention_flops(monkeypatch, geometry, q, kv):
    args = attention_args(padded_vocab_size=32, checkpoint_activations=True, **geometry)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    h, s = args.hidden_size, args.seq_length
    projection = 2 * h * (q + 2 * kv) + 2 * q * h
    layer = projection + 4 * s * q + 16 * h**2  # attention products and unchanged MLP
    forward = (
        args.train_batch_size
        * s
        * (args.num_layers * layer + 1.5 * h * args.padded_vocab_size)
    )
    assert megatron_logging.get_forward_backward_flops(args, 1.0) == pytest.approx(
        3 * forward
    )
    assert megatron_logging.get_actual_flops(args, 1.0) == pytest.approx(4 * forward)


def _run_cuda_attention(rank, backend, rendezvous):
    import deepspeed

    deepspeed.init_distributed(
        "nccl",
        auto_mpi_discovery=False,
        init_method=rendezvous,
        rank=rank,
        world_size=1,
    )
    try:
        mpu.initialize_model_parallel(1)
        deepspeed.checkpointing.configure(mpu)
        mpu.model_parallel_cuda_manual_seed(1234)
        args = attention_args(
            hidden_size=32,
            head_dim=16,
            num_kv_heads=2,
            precision="fp16",
            pos_emb="rotary",
            rotary_pct=0.5,
            te_mha=backend == "te",
            attention_config=[[["global" if backend == "te" else "flash"], "all"]],
        )
        x = torch.randn(
            4, 2, 32, device="cuda", dtype=torch.float16, requires_grad=True
        )
        if backend == "te":
            from megatron.model.transformer_engine import TEMultiheadAttention

            init = torch.nn.init.xavier_uniform_
            attn = TEMultiheadAttention(args, None, init, init, layer_number=0)
            qkv, proj = attn.qkv.weight, attn.proj.weight
        else:
            attn = build_attention(args, rotary=True).cuda()
            qkv, proj = attn.query_key_value.weight, attn.dense.weight
            q, k, v = attn.gqa_project(x, attention_mask=None)
            assert q.shape[-2:] == (4, 16) and k.shape == v.shape == (4, 2, 2, 16)
        assert qkv.shape == (128, 32) and proj.shape == (32, 64)
        assert attn.rotary_ndims == 8
        out, _ = attn(x, None)
        out.float().square().mean().backward()
        assert out.shape == x.shape
        assert qkv.grad is not None and proj.grad is not None and x.grad is not None
    finally:
        mpu.destroy_model_parallel()
        torch.distributed.destroy_process_group()


@pytest.mark.unforked
@pytest.mark.parametrize(
    "backend,package", [("te", "transformer_engine"), ("flash", "flash_attn")]
)
def test_cuda_attention(backend, package, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip(package)
    # A fresh worker owns the real NCCL group and RNG tracker without leaking them to other tests.
    torch.multiprocessing.spawn(
        _run_cuda_attention, args=(backend, (tmp_path / "nccl").as_uri()), nprocs=1
    )
