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

from contextlib import nullcontext

import pytest
import torch

from megatron import mpu
from megatron.checkpointing import load_checkpoint, save_ds_checkpoint
from megatron.model.gpt2_model import gpt2_attention_mask_func
from megatron.model.transformer import ParallelSelfAttention
from megatron.neox_arguments import NeoXArgs
from tools.ckpts.convert_neox_to_hf import convert, create_config


def args_for_test(**overrides):
    config = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=4,
        hidden_size=128,
        num_attention_heads=2,
        seq_length=16,
        max_position_embeddings=16,
        pos_emb="rotary",
        rotary_emb_base=1_000_000,
        attention_dropout=0.0,
        user_script="train.py",
    )
    return NeoXArgs(**{**config, **overrides})


@pytest.mark.cpu
def test_rope_patterns_survive_worker_launch():
    block = ["local"] * 5 + ["default"]
    gemma = args_for_test(
        num_layers=26,
        rope_config=[[block, 4], [["local"], 2]],
        rope_variants={"local": {"base": 10_000}},
    )
    worker = NeoXArgs.consume_neox_args(input_args=gemma.get_deepspeed_main_args())
    assert worker.rope_config == block * 4 + ["local"] * 2
    assert worker.rope_variants == {"local": {"base": 10_000}}

    block = ["default"] * 3 + ["nope"]
    smollm = args_for_test(num_layers=8, rope_config=[[block, "all"]])
    assert smollm.rope_config == block * 2
    assert smollm.attention_config == ["global"] * 8


@pytest.mark.cpu
def test_checkpoint_checks_resolved_rope_settings(checkpoint_model):
    config = dict(
        attention_config=["global", "global", "global", "mamba"],
        hidden_dropout=0.0,
        rope_config=[[["local", "nope", "default", "local"], "all"]],
        rope_variants={"local": {"base": 10_000, "pct": 0.5}},
    )
    save_ds_checkpoint(7, checkpoint_model, args_for_test(**config, no_save_rng=True))

    def resume(**overrides):
        args = args_for_test(**{**config, **overrides}, no_load_rng=True)
        return load_checkpoint(args, checkpoint_model, None, None)

    # Renaming a variant or changing the RoPE selection on a Mamba layer is harmless.
    iteration = resume(
        rope_config=["alias", "nope", "default", "nope"],
        rope_variants={
            "alias": config["rope_variants"]["local"],
            "unused": {"base": 99},
        },
    )
    assert iteration == 7
    for overrides, first_mismatch in (
        ({"rope_variants": {"local": {"base": 20_000, "pct": 0.5}}}, 1),
        ({"rope_variants": {"local": {"base": 10_000}}}, 1),
        ({"rope_config": ["local", "default", "nope", "local"]}, 2),
        ({"rotary_emb_base": 500_000}, 3),
        ({"rotary_pct": 0.25}, 3),
        ({"rope_config": None}, 1),
    ):
        with pytest.raises(
            ValueError, match=f"RoPE mismatch at layer {first_mismatch} "
        ):
            resume(**overrides)

    # Older checkpoints have no RoPE metadata to validate.
    _, state = checkpoint_model.load_checkpoint.return_value
    del state["layer_rope_settings"]
    assert resume() == 7


@pytest.mark.cpu
def test_checkpoint_distinguishes_default_rope_from_nope(checkpoint_model):
    save_ds_checkpoint(1, checkpoint_model, args_for_test(no_save_rng=True))
    args = args_for_test(rope_config=["default"] * 3 + ["nope"], no_load_rng=True)
    with pytest.raises(ValueError, match="RoPE mismatch at layer 4 "):
        load_checkpoint(args, checkpoint_model, None, None)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"pos_emb": "learned", "rope_config": ["default"] * 4}, "pos_emb"),
        ({"rope_config": ["default"] * 3}, "num_layers"),
        ({"rope_config": [[["default", "nope", "nope"], "all"]]}, "num_layers"),
        ({"rope_config": [[["default"], "all"], [["nope"], 1]]}, "single pattern"),
        ({"rope_config": [["nope", 1]]}, "lists of names"),
        ({"rope_config": ["missing"] * 4}, "missing"),
        ({"rope_variants": {"nope": {"base": 100}}}, "reserved"),
        ({"rope_variants": {"local": {"scale": 2}}}, "base.*pct"),
        ({"rope_variants": {"local": {"base": 0}}}, "base"),
        ({"rope_variants": {"local": {"pct": 1.5}}}, "pct"),
        (
            {"rope_config": ["odd"] * 4, "rope_variants": {"odd": {"pct": 3 / 64}}},
            "even",
        ),
    ],
)
def test_invalid_rope_config(overrides, message):
    with pytest.raises(ValueError, match=message):
        args_for_test(**overrides)


@pytest.mark.cpu
def test_all_nope_skips_proportional_rope():
    args = args_for_test(rope_config=[[["nope"], "all"]], rotary_proportional=True)
    assert args.rope_config == ["nope"] * 4


@pytest.mark.cpu
def test_partial_variant_with_proportional_rope(monkeypatch):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    args = args_for_test(
        rope_config=["default", "partial", "nope", "partial"],
        rope_variants={"partial": {"base": 10_000, "pct": 0.25}},
        rotary_proportional=True,
    )
    init = torch.nn.init.xavier_uniform_
    layer = ParallelSelfAttention(
        args, gpt2_attention_mask_func, init, init, 1, rotary=True
    )
    expected = 10_000 ** (-torch.arange(0, 16, 2).float() / 64)
    torch.testing.assert_close(layer.rotary_emb.inv_freq, expected)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("native", marks=pytest.mark.cpu),
        pytest.param(
            "te",
            marks=[
                pytest.mark.unforked,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="requires CUDA"
                ),
            ],
        ),
    ],
)
@torch.no_grad()
def test_layer_matches_uniform_reference(monkeypatch, backend):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    if backend == "te":
        pytest.importorskip("transformer_engine.pytorch")
        from megatron.model import transformer_engine as te

        # A single GPU needs neither a tensor parallel process group nor a separate RNG stream.
        monkeypatch.setattr(te, "get_tensor_model_parallel_group", lambda: None)
        monkeypatch.setattr(te, "get_cuda_rng_tracker", None)
        attention_cls, device, precision = te.TEMultiheadAttention, "cuda", "bfloat16"
    else:
        monkeypatch.setattr(mpu.get_cuda_rng_tracker(), "fork", nullcontext)
        attention_cls, device, precision = ParallelSelfAttention, "cpu", "fp32"

    def build(args, index):
        init = torch.nn.init.xavier_uniform_
        return (
            attention_cls(
                args,
                gpt2_attention_mask_func,
                init,
                init,
                index,
                rotary=args.pos_emb == "rotary",
            )
            .to(device)
            .eval()
        )

    args = args_for_test(
        precision=precision,
        rope_config=["local", "nope", "partial", "default"],
        rope_variants={"local": {"base": 10_000}, "partial": {"pct": 0.5}},
        rotary_save_freqs_buffer=True,
    )
    inputs = torch.randn(16, 1, 128, device=device, dtype=args.params_dtype)
    mask = torch.ones(1, 1, 16, 16, device=device, dtype=torch.bool).triu(1)
    for index, (base, pct) in enumerate(
        [(10_000, 1), (None, 1), (1_000_000, 0.5), (1_000_000, 1)]
    ):
        layer = build(args, index)
        reference = build(
            args_for_test(
                num_layers=1,
                precision=precision,
                pos_emb="none" if base is None else "rotary",
                rotary_emb_base=base or 10_000,
                rotary_pct=pct,
                rotary_save_freqs_buffer=True,
            ),
            0,
        )
        if base is None:
            assert not any(key.endswith("inv_freq") for key in layer.state_dict())
        else:
            rotary = layer.rotary_embeddings if backend == "te" else layer.rotary_emb
            assert (rotary.base, rotary.dim) == (base, int(64 * pct))
        reference.load_state_dict(layer.state_dict())
        torch.testing.assert_close(layer(inputs, mask)[0], reference(inputs, mask)[0])


@pytest.mark.cpu
@pytest.mark.parametrize("architecture", ["neox", "llama", "mistral"])
@pytest.mark.parametrize(
    "pattern",
    [
        ["default", "local"],
        ["default", "partial"],
        ["default", "nope"],
        ["nope", "nope"],
    ],
)
def test_export_rejects_unrepresentable_rope(architecture, pattern):
    config = {
        "pos-emb": "rotary",
        "num-layers": 4,
        "rope-config": [[pattern, "all"]],
        "rope-variants": {"local": {"base": 1_000_000}, "partial": {"pct": 0.5}},
    }
    with pytest.raises(NotImplementedError, match="rope_config"):
        create_config(config, architecture=architecture)


@pytest.mark.cpu
@pytest.mark.parametrize("architecture", ["neox", "llama", "mistral"])
def test_export_uniform_variants(architecture):
    config = dict(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=2,
        max_position_embeddings=16,
        pos_emb="rotary",
        model_parallel_size=1,
        tokenizer_type="CharLevelTokenizer",
        use_bias_in_attn_linear="none",
        rope_config=["a", "b"],
        rope_variants={"a": {"base": 12_345}, "b": {"base": 12_345}},
    )
    if architecture == "neox":
        for variant in config["rope_variants"].values():
            variant["pct"] = 0.5
        hf = create_config(config, architecture=architecture)
        assert (hf.rotary_emb_base, hf.rotary_pct) == (12_345, 0.5)
    else:
        assert create_config(config, architecture=architecture).rope_theta == 12_345
        config["rotary_pct"] = 0.5
        with pytest.raises(NotImplementedError, match="full-head"):
            create_config(config, architecture=architecture)


@pytest.mark.cpu
@pytest.mark.parametrize(
    "architecture, sequential, zip_format, saved, message",
    [
        ("neox", True, True, [(10000, 1.0), None], "RoPE mismatch at layer 2"),
        (
            "llama",
            False,
            True,
            [(10000, 1.0), (50000, 1.0)],
            "RoPE mismatch at layer 2",
        ),
        ("mistral", False, False, [(10000, 0.5)] * 2, "RoPE mismatch at layer 1"),
        ("neox", True, False, [(10000, 1.0)], "one RoPE setting"),
    ],
)
def test_export_checks_saved_rope_on_every_rank(
    tmp_path, architecture, sequential, zip_format, saved, message
):
    config = dict(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=2,
        max_position_embeddings=16,
        model_parallel_size=2,
        tokenizer_type="CharLevelTokenizer",
        pos_emb="rotary",
        norm="layernorm" if architecture == "neox" else "rmsnorm",
        use_bias_in_attn_linear="none",
    )
    for rank, layers in enumerate(([(10000, 1.0)] * 2, saved)):
        torch.save(
            {"layer_rope_settings": layers, "module": {"weight": torch.ones(1)}},
            tmp_path / f"mp_rank_{rank:02d}_model_states.pt",
            _use_new_zipfile_serialization=zip_format,
        )
    with pytest.raises(ValueError, match=message) as exc:
        convert(
            tmp_path,
            config,
            tmp_path / "hf",
            sequential=sequential,
            architecture=architecture,
        )
    assert "mp_rank_01_model_states.pt" in str(exc.value)
