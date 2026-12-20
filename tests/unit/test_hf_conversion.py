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

"""Tests for tools/ckpts/hf_conversion. CPU-only; tiny random models, no downloads."""

import os

import pytest
import torch
import transformers

from tools.ckpts.hf_conversion import (
    FAMILIES,
    Head,
    NeoXConfig,
    UnmappedWeightsError,
    UnsupportedConfigError,
    export_to_hf,
    get_family,
    import_from_hf,
)
from tools.ckpts.hf_conversion import checkpoint as ckpt
from tools.ckpts.hf_conversion import config as config_module
from tools.ckpts.hf_conversion import hf_fields
from tools.ckpts.hf_conversion.archs import family_for_hf_config, hf_class_name
from tools.ckpts.hf_conversion.weights import (
    InterleavedQKV,
    Split,
    UnrepresentableWeightsError,
    Zeros,
)

pytestmark = pytest.mark.cpu

BASE = dict(
    vocab_size=64,
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=48,
    max_position_embeddings=64,
)

MODELS = {
    "neox": (
        transformers.GPTNeoXConfig,
        dict(rotary_pct=0.5, tie_word_embeddings=False),
    ),
    "neox-parallel-residual-nobias": (
        transformers.GPTNeoXConfig,
        dict(
            use_parallel_residual=True, attention_bias=False, tie_word_embeddings=False
        ),
    ),
    "neox-tied": (transformers.GPTNeoXConfig, dict(tie_word_embeddings=True)),
    "neox-tanh-gelu": (  # NeoX's fused bias GELU (bias_gelu_fusion)
        transformers.GPTNeoXConfig,
        dict(hidden_act="gelu_fast", tie_word_embeddings=False),
    ),
    "llama-mha": (transformers.LlamaConfig, dict(tie_word_embeddings=False)),
    "llama-gqa-tied": (
        transformers.LlamaConfig,
        dict(num_key_value_heads=2, tie_word_embeddings=True),
    ),
    "llama-biases": (
        transformers.LlamaConfig,
        dict(
            num_key_value_heads=2,
            attention_bias=True,
            mlp_bias=True,
            tie_word_embeddings=False,
        ),
    ),
    "llama-rope-scaling": (
        transformers.LlamaConfig,
        dict(
            rope_theta=500000.0,
            rope_scaling={
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 16,
            },
            tie_word_embeddings=False,
        ),
    ),
    "mistral": (
        transformers.MistralConfig,
        dict(num_key_value_heads=2, sliding_window=8, tie_word_embeddings=False),
    ),
    "qwen2-gqa-tied": (  # Qwen2.5-0.5B's layout
        transformers.Qwen2Config,
        dict(
            num_key_value_heads=2,
            tie_word_embeddings=True,
            rope_theta=1e6,
            rms_norm_eps=1e-6,
        ),
    ),
    "qwen2-mha": (
        transformers.Qwen2Config,
        dict(num_key_value_heads=4, tie_word_embeddings=False),  # default is 32
    ),
    "qwen3-gqa": (
        transformers.Qwen3Config,
        dict(
            num_key_value_heads=2, head_dim=8, tie_word_embeddings=False, rope_theta=1e6
        ),
    ),
    "qwen3-mha-bias-tied": (
        transformers.Qwen3Config,
        dict(
            num_key_value_heads=4,
            head_dim=8,
            attention_bias=True,
            tie_word_embeddings=True,
        ),
    ),
    # head_dim decoupled from hidden_size (needs #1436 in NeoX)
    "qwen3-decoupled-head-dim": (  # Qwen3-0.6B's shape: 16 heads of 128 in 1024
        transformers.Qwen3Config,
        dict(num_key_value_heads=2, head_dim=16, tie_word_embeddings=True),
    ),
    "qwen3-decoupled-head-dim-mha": (
        transformers.Qwen3Config,
        dict(
            num_key_value_heads=4,
            head_dim=4,
            attention_bias=True,
            tie_word_embeddings=False,
        ),
    ),
    "llama-decoupled-head-dim": (
        transformers.LlamaConfig,
        dict(num_key_value_heads=2, head_dim=16, tie_word_embeddings=False),
    ),
    "mistral-decoupled-head-dim": (  # Mistral Small 3's shape: 32 heads of 128 in 5120
        transformers.MistralConfig,
        dict(num_key_value_heads=2, head_dim=12, tie_word_embeddings=False),
    ),
    "granite": (  # Granite 3.x's multipliers, at a tiny size
        transformers.GraniteConfig,
        dict(
            num_key_value_heads=2,
            embedding_multiplier=12.0,
            attention_multiplier=0.125,  # 1 / head_dim
            residual_multiplier=0.22,
            logits_scaling=8.0,
            tie_word_embeddings=True,
        ),
    ),
    "granite-biases-untied": (
        transformers.GraniteConfig,
        dict(
            num_key_value_heads=4,
            attention_bias=True,
            mlp_bias=True,
            embedding_multiplier=12.0,
            attention_multiplier=0.125,
            residual_multiplier=0.263,
            logits_scaling=4.0,
            tie_word_embeddings=False,
        ),
    ),
    "gpt_bigcode-mqa": (  # Granite Code 34B's layout: one KV head, tanh GELU
        transformers.GPTBigCodeConfig,
        dict(
            multi_query=True,
            activation_function="gelu_pytorch_tanh",
            tie_word_embeddings=True,
        ),
    ),
    "gpt_bigcode-mha-untied": (
        transformers.GPTBigCodeConfig,
        dict(multi_query=False, activation_function="gelu", tie_word_embeddings=False),
    ),
    "olmo-tied": (transformers.OlmoConfig, dict(tie_word_embeddings=True)),
    "olmo-gqa-bias": (
        transformers.OlmoConfig,
        dict(num_key_value_heads=2, attention_bias=True, tie_word_embeddings=False),
    ),
}


# Config classes whose fields have other names than BASE uses
FIELD_NAMES = {
    transformers.GPTBigCodeConfig: {
        "hidden_size": "n_embd",
        "num_hidden_layers": "n_layer",
        "num_attention_heads": "n_head",
        "max_position_embeddings": "n_positions",
        "intermediate_size": "n_inner",
        "attention_dropout": "attn_pdrop",
    },
}


def config_kwargs(config_class, kwargs):
    names = FIELD_NAMES.get(config_class, {})
    return {names.get(k, k): v for k, v in kwargs.items()}


def make_hf_model(name, model_class=transformers.AutoModelForCausalLM, **overrides):
    config_class, extra = MODELS[name]
    config = config_class(**config_kwargs(config_class, {**BASE, **extra, **overrides}))
    torch.manual_seed(0)
    model = model_class.from_config(config)
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.2)  # randomise biases and norms too, which init to 0 / 1
    return model.eval()


def roundtrip(tmp_path, hf_model, tp, layout):
    src = tmp_path / "hf_src"
    hf_model.save_pretrained(src)
    hf_model.name_or_path = str(src)
    neox_dir = tmp_path / "neox"
    neox_args = import_from_hf(
        str(src), str(neox_dir), tp=tp, layout=layout, save_tokenizer=False
    )
    cfg = NeoXConfig.from_yaml(str(neox_dir / "neox_config.yml"))
    out = tmp_path / "hf_out"
    arch = hf_model.config.architectures[0]
    export_to_hf(str(neox_dir / "global_step0"), cfg, str(out), arch)
    return neox_args, out


def assert_same_model(original, out_dir):
    # Reload the source too, so both sides go through the same loading path
    # (an in-memory .to(bfloat16) also casts the rotary buffers).
    original = type(original).from_pretrained(original.name_or_path, torch_dtype="auto")
    reloaded, info = type(original).from_pretrained(
        out_dir, output_loading_info=True, torch_dtype="auto"
    )
    assert not any(info.values()), info
    a, b = original.state_dict(), reloaded.state_dict()
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k
    # Same weights; the logits also check the config mapping (eps, rope, window...)
    ids = torch.randint(0, original.config.vocab_size, (2, 24))
    with torch.no_grad():
        torch.testing.assert_close(
            original(ids).logits, reloaded(ids).logits, rtol=0, atol=0
        )


@pytest.mark.parametrize("layout", ["sequential", "pipeline"])
@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("name", list(MODELS))
def test_roundtrip_hf_neox_hf(tmp_path, name, tp, layout):
    model = make_hf_model(name)
    cfg = model.config
    kv_heads = getattr(cfg, "num_key_value_heads", None)
    if kv_heads is None:  # multi-head, or GPT-BigCode's multi-query
        kv_heads = 1 if getattr(cfg, "multi_query", False) else cfg.num_attention_heads
    if kv_heads % tp:
        pytest.skip(f"{kv_heads} KV heads can't split across {tp} ranks")
    model.config.architectures = [type(model).__name__]
    _, out = roundtrip(tmp_path, model, tp, layout)
    assert_same_model(model, out)


def test_checkpoint_files_match_layout(tmp_path):
    model = make_hf_model("llama-gqa-tied")
    model.save_pretrained(tmp_path / "src")
    import_from_hf(
        str(tmp_path / "src"),
        str(tmp_path / "pipe"),
        tp=2,
        layout="pipeline",
        save_tokenizer=False,
    )
    files = sorted(os.listdir(tmp_path / "pipe" / "global_step0"))
    # embedding, 2 layers, final norm; tied, so no output layer file
    assert [f for f in files if f.startswith("layer_")] == [
        f"layer_{i:02}-model_{r:02}-model_states.pt"
        for i in (0, 2, 3, 5)
        for r in (0, 1)
    ]
    assert (tmp_path / "pipe" / "latest").read_text() == "global_step0"


@pytest.mark.parametrize(
    "name", ["llama-gqa-tied", "qwen2-gqa-tied", "qwen3-gqa", "gpt_bigcode-mha-untied"]
)
def test_sequence_classification_roundtrip(tmp_path, name):
    model = make_hf_model(
        name,
        transformers.AutoModelForSequenceClassification,
        num_labels=1,
        pad_token_id=0,
    )
    model.config.architectures = [type(model).__name__]
    neox_args, out = roundtrip(tmp_path, model, tp=2, layout="sequential")
    assert neox_args["train_impl"] == "rm"
    # The pad id isn't in NeoX's config; the CLI's --pad-token-id sets it.
    hf_config = transformers.AutoConfig.from_pretrained(out)
    hf_config.pad_token_id = 0
    hf_config.save_pretrained(out)
    assert_same_model(model, out)


def test_vocab_not_divisible_by_tp_is_padded(tmp_path):
    model = make_hf_model("llama-mha", vocab_size=63)
    model.config.architectures = [type(model).__name__]
    neox_args, out = roundtrip(tmp_path, model, tp=2, layout="sequential")
    assert neox_args["make_vocab_size_divisible_by"] == 32
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(out)
    assert reloaded.config.vocab_size == 64
    emb = reloaded.model.embed_tokens.weight
    assert torch.equal(emb[:63], model.model.embed_tokens.weight)
    assert not emb[63].any()


def test_bf16_checkpoint_keeps_dtype(tmp_path):
    model = make_hf_model("llama-mha").to(torch.bfloat16)
    model.config.architectures = [type(model).__name__]
    neox_args, out = roundtrip(tmp_path, model, tp=1, layout="sequential")
    assert neox_args["precision"] == "bfloat16"
    reloaded = transformers.AutoModelForCausalLM.from_pretrained(
        out, torch_dtype="auto"
    )
    assert reloaded.dtype == torch.bfloat16
    assert_same_model(model, out)


# The guard against features an HF class can't hold


def neox_llama_config(**overrides):
    values = dict(
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=3 * 44,
        norm="rmsnorm",
        pos_emb="rotary",
        activation="swiglu",
        use_bias_in_attn_linear="none",
        use_bias_in_mlp=False,
        no_weight_tying=True,
        max_position_embeddings=64,
    )
    values.update(overrides)
    return NeoXConfig(values)


def test_guard_accepts_a_plain_llama_config():
    get_family("llama").validate_config(neox_llama_config())


@pytest.mark.parametrize(
    "override",
    [
        {"use_qk_norm": True},
        {"use_qk_norm": False},
        {"qk_norm_type": "per_head"},
        {"attention_softmax_scale": 8**-0.5},  # equal to the implicit scale
        {"rotary_emb_bsae": 10000},  # unknown key
        {"parameterization": "mup"},
        {"gpt_j_residual": True},
        {"sliding_window_width": 128},  # Mistral can, Llama can't
        {"moe_num_experts": 8},
        {"output_layer_parallelism": "row"},
    ],
)
def test_guard_rejects_unhandled_features(override):
    with pytest.raises(UnsupportedConfigError, match=next(iter(override))):
        get_family("llama").validate_config(neox_llama_config(**override))


@pytest.mark.parametrize(
    "override",
    [
        {"norm": "layernorm"},
        {"activation": "gelu"},
        {"pos_emb": "alibi"},
        {"attention_config": [[["mamba"], 2]]},
    ],
)
def test_family_rejects_values_it_cannot_export(override):
    with pytest.raises(UnsupportedConfigError):
        get_family("llama").validate_config(neox_llama_config(**override))


def test_bias_gelu_fusion_requires_a_supported_activation():
    with pytest.raises(UnsupportedConfigError, match="bias_gelu_fusion"):
        get_family("llama").validate_config(neox_llama_config(bias_gelu_fusion=True))
    neox = get_family("neox")
    args = dict(
        norm="layernorm",
        use_bias_in_norms=True,
        activation="gelu",
        intermediate_size=256,
        mlp_multiple_of=1,
        use_bias_in_mlp=True,
    )
    exact = neox_llama_config(**args)
    fused = neox_llama_config(**args, bias_gelu_fusion=True)
    head = Head.CAUSAL_LM
    assert neox.to_hf_config(exact, 1024, head).hidden_act == "gelu"
    assert neox.to_hf_config(fused, 1024, head).hidden_act == "gelu_fast"
    with pytest.raises(UnsupportedConfigError, match="bias_gelu_fusion"):
        neox.validate_config(NeoXConfig({**fused.values, "activation": "relu"}))


@pytest.mark.parametrize("hf_act", ["gelu_fast", "gelu_pytorch_tanh", "gelu_new"])
def test_tanh_gelus_import_as_fused_gelu(hf_act):
    for family_name, field in [
        ("neox", "hidden_act"),
        ("gpt_bigcode", "activation_function"),
    ]:
        family = get_family(family_name)
        args = family.from_hf_config(family.HF_CONFIG(**{field: hf_act}))
        assert args["activation"] == "gelu" and args["bias_gelu_fusion"] is True


def test_new_model_args_are_guarded_until_classified(monkeypatch):
    # Stand-in for a field newly added to NeoXArgsModel, e.g. an output logit scale
    monkeypatch.setattr(
        config_module, "GUARDED_ARGS", config_module.GUARDED_ARGS | {"logit_scale"}
    )
    monkeypatch.setitem(config_module.NEOX_DEFAULTS, "logit_scale", 1.0)
    get_family("llama").validate_config(neox_llama_config())
    for explicit in (1.0, 0.0625):
        with pytest.raises(UnsupportedConfigError, match="logit_scale"):
            get_family("llama").validate_config(neox_llama_config(logit_scale=explicit))


def test_bigcode_export_rejects_explicit_rope_fields_before_reading_weights(tmp_path):
    from tools.ckpts.hf_conversion.cli import main

    model = tmp_path / "model.yml"
    model.write_text("num-layers: 2\nposition-unused: true\npos-emb: learned\n")
    overrides = tmp_path / "overrides.yml"
    overrides.write_text(
        "rotary-pct: 1.0\nrotary-emb-base: 500000\nrope-scaling: null\n"
        "rotary-proportional: false\n"
    )
    out = tmp_path / "hf"
    with pytest.raises(UnsupportedConfigError, match="GPTBigCodeForCausalLM") as exc:
        main(
            [
                "export",
                "--architecture",
                "gpt_bigcode",
                "--config",
                str(model),
                str(overrides),
                "--input_dir",
                str(tmp_path / "missing-checkpoint"),
                "--output_dir",
                str(out),
            ]
        )
    for field in (
        "position_unused",
        "rotary_pct",
        "rotary_emb_base",
        "rope_scaling",
        "rotary_proportional",
    ):
        assert field in str(exc.value)
    assert not out.exists()


def test_every_listed_arg_is_a_real_neox_arg():
    listed = (
        config_module.NO_MATH_ARGS
        | config_module.CORE_ARGS
        | config_module.EXTRA_GUARDED_ARGS
    )
    for family in FAMILIES.values():
        listed |= family.HANDLED_ARGS
    pending = set(config_module.PENDING_ARGS)
    known = set(config_module.REAL_NEOX_DEFAULTS)
    assert listed - pending <= known, listed - pending - known
    merged = pending & known
    assert not merged, f"{merged} exist in NeoX now: drop them from PENDING_ARGS"


def test_export_rejects_weights_it_does_not_map(tmp_path):
    model = make_hf_model("llama-mha")
    model.save_pretrained(tmp_path / "src")
    import_from_hf(str(tmp_path / "src"), str(tmp_path / "neox"), save_tokenizer=False)
    path = tmp_path / "neox" / "global_step0" / "mp_rank_00_model_states.pt"
    state = torch.load(path, weights_only=False)
    state["module"]["sequential.2.attention.q_layernorm.scale"] = torch.ones(8)
    torch.save(state, path)
    cfg = NeoXConfig.from_yaml(str(tmp_path / "neox" / "neox_config.yml"))
    with pytest.raises(UnmappedWeightsError, match="q_layernorm"):
        export_to_hf(
            str(tmp_path / "neox" / "global_step0"), cfg, str(tmp_path / "out"), "llama"
        )


def test_import_rejects_weights_it_does_not_map(tmp_path):
    from tools.ckpts.hf_conversion import hf_to_neox_modules

    model = make_hf_model("llama-mha")
    state = dict(model.state_dict())
    state["model.layers.0.self_attn.q_norm.weight"] = torch.ones(8)
    with pytest.raises(UnmappedWeightsError, match="q_norm"):
        hf_to_neox_modules(model.config, state, get_family("llama"))


def test_qkv_only_bias_exports_with_a_zero_output_bias(tmp_path):
    model = make_hf_model("llama-biases")
    model.save_pretrained(tmp_path / "src")
    import_from_hf(str(tmp_path / "src"), str(tmp_path / "neox"), save_tokenizer=False)
    path = tmp_path / "neox" / "global_step0" / "mp_rank_00_model_states.pt"
    state = torch.load(path, weights_only=False)
    for i in (2, 3):
        del state["module"][f"sequential.{i}.attention.dense.bias"]
    torch.save(state, path)
    cfg = NeoXConfig.from_yaml(str(tmp_path / "neox" / "neox_config.yml"))
    cfg.values["use_bias_in_attn_linear"] = "qkv"
    export_to_hf(
        str(tmp_path / "neox" / "global_step0"), cfg, str(tmp_path / "out"), "llama"
    )
    out = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "out")
    assert out.config.attention_bias
    assert not out.model.layers[0].self_attn.o_proj.bias.any()
    assert torch.equal(
        out.model.layers[0].self_attn.q_proj.bias,
        model.model.layers[0].self_attn.q_proj.bias,
    )


# Codecs and shard handling


def test_codecs_roundtrip():
    t = torch.randn(4 * 3 * 8, 5)
    codec = InterleavedQKV(head_dim=8)
    q, k, v = codec.to_hf(t)
    assert q.shape == (32, 5)
    assert torch.equal(codec.to_neox([q, k, v]), t)
    split = Split((6, 2, 2))
    assert torch.equal(split.to_neox(split.to_hf(t[:10])), t[:10])
    with pytest.raises(UnrepresentableWeightsError):
        Zeros((3,)).to_neox([torch.ones(3)])


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_fused_column_shards_hold_a_slice_of_each_part(tp):
    from tools.ckpts.hf_conversion.weights import column

    p = column("qkv", ("q", "k", "v"), parts=(8, 4, 4))
    full = torch.arange(16.0)
    shards = ckpt.split(full, p, tp, parallel_residual=False)
    # rank r holds [Q_r; K_r; V_r]
    assert torch.equal(shards[0][: 8 // tp], full[: 8 // tp])
    assert torch.equal(shards[0][8 // tp : 8 // tp + 4 // tp], full[8 : 8 + 4 // tp])
    assert torch.equal(ckpt.merge(shards, p, parallel_residual=False), full)


def test_row_bias_is_summed_with_parallel_residual():
    from tools.ckpts.hf_conversion.weights import row_bias

    p = row_bias("mlp.linear2.bias", "b")
    full = torch.randn(6)
    shards = ckpt.split(full, p, 2, parallel_residual=True)
    assert torch.equal(shards[0], full / 2)
    assert torch.equal(ckpt.merge(shards, p, parallel_residual=True), full)


def test_canonicalize_old_and_transformer_engine_names():
    w = {k: torch.randn(2) for k in ("a", "b", "c")}
    legacy = ckpt.canonicalize(
        {"mlp.dense_h_to_4h.weight": w["a"], "mlp.dense_4h_to_h.bias": w["b"]},
        "layernorm",
    )
    assert set(legacy) == {"mlp.linear1.weight", "mlp.linear2.bias"}
    te = ckpt.canonicalize(
        {
            "attention.qkv.weight": w["a"],
            "attention.proj.bias": w["b"],
            "mlp.fc1_weight": w["c"],
            "mlp.layer_norm_weight": w["a"],
            "input_layernorm.norm.weight": w["b"],
        },
        "te_rmsnorm",
    )
    assert set(te) == {
        "attention.query_key_value.weight",
        "attention.dense.bias",
        "mlp.linear1.weight",
        "post_attention_layernorm.scale",
        "input_layernorm.scale",
    }
    llama_legacy = ckpt.canonicalize(
        {"mlp.w1.weight": w["a"], "mlp.w3.weight": w["b"]}, "rmsnorm"
    )
    assert torch.equal(llama_legacy["mlp.linear1.weight"], torch.cat([w["b"], w["a"]]))


# Parity with the existing exporter, convert_neox_to_hf.py

PARITY_CASES = [
    ("neox", "neox", 1, "sequential"),
    ("neox", "neox", 2, "pipeline"),
    ("neox-parallel-residual-nobias", "neox", 2, "sequential"),
    ("llama-mha", "llama", 2, "sequential"),
    ("llama-gqa-tied", "llama", 2, "pipeline"),
    ("mistral", "mistral", 2, "sequential"),
]


@pytest.mark.parametrize("name,arch,tp,layout", PARITY_CASES)
def test_matches_convert_neox_to_hf(tmp_path, name, arch, tp, layout):
    old = pytest.importorskip("tools.ckpts.convert_neox_to_hf")
    model = make_hf_model(name, vocab_size=512)  # CharLevelTokenizer's vocab
    model.save_pretrained(tmp_path / "src")
    neox_args = import_from_hf(
        str(tmp_path / "src"),
        str(tmp_path / "neox"),
        tp=tp,
        layout=layout,
        save_tokenizer=False,
    )
    neox_args["tokenizer_type"] = "CharLevelTokenizer"
    ckpt_dir = str(tmp_path / "neox" / "global_step0")

    old_model = old.convert(
        ckpt_dir,
        dict(neox_args),
        str(tmp_path / "old"),
        sequential=layout == "sequential",
        precision="fp32",
        architecture=arch,
    )
    export_to_hf(ckpt_dir, NeoXConfig(neox_args), str(tmp_path / "new"), arch)
    new_model = type(old_model).from_pretrained(tmp_path / "new")

    old_state, new_state = old_model.state_dict(), new_model.state_dict()
    assert old_state.keys() == new_state.keys()
    for k in old_state:
        assert torch.equal(old_state[k], new_state[k]), k
    for field in (
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "vocab_size",
        "tie_word_embeddings",
        "max_position_embeddings",
    ):
        assert getattr(old_model.config, field) == getattr(
            new_model.config, field
        ), field


def test_generated_config_uses_neox_types(tmp_path):
    # HF's rope_theta is a float; NeoX's rotary_emb_base is an int, and
    # NeoXArgs.validate_types() rejects a float there.
    model = make_hf_model("llama-rope-scaling")
    model.save_pretrained(tmp_path / "src")
    neox_args = import_from_hf(
        str(tmp_path / "src"), str(tmp_path / "neox"), save_tokenizer=False
    )
    assert (
        type(neox_args["rotary_emb_base"]) is int
        and neox_args["rotary_emb_base"] == 500000
    )
    for key, value in neox_args.items():
        expected = config_module.NEOX_TYPES.get(key)
        if (
            value is None
            or expected in (None, float)
            or hasattr(expected, "__origin__")
        ):
            continue
        assert type(value) is expected, (key, value, expected)


def test_import_rejects_tp_that_splits_heads():
    from tools.ckpts.hf_conversion import hf_to_neox_modules

    # SmolLM2-135M's head layout: 9 heads, 3 KV heads
    model = make_hf_model(
        "llama-mha", hidden_size=36, num_attention_heads=9, num_key_value_heads=3
    )
    with pytest.raises(
        UnsupportedConfigError, match=r"Valid tensor-parallel sizes: \[1, 3\]"
    ):
        hf_to_neox_modules(model.config, model.state_dict(), get_family("llama"), tp=2)


# Every model family in configs/ is either covered by a family or explicitly not


# Folders, or single files when a folder mixes classes. Entries for configs
# from open PRs (the Granite ones) are skipped until those configs land.
CONFIG_FAMILIES = {
    "neox": ["pythia"],
    "llama": [
        "amber",
        "comma_v0_1",
        "deepseek_coder",
        "deepseek_llm",
        "granite",  # Granite 7B's checkpoints use LlamaForCausalLM
        "granite_code/3B.yml",
        "granite_code/8B.yml",
        "k2",
        "k2_v2",
        "llama",
        "llama2",
        "llama3",
        "llama3_1",
        "llama3_2",
        "llemma",
        "sarvam1",
        "sarvam1_v0_5",
        "smollm",
        "smollm2",
    ],
    "mistral": [
        "codestral",
        "mistral",
        "mistral_large_2",
        "mistral_small",
        "mistral_v0_2",
        "mistral_v0_3",
    ],
    "olmo": ["olmo"],
    "qwen2": ["qwen1", "qwen1_5", "qwen2", "qwen2_5"],
    # Granite 4.x's Hub checkpoints use GraniteMoeHybridForCausalLM (newer
    # transformers); dense and attention-only, it computes what Granite does.
    "granite": ["granite3", "granite3_1", "granite3_3", "granite4", "granite4_1"],
    "gpt_bigcode": ["granite_code/20B.yml", "granite_code/34B.yml"],
}
NO_CONVERTER = {
    "crystalcoder": "HF checkpoints use remote code (CrystalCoderLMHeadModel)",
    "pharia_1": "HF checkpoints use remote code (PhariaForCausalLM)",
    "ministral_3": "Ministral3ForCausalLM needs transformers v5",
    "devstral_2": "Ministral3ForCausalLM needs transformers v5",
    "mamba": "not a transformer",
    "rwkv": "not a transformer",
}
CONFIG_ROOT = os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, "configs")


def model_config_dirs():
    skip = {"__pycache__", "docker", "autotuning_configs", "finetuning_configs"}
    return sorted(
        folder.name
        for folder in os.scandir(CONFIG_ROOT)
        if folder.is_dir() and folder.name not in skip and os.listdir(folder.path)
    )


def config_files(entry):
    """The model configs of a CONFIG_FAMILIES entry (a folder or one file)."""
    import glob

    path = os.path.join(CONFIG_ROOT, entry)
    if entry.endswith(".yml"):
        files = [path] if os.path.exists(path) else []
    else:
        files = sorted(glob.glob(os.path.join(path, "*.yml")))
    # skip shared training settings (e.g. configs/llama/train_config.yml)
    return [f for f in files if NeoXConfig.from_yaml(f).is_set("num_layers")]


def test_every_config_family_has_a_converter_decision():
    entries = {e for es in CONFIG_FAMILIES.values() for e in es} | set(NO_CONVERTER)
    missing = []
    for folder in model_config_dirs():
        if folder in entries:
            continue
        files = [os.path.relpath(f, CONFIG_ROOT) for f in config_files(folder)]
        missing += [f for f in files if f not in entries] or ([] if files else [folder])
    assert not missing, (
        f"configs/{missing} need an entry in CONFIG_FAMILIES (with a family in "
        "tools/ckpts/hf_conversion/archs/) or in NO_CONVERTER (with the reason)"
    )


@pytest.mark.parametrize(
    "family_name,entry",
    [
        (family, entry)
        for family, entries in CONFIG_FAMILIES.items()
        for entry in entries
    ],
)
def test_config_family_is_exportable(family_name, entry):
    if not os.path.exists(os.path.join(CONFIG_ROOT, entry)):
        pytest.skip(f"configs/{entry} isn't in this checkout (yet)")
    files = config_files(entry)
    assert files
    for path in files:
        cfg = NeoXConfig.from_yaml(path)
        family = get_family(family_name)
        family.validate_config(cfg)
        hf_config = family.to_hf_config(cfg, vocab_size=1024, head=Head.CAUSAL_LM)
        assert hf_config.num_hidden_layers == cfg.num_layers, path


def test_qwen2_exports_missing_qkv_biases_as_zeros(tmp_path):
    from tools.ckpts.hf_conversion import hf_to_neox_modules, neox_to_hf_state_dict

    model = make_hf_model("qwen2-gqa-tied")
    neox_args, modules = hf_to_neox_modules(
        model.config, model.state_dict(), get_family("qwen2")
    )
    for idx, ranks in modules.items():  # drop the q/k/v biases NeoX won't have
        ranks[0].pop("attention.query_key_value.bias", None)
    ckpt.write_checkpoint(str(tmp_path), modules, tp_size=1)
    neox_args["use_bias_in_attn_linear"] = "none"
    _, hf_state = neox_to_hf_state_dict(
        str(tmp_path / "global_step0"), NeoXConfig(neox_args), get_family("qwen2")
    )
    assert not hf_state["model.layers.0.self_attn.k_proj.bias"].any()


def test_qwen3_shared_qk_norm_exports_to_both_norms(tmp_path):
    from tools.ckpts.hf_conversion import hf_to_neox_modules, neox_to_hf_state_dict

    model = make_hf_model("qwen3-gqa")
    neox_args, modules = hf_to_neox_modules(
        model.config, model.state_dict(), get_family("qwen3")
    )
    for idx, ranks in modules.items():  # NeoX stores a shared norm under both names
        if "attention.q_layernorm.scale" in ranks[0]:
            ranks[0]["attention.k_layernorm.scale"] = ranks[0][
                "attention.q_layernorm.scale"
            ]
    ckpt.write_checkpoint(str(tmp_path), modules, tp_size=1)
    neox_args["qk_norm_separate"] = False
    _, hf_state = neox_to_hf_state_dict(
        str(tmp_path / "global_step0"), NeoXConfig(neox_args), get_family("qwen3")
    )
    assert torch.equal(
        hf_state["model.layers.1.self_attn.q_norm.weight"],
        hf_state["model.layers.1.self_attn.k_norm.weight"],
    )


def test_decoupled_head_dim_is_written_only_when_needed():
    from tools.ckpts.hf_conversion import hf_to_neox_modules

    model = make_hf_model("qwen3-decoupled-head-dim")
    neox_args, modules = hf_to_neox_modules(
        model.config, model.state_dict(), get_family("qwen3")
    )
    assert neox_args["head_dim"] == 16
    # [Q; K; V] widths: 4 heads and 2 KV heads of 16, in a 32-wide model
    assert modules[2][0]["attention.query_key_value.weight"].shape == (64 + 32 + 32, 32)
    assert modules[2][0]["attention.dense.weight"].shape == (32, 64)

    coupled = make_hf_model("qwen3-gqa")  # head_dim 8 = 32 / 4
    neox_args, _ = hf_to_neox_modules(
        coupled.config, coupled.state_dict(), get_family("qwen3")
    )
    assert "head_dim" not in neox_args  # keeps such configs valid without #1436


@pytest.mark.parametrize("family_name", ["neox", "qwen2", "olmo"])
def test_classes_without_head_dim_reject_a_decoupled_one(family_name):
    cfg = dict(
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        head_dim=16,
        pos_emb="rotary",
        no_weight_tying=True,
    )
    if family_name == "neox":
        cfg.update(norm="layernorm", activation="gelu")
    else:
        cfg.update(
            norm="non_parametric_layernorm" if family_name == "olmo" else "rmsnorm",
            activation="swiglu",
            intermediate_size=3 * 44,
            use_bias_in_attn_linear="qkv" if family_name == "qwen2" else "none",
            use_bias_in_mlp=False,
        )
    with pytest.raises(UnsupportedConfigError, match="head_dim=16"):
        get_family(family_name).validate_config(NeoXConfig(cfg))


def test_olmo_pipeline_checkpoint_has_files_for_weightless_norms(tmp_path):
    model = make_hf_model("olmo-tied")
    model.save_pretrained(tmp_path / "src")
    import_from_hf(
        str(tmp_path / "src"),
        str(tmp_path / "pipe"),
        layout="pipeline",
        save_tokenizer=False,
    )
    files = os.listdir(tmp_path / "pipe" / "global_step0")
    assert "layer_05-model_00-model_states.pt" in files  # final norm, no weights
    assert (
        torch.load(
            tmp_path / "pipe" / "global_step0" / "layer_05-model_00-model_states.pt"
        )
        == {}
    )


# The HF-side guard: every config.json field is accounted for


@pytest.mark.parametrize("name,family", FAMILIES.items())
def test_family_lookup(name, family):
    assert get_family(name) is family
    for head in Head:
        if head == Head.SEQ_CLS and family.SEQ_CLS is None:
            with pytest.raises(UnsupportedConfigError, match="sequence-classification"):
                hf_class_name(family, head)
            continue
        model_class = hf_class_name(family, head)
        assert get_family(model_class) is family
        config = family.HF_CONFIG(architectures=["UnknownModel", model_class])
        assert family_for_hf_config(config) is family


def test_unknown_architecture_has_no_fallback():
    with pytest.raises(KeyError, match="UnknownModel"):
        get_family("UnknownModel")
    with pytest.raises(KeyError, match="UnknownModel"):
        family_for_hf_config(transformers.LlamaConfig(architectures=["UnknownModel"]))


@pytest.mark.parametrize("name", FAMILIES)
def test_every_hf_config_field_is_classified(name):
    family = get_family(name)
    cls = family.HF_CONFIG.__name__
    own = hf_fields.own_fields(family.HF_CONFIG)
    declared = (
        family.HF_MAPPED_FIELDS
        | set(family.HF_INERT_FIELDS)
        | set(getattr(family, "HF_ALIASES", {}))
    )
    unclassified = sorted(own - declared)
    assert not unclassified, (
        f"{cls} has fields {unclassified} that archs/{name}.py doesn't classify. Add "
        "each to HF_MAPPED_FIELDS (from_hf_config reads it, to_hf_config writes it) or "
        "to HF_INERT_FIELDS (it can't change the weights or outputs; say why)."
    )
    phantom = sorted(declared - own - hf_fields.GENERIC_MAPPED)
    assert not phantom, (
        f"archs/{name}.py lists {phantom}, which {cls} doesn't have in transformers "
        f"{transformers.__version__}. Remove them, and their handling in to_hf_config "
        "and from_hf_config."
    )
    both = sorted(family.HF_MAPPED_FIELDS & set(family.HF_INERT_FIELDS))
    assert not both, f"archs/{name}.py lists {both} as both mapped and inert"


class Tracking:
    """Wraps an HF config and records which attributes are read."""

    def __init__(self, cfg):
        object.__setattr__(self, "_cfg", cfg)
        object.__setattr__(self, "read", set())

    def __getattr__(self, key):
        self.read.add(key)
        return getattr(self._cfg, key)


# One HF config per family, with every mapped field away from its class default
# where NeoX can represent that.
NON_DEFAULT = dict(
    vocab_size=96,
    hidden_size=32,
    num_hidden_layers=3,
    num_attention_heads=4,
    max_position_embeddings=64,
    initializer_range=0.01,
    attention_dropout=0.1,
    intermediate_size=40,
)
LLAMA_STYLE = dict(
    num_key_value_heads=2,
    rope_theta=500000.0,
    hidden_act="gelu",
)
RAW_SAMPLES = {
    "neox": (
        transformers.GPTNeoXConfig,
        dict(
            hidden_act="relu",
            hidden_dropout=0.2,
            rotary_pct=0.5,
            rotary_emb_base=20000,
            rope_scaling={"rope_type": "linear", "factor": 2.0},
            use_parallel_residual=False,
            layer_norm_eps=1e-6,
            attention_bias=False,
        ),
    ),
    "llama": (
        transformers.LlamaConfig,
        dict(
            **LLAMA_STYLE,
            head_dim=8,
            rms_norm_eps=1e-5,
            rope_scaling={"rope_type": "linear", "factor": 2.0},
            attention_bias=True,
            mlp_bias=True,
        ),
    ),
    "mistral": (
        transformers.MistralConfig,
        dict(**LLAMA_STYLE, head_dim=8, rms_norm_eps=1e-5, sliding_window=16),
    ),
    "qwen2": (
        transformers.Qwen2Config,
        dict(
            **LLAMA_STYLE,
            rms_norm_eps=1e-5,
            rope_scaling={"rope_type": "linear", "factor": 2.0},
        ),
    ),
    "qwen3": (
        transformers.Qwen3Config,
        dict(
            **LLAMA_STYLE,
            head_dim=8,
            rms_norm_eps=1e-5,
            rope_scaling={"rope_type": "linear", "factor": 2.0},
            attention_bias=True,
        ),
    ),
    "granite": (
        transformers.GraniteConfig,
        dict(
            **LLAMA_STYLE,
            rms_norm_eps=1e-5,
            rope_scaling={"rope_type": "linear", "factor": 2.0},
            attention_bias=True,
            mlp_bias=True,
            embedding_multiplier=12.0,
            attention_multiplier=0.125,
            residual_multiplier=0.22,
            logits_scaling=8.0,
        ),
    ),
    "gpt_bigcode": (
        transformers.GPTBigCodeConfig,
        dict(
            attention_dropout=0.0,  # attn_pdrop; the class default is 0.1
            resid_pdrop=0.2,
            embd_pdrop=0.3,
            activation_function="gelu",
            layer_norm_epsilon=1e-6,
            multi_query=False,
            scale_attn_weights=False,
        ),
    ),
    "olmo": (
        transformers.OlmoConfig,
        dict(
            **LLAMA_STYLE,
            rope_scaling={"type": "linear", "factor": 2.0},
            attention_bias=True,
        ),
    ),
}
# Mapped fields that only have one value NeoX can represent
ONLY_DEFAULT = {"use_sliding_window", "clip_qkv"}


def sample_hf_config(name):
    config_class, extra = RAW_SAMPLES[name]
    tie_default = hf_fields.class_defaults(config_class)["tie_word_embeddings"]
    kwargs = {**NON_DEFAULT, "tie_word_embeddings": not tie_default, **extra}
    return config_class(**config_kwargs(config_class, kwargs))


@pytest.mark.parametrize("name", FAMILIES)
def test_import_reads_exactly_the_mapped_fields(name):
    family = get_family(name)
    tracked = Tracking(sample_hf_config(name))
    family.from_hf_config(tracked)
    own = hf_fields.own_fields(family.HF_CONFIG) | hf_fields.GENERIC_MAPPED
    # vocab_size is checked against the embedding instead (hf_to_neox_modules)
    expected = (family.HF_MAPPED_FIELDS | hf_fields.GENERIC_MAPPED) - {"vocab_size"}
    read = tracked.read & own
    assert not expected - read, (
        f"archs/{name}.py lists {sorted(expected - read)} in HF_MAPPED_FIELDS, but "
        "from_hf_config never reads them: map them, or move them to HF_INERT_FIELDS."
    )
    assert not read - expected, (
        f"archs/{name}.py's from_hf_config reads {sorted(read - expected)}, which "
        "aren't in HF_MAPPED_FIELDS: add them there."
    )


@pytest.mark.parametrize("name", FAMILIES)
def test_every_mapped_field_survives_a_config_round_trip(name):
    family = get_family(name)
    hf = sample_hf_config(name)
    defaults = hf_fields.class_defaults(family.HF_CONFIG)
    mapped = family.HF_MAPPED_FIELDS | hf_fields.GENERIC_MAPPED
    for field in mapped - ONLY_DEFAULT:
        assert getattr(hf, field) != defaults[field], (
            f"RAW_SAMPLES['{name}'] leaves {field} at its default, so this test can't "
            "tell whether it's mapped: set it to another value NeoX can represent."
        )
    neox_args = config_module.to_neox_types(family.from_hf_config(hf))
    back = family.to_hf_config(NeoXConfig(neox_args), hf.vocab_size, Head.CAUSAL_LM)
    for field in mapped:
        assert getattr(back, field) == getattr(hf, field), (
            f"{field} changes from {getattr(hf, field)!r} to {getattr(back, field)!r} "
            f"through NeoX: check archs/{name}.py's from_hf_config and to_hf_config."
        )


def raw_of(name, **changes):
    raw = sample_hf_config(name).to_dict()
    raw.update(changes)
    return raw


def test_import_rejects_fields_the_hf_class_does_not_define():
    family = get_family("qwen2")
    # e.g. per-layer sliding windows, written by a newer transformers
    raw = raw_of("qwen2", layer_types=["sliding_attention", "full_attention"])
    with pytest.raises(UnsupportedConfigError, match="--ignore-hf-fields layer_types"):
        hf_fields.check_hf_config(family, raw)
    hf_fields.check_hf_config(family, raw, ignore=["layer_types"])


def test_qwen2_import_accepts_disabled_multimodal_rope():
    family = get_family("qwen2")
    hf_fields.check_hf_config(family, raw_of("qwen2", use_mrope=False))
    for unsupported in (True, 0):
        raw = raw_of("qwen2", use_mrope=unsupported)
        with pytest.raises(UnsupportedConfigError, match="use_mrope"):
            hf_fields.check_hf_config(family, raw)
        hf_fields.check_hf_config(family, raw, ignore=["use_mrope"])


def test_olmo_import_accepts_legacy_single_partition():
    family = get_family("olmo")
    hf_fields.check_hf_config(family, raw_of("olmo", pretraining_tp=1))
    for unsupported in (2, True, 1.0):
        with pytest.raises(UnsupportedConfigError, match="pretraining_tp"):
            hf_fields.check_hf_config(
                family, raw_of("olmo", pretraining_tp=unsupported)
            )


def test_import_rejects_an_alias_that_disagrees():
    family = get_family("neox")
    # a newer GPTNeoXConfig saves rope_theta; 4.51.3 would overwrite it with 10000
    raw = raw_of("neox", rope_theta=500000)
    del raw["rotary_emb_base"]
    with pytest.raises(UnsupportedConfigError, match="rope_theta"):
        hf_fields.check_hf_config(family, raw)
    hf_fields.check_hf_config(family, raw_of("neox", rope_theta=20000))  # agrees: fine


@pytest.mark.parametrize(
    "change",
    [
        {"pruned_heads": {"0": [1]}},
        {"is_encoder_decoder": True},
        {"add_cross_attention": True},
    ],
)
def test_import_rejects_structural_generic_fields(change):
    with pytest.raises(UnsupportedConfigError, match=next(iter(change))):
        hf_fields.check_hf_config(get_family("llama"), raw_of("llama", **change))


def test_import_rejects_another_model_type():
    with pytest.raises(UnsupportedConfigError, match="model_type 'mistral'"):
        hf_fields.check_hf_config(get_family("llama"), raw_of("mistral"))


# An HF value each family must refuse on import (optional for a new family)
BAD_HF_VALUES = {
    "neox": dict(hidden_act="quick_gelu"),
    "llama": dict(rope_scaling={"rope_type": "dynamic", "factor": 2.0}),
    "mistral": dict(hidden_act="tanh"),
    "qwen2": dict(use_sliding_window=True),
    "qwen3": dict(use_sliding_window=True),
    "olmo": dict(clip_qkv=8.0),
    "granite": dict(hidden_act="tanh"),
    "gpt_bigcode": dict(activation_function="tanh"),
}


@pytest.mark.parametrize("name", sorted(BAD_HF_VALUES))
def test_import_rejects_hf_values_neox_cannot_represent(name):
    from tools.ckpts.hf_conversion import hf_to_neox_modules

    bad = BAD_HF_VALUES[name]
    model = make_hf_model(
        next(m for m, (c, _) in MODELS.items() if c is get_family(name).HF_CONFIG)
    )
    for key, value in bad.items():
        setattr(model.config, key, value)
    with pytest.raises(UnsupportedConfigError):
        hf_to_neox_modules(model.config, model.state_dict(), get_family(name))


def test_import_rejects_vocab_size_that_disagrees_with_the_embedding():
    from tools.ckpts.hf_conversion import hf_to_neox_modules

    model = make_hf_model("llama-mha")
    model.config.vocab_size = 70
    with pytest.raises(UnsupportedConfigError, match="vocab_size=70"):
        hf_to_neox_modules(model.config, model.state_dict(), get_family("llama"))


def test_import_from_disk_checks_the_raw_config_json(tmp_path):
    import json

    model = make_hf_model("llama-mha")
    model.save_pretrained(tmp_path / "src")
    path = tmp_path / "src" / "config.json"
    raw = json.loads(path.read_text())
    raw.update(
        is_llama_config=True, rope_interleaved=False
    )  # as in SmolLM2's config.json
    path.write_text(json.dumps(raw))
    with pytest.raises(UnsupportedConfigError, match="is_llama_config"):
        import_from_hf(
            str(tmp_path / "src"), str(tmp_path / "neox"), save_tokenizer=False
        )
    import_from_hf(
        str(tmp_path / "src"),
        str(tmp_path / "neox"),
        save_tokenizer=False,
        ignore_hf_fields=["is_llama_config", "rope_interleaved"],
    )


def test_import_rejects_kv_heads_that_do_not_divide_the_heads():
    from tools.ckpts.hf_conversion import hf_to_neox_modules

    # Qwen3Config defaults to 8 KV heads, which 4 query heads can't use
    model = make_hf_model("qwen3-gqa", num_key_value_heads=8)
    with pytest.raises(UnsupportedConfigError, match="8 KV heads for 4"):
        hf_to_neox_modules(model.config, model.state_dict(), get_family("qwen3"))


@pytest.mark.parametrize("name", FAMILIES)
def test_every_family_has_test_models_and_a_config_sample(name):
    family = get_family(name)
    models = [m for m, (cls, _) in MODELS.items() if cls is family.HF_CONFIG]
    assert models, (
        f"Add a tiny {family.HF_CONFIG.__name__} to MODELS in this file, so the "
        "round-trip tests (HF -> NeoX -> HF, TP 1 and 2, both layouts) cover the family."
    )
    assert name in RAW_SAMPLES, (
        f"Add '{name}' to RAW_SAMPLES in this file: a {family.HF_CONFIG.__name__} "
        "with every field in HF_MAPPED_FIELDS set away from its default."
    )
