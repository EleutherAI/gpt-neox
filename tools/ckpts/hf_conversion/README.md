# NeoX ⇄ Hugging Face conversion

One module per HF model family. Each module covers both import and export,
using a shared core that handles checkpoints and tensor parallelism.

```
hf_conversion/
  config.py       NeoX config reader, and the NeoX-side guard
  hf_fields.py    the HF-side guard: every config.json field accounted for
  spec.py         Param / Shard / codecs, the ArchSpec base class, the registry
  checkpoint.py   NeoX checkpoint read/write (sequential and pipeline layouts), TP merge/split
  convert.py      export (NeoX -> HF) and import (HF -> NeoX) for any spec
  cli.py          command line (also: tools/ckpts/hf_convert.py)
  archs/          one file per HF class (plus its ForSequenceClassification head)
    _dense_decoder.py  DenseDecoderSpec: base for Llama-layout classes
    gpt_neox.py   GPTNeoXForCausalLM
    llama.py      LlamaForCausalLM    (DenseDecoderSpec)
    mistral.py    MistralForCausalLM  (DenseDecoderSpec)
    qwen2.py      Qwen2ForCausalLM    (DenseDecoderSpec)
    qwen3.py      Qwen3ForCausalLM    (DenseDecoderSpec)
    olmo.py       OlmoForCausalLM     (DenseDecoderSpec)
```

Conversion needs only `torch`, `transformers` and `pyyaml`. It doesn't import
`megatron`, so DeepSpeed doesn't need to be installed.

## Usage

```bash
# NeoX checkpoint -> HF
python tools/ckpts/hf_convert.py export --architecture llama \
    --config configs/my_model.yml --input_dir checkpoints/global_step1000 \
    --output_dir hf_model

# HF -> NeoX: writes <out>/global_step0/, <out>/latest and <out>/neox_config.yml
python tools/ckpts/hf_convert.py import --model meta-llama/Llama-3.2-1B \
    --output_dir checkpoints/llama32_1b --tp 2 --layout sequential

python tools/ckpts/hf_convert.py list
```

Import picks the spec from `config.json`'s `architectures`. The checkpoint it
writes holds weights only, so the generated config sets `finetune: true`.
`make_vocab_size_divisible_by` is chosen so NeoX's padded vocab is exactly
the HF embedding size.

## How a spec works

A spec says how one HF family's parameters correspond to NeoX's, on **whole
tensors**. Tensor-parallel shards never appear in a spec. Each `Param` names
the NeoX key, the HF key(s), how NeoX shards it (`Shard`) and a codec between
the merged NeoX tensor and the HF tensor(s):

```python
column("attention.query_key_value.weight",
       ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
       parts=(hidden, kv, kv))            # GQA: each rank holds [Q_r; K_r; V_r]
row("attention.dense.weight", "self_attn.o_proj.weight")
replicated("input_layernorm.scale", "input_layernorm.weight")
zeros("self_attn.o_proj.bias", [hidden])  # HF has it, NeoX doesn't: export zeros
```

The core merges and splits shards from the `Shard` kind. With `parts` set, it
handles NeoX's per-rank packing, which is what makes GQA and gated-MLP
conversion awkward to write by hand. Because codecs work on merged tensors,
an import (HF → NeoX) is the same table run in reverse.

## Adding an architecture

1. Create `archs/<family>.py` for **one** HF class, with an `@register`ed
   spec, and import it in `archs/__init__.py`.
   - If the class has Llama's layout (separate q/k/v/o projections, a gated
     MLP), subclass `DenseDecoderSpec` and set its switches: `norm`,
     `attention_bias` (`"flag"`, `"qkv"` or `"none"`), `mlp_bias`, `qk_norm`,
     `sliding_window`, `has_head_dim`, `has_rope_scaling`. For example,
     `mistral.py` is four switches, and `olmo.py` uses the hooks for its
     `clip_qkv` field. Specs never subclass another model's spec, so changing
     one class can't silently change another.
   - Otherwise subclass `ArchSpec` (see `gpt_neox.py`).
2. List in `handled_args` every guarded NeoX arg your spec reads. Reject
   values the HF class can't hold in `validate()`. (`DenseDecoderSpec`
   derives both from the switches.)
3. Classify every field of the HF config class: `hf_mapped_fields` (read on
   import, written on export), `hf_inert_fields` (can't change the weights or
   the forward pass, with the reason) or `hf_aliases`. Tests fail until every
   field is classified, and again whenever a transformers upgrade adds one.
4. Add the class to `MODELS` and `RAW_SAMPLES` in
   `tests/unit/test_hf_conversion.py`. The tests then round-trip models
   (HF → NeoX → HF at TP 1 and 2, both layouts, exact weights and logits)
   and configs (every mapped field set away from its default). If configs for
   it live in `configs/`, add their folder to `CONFIG_FAMILIES` there.

## Which configs export to which class

`test_every_config_family_has_a_converter_decision` makes every folder in
`configs/` either map to a spec or say why it has none, so a new config
family fails CI until that's decided.

| HF class | `--architecture` | configs/ |
|---|---|---|
| GPTNeoXForCausalLM | `neox` | pythia |
| LlamaForCausalLM | `llama` | amber, comma_v0_1, deepseek_coder, deepseek_llm, k2, k2_v2, llama, llama2, llama3, llama3_1, llama3_2, llemma, sarvam1, sarvam1_v0_5, smollm, smollm2 |
| MistralForCausalLM | `mistral` | codestral, mistral, mistral_large_2, mistral_small, mistral_v0_2, mistral_v0_3 |
| Qwen2ForCausalLM | `qwen2` | qwen1, qwen1_5, qwen2, qwen2_5 |
| Qwen3ForCausalLM | `qwen3` | none yet |
| OlmoForCausalLM | `olmo` | olmo |

### No spec yet

- **crystalcoder, pharia_1**: their HF checkpoints use remote code
  (`CrystalCoderLMHeadModel`, `PhariaForCausalLM`), not a transformers class.
- **ministral_3, devstral_2**: `Ministral3ForCausalLM` needs transformers v5;
  NeoX pins 4.51.3.
- **Qwen1's original checkpoints** use remote code too. Qwen1-shaped NeoX
  models export to `Qwen2ForCausalLM`, which has the same architecture.
- **Qwen2MoeForCausalLM, Qwen3MoeForCausalLM**: NeoX's MoE can't represent
  them. Its top-k router doesn't renormalize the chosen experts' weights
  (Qwen3-MoE does), and it has no gated shared expert (Qwen2-MoE has one).

### `head_dim` (pending EleutherAI/gpt-neox#1436)

Some checkpoints decouple the attention head width from `hidden_size /
heads`: Qwen3 0.6B, 4B and 32B, and Mistral Small 3, for example. Import
writes `head_dim` into the NeoX config only for these, so other configs
don't depend on the arg. Training or running such a model needs #1436.
Export handles `head_dim` for classes with a `head_dim` field (Llama,
Mistral, Qwen3), and the other classes refuse a decoupled one. `head_dim`
is listed in `config.py`'s `PENDING_ARGS`; once #1436 merges, a test fails
until it's removed from that list.

## The guards: unsupported features fail loudly

A converter that drops a setting it doesn't understand produces a model that
loads fine but computes something else. The old Llama export dropped MLP
biases, for example. These converters check both sides instead.

**NeoX side (`config.py`).** Every field of `NeoXArgsModel` is assumed to
change the forward pass, unless `config.py` lists it as not affecting the
math, as depending on another arg, or as handled by the core for every
architecture. Any remaining arg must be in the spec's `handled_args` or be
at its default. So **a new NeoX model arg blocks every export as soon as
it's added**, until a spec handles it or `config.py` classifies it.

**HF side (`hf_fields.py`).** Import checks the raw `config.json`. It doesn't
check the config object, because HF constructors can overwrite fields:
`GPTNeoXConfig` sets `rope_theta` from `rotary_emb_base`. Import fails if
`config.json`:
- sets a field the installed HF config class doesn't define, for instance
  one written by a newer transformers (per-layer `layer_types` sliding
  windows) or a conversion tool (SmolLM2's `rope_interleaved`). After
  checking such a field doesn't change the model, accept it with
  `--ignore-hf-fields NAME ...`;
- sets a structural generic field (`pruned_heads`, cross-attention,
  encoder-decoder);
- has an alias that disagrees with the field the class computes with;
- has a value NeoX can't represent (an unsupported activation, RoPE scaling
  type or sliding-window scheme, OLMo's `clip_qkv`, a decoupled `head_dim`);
- has a `vocab_size` that doesn't match its embedding, or more than one
  label on a reward head.

**Weights.** Export fails if the checkpoint holds a weight the spec doesn't
map, or if the HF class expects one the spec didn't fill. Import fails if
the HF model has a weight the spec doesn't map.

## Status and plan

- Covered: GPT-NeoX (including parallel residual and every bias option),
  Llama (MHA/GQA, attention and MLP biases, `qkv`-only bias, gated
  SiLU/GELU/ReLU, linear and llama3 RoPE scaling), Mistral (sliding window),
  Qwen2 (Q/K/V biases), Qwen3 (per-head QK RMSNorm, every size with #1436),
  OLMo (weightless LayerNorm), decoupled `head_dim` (#1436), reward-model heads, tied and untied embeddings, TP of any size
  that divides the head counts, sequential and pipeline layouts, and legacy
  and Transformer Engine parameter names.
- Exports match `convert_neox_to_hf.py` tensor for tensor
  (`test_matches_convert_neox_to_hf`).
- The old scripts are unchanged. Next step: make `convert_neox_to_hf.py` and
  `convert_hf_llama_to_neox.py` thin wrappers over this package, then
  deprecate them.
