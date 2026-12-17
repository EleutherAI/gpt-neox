# NeoX ⇄ Hugging Face conversion

One standalone file per HF model class. Each covers both import and export,
using a shared core that handles checkpoints and tensor parallelism.

```
hf_conversion/
  config.py       NeoX config reader, and the NeoX-side guard
  hf_fields.py    the HF-side guard: every config.json field accounted for
  spec.py         Param / Shard / codecs, the ArchSpec interface, the registry
  checkpoint.py   NeoX checkpoint read/write (sequential and pipeline layouts), TP merge/split
  convert.py      export (NeoX -> HF) and import (HF -> NeoX) for any spec
  cli.py          command line (also: tools/ckpts/hf_convert.py)
  archs/          one standalone file per HF class (plus its ForSequenceClassification head)
    llama.py      LlamaForCausalLM: the reference spec, copy it to start a new one
    mistral.py    MistralForCausalLM
    qwen2.py      Qwen2ForCausalLM
    qwen3.py      Qwen3ForCausalLM
    olmo.py       OlmoForCausalLM
    gpt_neox.py   GPTNeoXForCausalLM
    _layout.py    NeoX's own weight layout (QKV packing, gated MLP, ...) as Params
    _common.py    small config-mapping helpers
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

## Checking a conversion on a real model

`tools/ckpts/verify_hf_conversion.py` checks a conversion end to end on a
real model and real text. It's a standalone script: it isn't part of the
test suite and doesn't run in CI, so run it by hand on the hardware the
model needs.

```bash
# Import: an HF model -> NeoX, at TP 1 and 2, in both checkpoint layouts
python tools/ckpts/verify_hf_conversion.py --hf-model Qwen/Qwen2.5-0.5B \
    --data hf:wikitext:wikitext-2-raw-v1:test --tp 1 2

# Export: your NeoX checkpoint -> HF
python tools/ckpts/verify_hf_conversion.py --architecture llama \
    --neox-checkpoint checkpoints/global_step1000 --neox-config configs/my_model.yml \
    --tokenizer meta-llama/Llama-3.2-1B --data my_eval_text.jsonl
```

It runs two checks on `--num-sequences` sequences of `--seq-length` tokens
of `--data`: a text file, a `.jsonl` file, `hf:NAME[:CONFIG[:SPLIT]]` (needs
`datasets`), or `sample` (this repo's README, for an offline smoke test).

- **roundtrip:** HF → NeoX → HF (or NeoX → HF → NeoX → HF for export).
  Every weight must come back bit-identical, and so must the logits.
- **neox:** loads the NeoX checkpoint into NeoX's own model code and runs it
  next to the HF model on the same tokens. It reports the largest and mean
  logit difference, top-1 agreement, each model's loss and the KL divergence.
  This catches what a round trip can't: a mapping that's wrong in both
  directions, such as swapped MLP halves, still round-trips exactly. It needs
  NeoX's training environment (DeepSpeed etc.) and starts one process per
  tensor-parallel rank, one GPU each on GPUs.

It prints a table, writes a JSON report (`--report`) and exits 1 if a check
fails; the converted checkpoints and worker logs are then kept for
inspection. `--dtype` sets every model's precision. The default, fp32, is
the strictest check. In bf16 and fp16 the `neox` check's thresholds
(`--min-top1`, `--max-loss-diff`) loosen, and top-1 agreement only counts
tokens whose top two logits differ by more than `--top1-margin`, since
near-ties can flip on rounding alone. NeoX applies sliding windows
only with flash attention, so for models like Mistral pass
`--neox-attention flash` or keep `--seq-length` within the window.

## How a spec works

A spec describes one HF class in five parts, all written out in its own
file. Specs are standalone on purpose: a reader sees everything about a
class in one place, and changing one class can't change another. The price
is some repetition between files, and the tests make that repetition safe.

1. **Which HF class:** `name` (the `--architecture` name), `hf_model_type`,
   `hf_config_class`, `causal_lm_class`, `seq_cls_class`.
2. **NeoX side:** `handled_args` lists the guarded NeoX args the spec reads,
   and `validate()` rejects values the HF class can't hold.
3. **HF side:** every field of the HF config class goes in
   `hf_mapped_fields` (read on import, written on export) or
   `hf_inert_fields` (can't change the weights or outputs, with the reason).
4. **Config mapping:** `to_hf_config()` (export) and `from_hf_config()`
   (import) set and read exactly the mapped fields.
5. **Weights:** `param_map()` lists every weight, NeoX name next to HF name.

Weights are mapped on **whole tensors**; tensor-parallel shards never appear
in a spec. Each `Param` names the NeoX key, the HF key(s), how NeoX shards it
(`Shard`) and a codec between the merged NeoX tensor and the HF tensor(s).
The helpers in `archs/_layout.py` build the `Param`s for NeoX's own layout,
so a spec only supplies HF names:

```python
layout.qkv(cfg, "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight")
layout.attention_out("self_attn.o_proj.weight")
layout.gated_mlp(cfg, up="mlp.up_proj.weight", gate="mlp.gate_proj.weight", down="mlp.down_proj.weight")
layout.rmsnorm("input_layernorm", "input_layernorm.weight")
zeros("self_attn.o_proj.bias", [hidden], reason)  # HF has it, NeoX doesn't: export zeros
```

`layout.qkv` knows that NeoX packs Q, K and V per tensor-parallel rank, as
[Q_r; K_r; V_r] with GQA and interleaved per head without it. `layout.gated_mlp`
knows that NeoX's `linear1` holds [up; gate]. The core merges and splits the
shards, and runs the same table in reverse for an import.

## Adding an architecture

1. **Copy `archs/llama.py`** to `archs/<family>.py`, and add the module to
   the import in `archs/__init__.py`. Rename the class and set the five
   class-identity fields for the new HF class.
2. **Run `pytest tests/unit/test_hf_conversion.py`.** The tests pick up every
   registered spec and say what's missing, for example:
   - `HeliumConfig has fields [...] that archs/helium.py doesn't classify`
   - `archs/helium.py lists ['rope_scaling'], which HeliumConfig doesn't have`
   - `Add a tiny HeliumConfig to MODELS in this file`
   - `Add 'helium' to RAW_SAMPLES in this file`
3. **Change what differs from Llama.** Compare the two HF modeling files and
   go through each part above: norms, biases, extra weights (e.g. QK-norm),
   config fields, and values NeoX can't represent. The module docstrings of
   `mistral.py`, `qwen2.py`, `qwen3.py` and `olmo.py` list how each differs
   from Llama, and they make good examples. A class whose layout isn't like
   Llama's (fused QKV, ungated MLP, LayerNorm) can start from `gpt_neox.py`.
4. **Add test data** in `tests/unit/test_hf_conversion.py`: a tiny model in
   `MODELS` (it's then round-tripped HF → NeoX → HF at TP 1 and 2, in both
   layouts, with exact weights and logits), a config in `RAW_SAMPLES` with
   every mapped field away from its default, and optionally an HF value
   NeoX can't represent in `BAD_HF_VALUES`. If configs for the model live
   in `configs/`, add their folder to `CONFIG_FAMILIES`.
5. **Optionally check against NeoX's own model code:** load an imported
   checkpoint into NeoX and compare its logits with HF's on the same input.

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
