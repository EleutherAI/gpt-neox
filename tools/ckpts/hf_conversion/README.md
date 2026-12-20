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
    llama.py       LlamaForCausalLM: the reference spec, copy it to start a new one
    mistral.py     MistralForCausalLM
    qwen2.py       Qwen2ForCausalLM
    qwen3.py       Qwen3ForCausalLM
    olmo.py        OlmoForCausalLM
    granite.py     GraniteForCausalLM (Granite 3.x, dense Granite 4.x)
    gpt_neox.py    GPTNeoXForCausalLM
    gpt_bigcode.py GPTBigCodeForCausalLM (Granite Code 20B/34B)
    _layout.py     NeoX's own weight layout (QKV packing, gated MLP, ...) as Params
    _common.py     small config-mapping helpers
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
    --output_dir checkpoints/llama32_1b --tp 2 --layout sequential --precision fp32

python tools/ckpts/hf_convert.py list
```

Import picks the spec from `config.json`'s `architectures`. The checkpoint it
writes holds weights only, so the generated config sets `finetune: true`.
`make_vocab_size_divisible_by` is chosen so NeoX's padded vocab is exactly
the HF embedding size.

## Comparing generation logits

Use the HF model and its corresponding NeoX checkpoint. The NeoX YAML must
specify the checkpoint `load` directory and tokenizer. For the TP-2 import
shown above, run these two commands from the repository root.

```bash
python tools/ckpts/verify_hf_conversion.py hf \
    --hf-model meta-llama/Llama-3.2-1B --prompt "The capital of France is" \
    --dtype float32 --max-new-tokens 8 --output hf_logits.pt

torchrun --standalone --nproc-per-node=2 tools/ckpts/verify_hf_conversion.py neox \
    --neox-config checkpoints/llama32_1b/neox_config.yml \
    --reference hf_logits.pt --output neox_logits.pt
```

The first command runs greedy HF generation and saves the prompt IDs, generated IDs
and raw logits for every decode step. The second loads the checkpoint through NeoX's
inference setup, passes the saved prompt IDs to `stream_tokens`, and saves NeoX's
generated IDs and logits before comparing. Each logits tensor has shape
`[generated tokens, vocabulary size]`. Both runs use the same token budget and EOS IDs.
The verifier sets `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0` before importing PyTorch in
the HF process and every NeoX worker. This also applies to dataset sweeps.

A passing comparison requires the same greedy tokens and finite logits that match
within `--atol` (default `0.1`, zero relative tolerance). A mismatch exits nonzero
and leaves both files available. If the greedy tokens diverge, only logits up
to and including the first differing token have a common input prefix.
Use the same precision in both runs. Set the process count to
`model_parallel_size * max(1, pipe_parallel_size)` for one data-parallel replica.
For older Llama imports with no end-of-document ID, set `tokenizer_eod_token` in
the NeoX YAML to the source tokenizer's EOS string.

### Running a dataset sweep

```bash
python tools/ckpts/sweep_hf_conversion.py \
    --hf-model meta-llama/Llama-3.2-1B \
    --dataset wikitext --dataset-config wikitext-2-raw-v1 --split test \
    --num-samples 100 --max-prompt-tokens 128 --max-new-tokens 8 \
    --topologies '[[1,0],[1,1],[1,2],[2,0],[2,1]]' \
    --output-dir logs/wikitext-sweep
```

Each pair is `[tensor_parallel_size, pipeline_parallel_size]`. The launcher
saves the HF reference once, runs the pairs in array order, and writes one
`report.md` in the output directory. The report links to per-row measurements
and lists failures by their original, zero-based dataset row. A token mismatch
still allows the remaining rows and topologies to run. The launcher exits
nonzero if any comparison or worker fails.

The HF stage takes the first nonblank text rows in split order. Use
`--text-field` for datasets with a column other than `text`. The launcher
inherits `HF_HOME` from the environment.
The output holds one `.pt` file per sample per backend and topology.
Converted checkpoints use temporary storage under `TMPDIR` for the sweep.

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

1. **Copy `archs/llama.py`** (or, for a LayerNorm model with learned
   positions and a plain MLP, `archs/gpt_bigcode.py`) to `archs/<family>.py`, and add the module to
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
family fails CI until that's decided. An entry is a folder, or a single
file when a folder's configs map to different classes (`granite_code`).

| HF class | `--architecture` | configs/ |
|---|---|---|
| GPTNeoXForCausalLM | `neox` | pythia |
| LlamaForCausalLM | `llama` | amber, comma_v0_1, deepseek_coder, deepseek_llm, granite (7B)\*, granite_code/3B, 8B\*, k2, k2_v2, llama, llama2, llama3, llama3_1, llama3_2, llemma, sarvam1, sarvam1_v0_5, smollm, smollm2 |
| MistralForCausalLM | `mistral` | codestral, mistral, mistral_large_2, mistral_small, mistral_v0_2, mistral_v0_3 |
| Qwen2ForCausalLM | `qwen2` | qwen1, qwen1_5, qwen2, qwen2_5 |
| Qwen3ForCausalLM | `qwen3` | none yet |
| OlmoForCausalLM | `olmo` | olmo |
| GraniteForCausalLM | `granite` | granite3, granite3_1, granite3_3, granite4\*\*, granite4_1\*\* (all \*) |
| GPTBigCodeForCausalLM | `gpt_bigcode` | granite_code/20B, 34B\* |

\* From the open Granite configs PR (aflah02/gpt-neox:granite_configs). Their
tests skip until those configs are in the checkout. Granite 3.x and 4.x
need the args from open PRs listed below.

\*\* The dense Granite 4.x checkpoints on the Hub use
`GraniteMoeHybridForCausalLM`, which transformers 4.51 doesn't have. Built
with attention layers only and no experts, that class computes exactly what
`GraniteForCausalLM` does, so these export to `GraniteForCausalLM` and load
with the pinned transformers.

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
- **GraniteMoeForCausalLM, GraniteMoeSharedForCausalLM** (Granite 3.0/3.1
  MoE): same router difference; these softmax over the chosen experts only.
- **GraniteMoeHybridForCausalLM with Mamba layers** (Granite 4.0-H): needs
  newer transformers, and mixes Mamba2 and attention layers.

### Args from open PRs

Some architectures need NeoX args that are in open PRs. `config.py` lists
them in `PENDING_ARGS`, so the guards know them before they exist. Once a PR
merges, `test_every_listed_arg_is_a_real_neox_arg` fails until the arg is
removed from that list.

| NeoX arg | PR | Used by |
|---|---|---|
| `head_dim` | EleutherAI/gpt-neox#1436 | Llama, Mistral, Qwen3 with a decoupled head width (Qwen3 0.6B/4B/32B, Mistral Small 3) |
| `embedding_multiplier` | aflah02/gpt-neox:embedding_multiplier | Granite (`embedding_multiplier`) |
| `attention_softmax_scale` | EleutherAI/gpt-neox#1535 | Granite (`attention_multiplier`), GPT-BigCode with `scale_attn_weights: false` |
| `output_logit_scale` | EleutherAI/gpt-neox#1542 | Granite (`1 / logits_scaling`) |

Import writes a pending arg into the NeoX config only when it differs from
NeoX's default, so configs that don't need it don't depend on the PR.
Export refuses a pending arg set away from its default unless the class
can represent it. A decoupled `head_dim`, for example, only exports to
classes with a `head_dim` field (Llama, Mistral, Qwen3).

Granite's `residual_multiplier` maps to `residual_branch_multiplier`, which
is already in NeoX. `logits_scaling` round-trips exactly for powers of two
(4, 8 and 16 in Granite 3.x). For other values (10 in Granite 4.x 3B),
`1 / (1 / x)` and HF's division vs NeoX's multiplication can differ in the
last bit.

### GELU: exact, or the tanh approximation

NeoX's `activation: gelu` is the exact GELU, unless `bias_gelu_fusion` is
on: the fused kernel computes the tanh approximation. So the guard treats
`bias_gelu_fusion` as changing the model whenever `activation` is `gelu`
(other activations ignore it). The plain-MLP classes export it as HF's tanh
GELU, `gelu_fast` for GPT-NeoX (identical to NeoX's kernel) and
`gelu_pytorch_tanh` for GPT-BigCode (as Granite Code 34B uses). Import maps
`gelu_fast`, `gelu_new` and `gelu_pytorch_tanh` to `gelu` with
`bias_gelu_fusion: true`.

The Pythia configs turn the fusion on, so a NeoX-trained Pythia checkpoint
exports with `hidden_act: gelu_fast`. EleutherAI's Pythia uploads on the Hub
say `gelu`, which differs by up to about 5e-4 per activation.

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
  OLMo (weightless LayerNorm), Granite (embedding, attention, residual and
  logit multipliers), GPT-BigCode (multi-query attention, learned positions,
  LayerNorm, exact and tanh GELU, unscaled attention), decoupled `head_dim`
  (#1436), reward-model heads, tied and untied embeddings, TP of any size
  that divides the head counts, sequential and pipeline layouts, and legacy
  and Transformer Engine parameter names.
- Exports match `convert_neox_to_hf.py` tensor for tensor
  (`test_matches_convert_neox_to_hf`).
- The old scripts are unchanged. Next step: make `convert_neox_to_hf.py` and
  `convert_hf_llama_to_neox.py` thin wrappers over this package, then
  deprecate them.
