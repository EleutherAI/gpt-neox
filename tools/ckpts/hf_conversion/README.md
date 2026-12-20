# NeoX ⇄ Hugging Face conversion

Each model family has one Python module for import and export. Six families share the
Llama-style decoder layout. For a walkthrough, see [the Mistral walkthrough](#mistral-from-import-to-export)
and [adding an architecture](#adding-an-architecture).

```
hf_conversion/
  config.py       NeoX config reader, and the NeoX-side guard
  hf_fields.py    the HF-side guard: every config.json field accounted for
  weights.py      parameter mappings, sharding rules and tensor codecs
  checkpoint.py   NeoX checkpoint read/write (sequential and pipeline layouts), TP merge/split
  convert.py      export (NeoX -> HF) and import (HF -> NeoX) for any family
  cli.py          command line (also: tools/ckpts/hf_convert.py)
  archs/          one module per model family, including any supported reward head
    __init__.py    FAMILIES maps CLI names to modules and provides HF model-class lookup
    llama.py       LlamaForCausalLM
    mistral.py     MistralForCausalLM
    qwen2.py       Qwen2ForCausalLM
    qwen3.py       Qwen3ForCausalLM
    olmo.py        OlmoForCausalLM
    granite.py     GraniteForCausalLM (Granite 3.x, dense Granite 4.x)
    gpt_neox.py    GPTNeoXForCausalLM
    gpt_bigcode.py GPTBigCodeForCausalLM (Granite Code 20B/34B)
    _rotary.py     shared config and weight map for Llama-style decoders
    _layout.py     NeoX tensor layouts for embeddings, QKV, norms and heads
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

Import picks the family module from `config.json`'s `architectures`. The checkpoint it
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

## How a family module works

The converter asks the module for a config and a weight map. On import it
calls `from_hf_config`, on export it calls `to_hf_config`, and in either
direction it calls `weight_map`. The module's `validate_config` checks that
the NeoX settings fit the architecture. The converter handles checkpoint
files and tensor-parallel ranks. In Python, `get_family(name)` returns the module
for a CLI or HF model-class name, and `sorted(FAMILIES)` lists the CLI names.

### Mistral from import to export

HF's window includes the current token. NeoX's window counts the earlier
tokens, so an HF window of 8 becomes a NeoX width of 7. Both translations
live in [mistral.py](archs/mistral.py).

```python
from transformers import MistralConfig
from tools.ckpts.hf_conversion import Head, NeoXConfig, get_family

mistral = get_family("mistral")
source = MistralConfig(sliding_window=8)
cfg = NeoXConfig(mistral.from_hf_config(source))
assert cfg.get("sliding_window_width") == 7
mistral.validate_config(cfg)
restored = mistral.to_hf_config(cfg, source.vocab_size, Head.CAUSAL_LM)
assert restored.sliding_window == 8
```

Mistral sets `weight_map = rotary.llama_weights` because its HF projections
use the Llama layout. For layer zero, prefix the HF keys below with
`model.layers.0.`. The same rows apply to each layer. [Shared weight map](archs/_rotary.py)

| NeoX key | HF key or keys | How to read the mapping |
|---|---|---|
| `input_layernorm.scale` | `input_layernorm.weight` | All TP ranks hold the same RMSNorm weight. The post-attention norm follows the same convention. |
| `attention.query_key_value.weight` | `self_attn.q_proj.weight`, `self_attn.k_proj.weight`, `self_attn.v_proj.weight` | With grouped-query attention, each rank stores its slice of Q, K and V. With multi-head attention, NeoX interleaves Q, K and V per head. |
| `attention.dense.weight` | `self_attn.o_proj.weight` | Ranks split the projection along its input dimension. |
| `mlp.linear1.weight` | `mlp.up_proj.weight`, `mlp.gate_proj.weight` | Each rank stores its up slice followed by its gate slice. |
| `mlp.linear2.weight` | `mlp.down_proj.weight` | The down projection uses the same split as the attention output. |

Outside the repeated layers, `word_embeddings.weight` maps to
`model.embed_tokens.weight` and the final `norm.scale` maps to
`model.norm.weight`. An untied LM head maps `final_linear.weight` to
`lm_head.weight`. With tied embeddings, HF reuses the embedding parameter.
See the implementation of [QKV packing and head selection](archs/_layout.py).

## Adding an architecture

1. **Create `archs/<family>.py`.** Define `HF_CONFIG` as the Transformers
   config class, `CAUSAL_LM` as its model class name, and `SEQ_CLS` as the
   sequence-classification class name or `None`. Import the module in
   `archs/__init__.py` and add one `"cli_name": module` entry to `FAMILIES`.
   That entry enables CLI export and lookup by either supported HF head.
   [Family lookup](archs/__init__.py)
2. **Translate config fields in both directions.** Implement
   `from_hf_config(hf_config)` and `to_hf_config(cfg, vocab_size, head)`.
   For a Llama-style decoder, `rotary.neox_args` and `rotary.hf_args` supply
   the common fields. Write family-specific choices beside those calls.
   List the HF fields you translate in `HF_MAPPED_FIELDS` and explain any
   fields that leave the forward pass unaffected in `HF_INERT_FIELDS`.
   Optional `HF_ALIASES` and `HF_LEGACY_DEFAULTS` handle aliases and exact
   legacy values respectively. [Llama](archs/llama.py) · [OLMo](archs/olmo.py)
3. **Validate NeoX settings.** List the model fields the family maps or
   validates in `HANDLED_ARGS`. An explicitly supplied unsupported field
   raises an error even when its value equals the NeoX default.
   In `validate_config(cfg)`, call `rotary.check_config` for a Llama-style
   decoder or `check_neox_config` for a custom layout. Then check any
   family-specific limits. Check unsupported HF values in `from_hf_config`.
   [Mistral](archs/mistral.py) · [GPTBigCode](archs/gpt_bigcode.py)
4. **Set the weight map.** Use `weight_map = rotary.llama_weights` when the
   layout fits. Qwen2 supplies its own attention biases to that same function.
   For a different layout, write `weight_map(cfg, head)` and return a
   `ParamMap` with `embedding`, `layer`, `final_norm` and `head` groups.
   Put the vocabulary embedding first. Layer keys are relative to
   `hf_layer_prefix`, where `{i}` stands for the layer index. Use `column`
   for a split on dimension 0, `row` for dimension 1, `replicated` for a full
   copy per rank and `row_bias` for a row-parallel bias.
   [Qwen2](archs/qwen2.py) · [Weight definitions](weights.py)
5. **Exercise the new family.** Add a tiny HF config to `MODELS` and a
   non-default config to `RAW_SAMPLES`. Choose a KV head count divisible by
   two to exercise TP 2. Add any unsupported HF example to `BAD_HF_VALUES`.
   If the family has a directory under `configs/`, add it to `CONFIG_FAMILIES`.
   Run the commands below from the repository root. [Conversion tests](../../../tests/unit/test_hf_conversion.py)

```bash
python tools/ckpts/hf_convert.py list
python -m pytest -q tests/unit/test_hf_conversion.py
```

The round-trip tests import a tiny HF model into NeoX checkpoints at TP 1
and 2 in sequential and pipeline layouts, export back to HF, and compare
the original and reloaded HF weights and logits exactly. For a direct HF
versus NeoX inference check, use the [generation verifier](#comparing-generation-logits).

## Which configs export to which class

`test_every_config_family_has_a_converter_decision` makes every folder in
`configs/` either map to a converter or say why it has none, so a new config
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

### Families awaiting a converter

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
Export rejects explicit pending fields the target family does not support.
A decoupled `head_dim`, for example, only exports to
classes with a `head_dim` field (Llama, Mistral, Qwen3).

Granite's `residual_multiplier` maps to `residual_branch_multiplier`, which
is already in NeoX. `logits_scaling` round-trips exactly for powers of two
(4, 8 and 16 in Granite 3.x). For other values (10 in Granite 4.x 3B),
`1 / (1 / x)` and HF's division vs NeoX's multiplication can differ in the
last bit.

### GELU: exact, or the tanh approximation

NeoX's `activation: gelu` is the exact GELU, unless `bias_gelu_fusion` is
on, in which case the fused kernel computes the tanh approximation.
The gated-MLP families require `bias_gelu_fusion: false`. The plain-MLP
classes export fused GELU as HF's tanh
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

**NeoX export.** Validation checks the keys supplied across all `--config`
files before opening the checkpoint. It reports unknown top-level keys and
model fields the selected family cannot export. The message names the
target and lists the offending fields. Remove those keys from the export
config or choose a family that supports them.

For example, GPTBigCode uses learned positions. An explicit `rotary_pct: 1.0`,
`rotary_emb_base: 10000`, `rope_scaling: null`, or `rotary_proportional: false`
raises `UnsupportedConfigError`. Omitted fields inherit their NeoX defaults
without triggering this check. Known training, launcher and shared
implementation options can appear alongside the model settings.

**HF side (`hf_fields.py`).** Import checks the raw `config.json`. It doesn't
check the config object, because HF constructors can overwrite fields:
`GPTNeoXConfig` sets `rope_theta` from `rotary_emb_base`. Import fails if
`config.json`:
- sets a field the installed HF config class doesn't define, for instance
  one written by a newer transformers (per-layer `layer_types` sliding
  windows) or a conversion tool (SmolLM2's `rope_interleaved`). A family can
  accept an exact legacy default, such as OLMo's integer `pretraining_tp=1`. After
  checking such a field doesn't change the model, accept it with
  `--ignore-hf-fields NAME ...`;
- sets a structural generic field (`pruned_heads`, cross-attention,
  encoder-decoder);
- has an alias that disagrees with the field the class computes with;
- has a value NeoX can't represent (an unsupported activation, RoPE scaling
  type or sliding-window scheme, OLMo's `clip_qkv`, a decoupled `head_dim`);
- has a `vocab_size` that doesn't match its embedding, or more than one
  label on a reward head.

**Weights.** Export fails if the checkpoint holds a weight the module doesn't
map, or if the HF class expects one the module didn't fill. Import fails if
the HF model has a weight the module doesn't map.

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
