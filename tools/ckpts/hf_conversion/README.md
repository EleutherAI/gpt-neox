# NeoX ⇄ Hugging Face conversion

One module per HF model family. Each module covers both import and export,
using a shared core that handles checkpoints and tensor parallelism.

```
hf_conversion/
  config.py       NeoX config reader, and the guard against unsupported features
  spec.py         Param / Shard / codecs, the ArchSpec base class, the registry
  checkpoint.py   NeoX checkpoint read/write (sequential and pipeline layouts), TP merge/split
  convert.py      export (NeoX -> HF) and import (HF -> NeoX) for any spec
  cli.py          command line (also: tools/ckpts/hf_convert.py)
  archs/          one file per HF class (plus its ForSequenceClassification head)
    gpt_neox.py   GPTNeoXForCausalLM
    llama.py      LlamaForCausalLM
    mistral.py    MistralForCausalLM  (subclasses the Llama spec)
    qwen2.py      Qwen2ForCausalLM    (subclasses the Llama spec)
    qwen3.py      Qwen3ForCausalLM    (subclasses the Llama spec)
    olmo.py       OlmoForCausalLM     (subclasses the Llama spec)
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
   `ArchSpec` subclass, and import it in `archs/__init__.py`. If the class is
   a variant of an existing one, subclass that spec. `LlamaSpec.param_map` is
   assembled from small pieces (`layer_norm_params`, `attention_bias_params`,
   `mlp_bias_params`, `extra_layer_params`, ...), so a variant overrides only
   what differs: `qwen3.py` adds QK-norm weights, `olmo.py` removes the norm
   weights, `qwen2.py` changes the attention biases.
2. List in `handled_args` every guarded NeoX arg your spec reads. Reject
   values the HF class can't hold in `validate()`.
3. Implement `to_hf_config`, `from_hf_config` and `param_map`.
4. Add the family to `MODELS` in `tests/unit/test_hf_conversion.py`. The
   round-trip tests (HF → NeoX → HF at TP 1 and 2, both layouts, exact
   weights and logits) then cover it. If configs for it live in `configs/`,
   add their folder to `CONFIG_FAMILIES` there.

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

No spec yet:

- **crystalcoder, pharia_1**: their HF checkpoints use remote code
  (`CrystalCoderLMHeadModel`, `PhariaForCausalLM`), not a transformers class.
- **ministral_3, devstral_2**: `Ministral3ForCausalLM` needs transformers v5;
  NeoX pins 4.51.3.
- **Qwen1's original checkpoints** use remote code too. Qwen1-shaped NeoX
  models export to `Qwen2ForCausalLM`, which has the same architecture.
- **Qwen3 0.6B, 4B and 32B**: `head_dim × heads ≠ hidden_size`, which needs an
  explicit `head_dim` in NeoX first.
- **Qwen2MoeForCausalLM, Qwen3MoeForCausalLM**: NeoX's MoE can't represent
  them. Its top-k router doesn't renormalize the chosen experts' weights
  (Qwen3-MoE does), and it has no gated shared expert (Qwen2-MoE has one).

## The guard: unsupported features fail loudly

Exporting to a class that can't represent a feature used to produce a model
that loaded fine but gave wrong outputs. For example, the old Llama export
dropped MLP biases when `use_bias_in_mlp` was left at NeoX's default.
`config.py` therefore assumes every field of `NeoXArgsModel` changes the
forward pass. The exceptions are fields it lists as not affecting the math,
as depending on another arg, or as handled by the core for every
architecture. Any remaining arg must be in the spec's `handled_args` or be at
its default.

As a result, **a new NeoX model arg blocks every export as soon as it's
added**, until a spec handles it or `config.py` classifies it. A second check
covers the weights themselves. Export fails if the checkpoint holds a weight
the spec doesn't map, or if the HF class expects one the spec didn't fill.
Import fails if the HF model has a weight the spec doesn't map.

## Status and plan

- Covered: GPT-NeoX (including parallel residual and every bias option),
  Llama (MHA/GQA, attention and MLP biases, `qkv`-only bias, gated
  SiLU/GELU/ReLU, linear and llama3 RoPE scaling), Mistral (sliding window),
  Qwen2 (Q/K/V biases), Qwen3 (per-head QK RMSNorm), OLMo (weightless
  LayerNorm), reward-model heads, tied and untied embeddings, TP of any size
  that divides the head counts, sequential and pipeline layouts, and legacy
  and Transformer Engine parameter names.
- Exports match `convert_neox_to_hf.py` tensor for tensor
  (`test_matches_convert_neox_to_hf`).
- The old scripts are unchanged. Next step: make `convert_neox_to_hf.py` and
  `convert_hf_llama_to_neox.py` thin wrappers over this package, then
  deprecate them.
