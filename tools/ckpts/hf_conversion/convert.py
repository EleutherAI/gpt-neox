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

"""Convert configs and weights between NeoX checkpoints and Hugging Face models."""

import math
import os
from types import ModuleType
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import transformers
import yaml

from . import checkpoint as ckpt
from .archs import family_for_hf_config, get_family, hf_class_name
from .config import NeoXConfig, UnsupportedConfigError, to_neox_types
from .hf_fields import check_hf_config
from .weights import Head, ParamMap, Shard

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


class UnmappedWeightsError(ValueError):
    """A weight in the source model has no place in the target."""


def head_for(cfg: NeoXConfig) -> Head:
    return Head.SEQ_CLS if cfg.get("train_impl") == "rm" else Head.CAUSAL_LM


def checkpoint_dtype(cfg: NeoXConfig) -> torch.dtype:
    """The dtype NeoX trained in, from fp16/bf16/precision."""
    if (cfg.get("fp16", None) or {}).get("enabled"):
        return torch.float16
    if (cfg.get("bf16", None) or {}).get("enabled"):
        return torch.bfloat16
    return {"fp16": torch.float16, "bfloat16": torch.bfloat16}.get(
        cfg.get("precision"), torch.float32
    )


# NeoX -> HF


def neox_to_hf_state_dict(
    checkpoint_dir: str,
    cfg: NeoXConfig,
    family: ModuleType,
    head: Optional[Head] = None,
) -> Tuple[Any, Dict[str, torch.Tensor]]:
    """Convert a NeoX checkpoint to an HF config and state dict (no files written)."""
    head = head or head_for(cfg)
    family.validate_config(cfg)
    if head == Head.SEQ_CLS and not cfg.get("no_weight_tying"):
        raise UnsupportedConfigError("Reward models need no_weight_tying: true.")

    source = ckpt.NeoXCheckpoint(checkpoint_dir)
    expected_tp = cfg.get("model_parallel_size", None)
    if expected_tp and int(expected_tp) != source.tp_size:
        raise ValueError(
            f"Config says model_parallel_size={expected_tp}, but {checkpoint_dir} "
            f"has {source.tp_size} tensor-parallel ranks."
        )

    num_layers = cfg.num_layers
    pmap = family.weight_map(cfg, head)
    norm = cfg.get("norm")
    parallel_residual = bool(cfg.get("gpt_j_residual"))
    hf_state: Dict[str, torch.Tensor] = {}

    def convert_module(idx: int, params, prefix: str = "") -> None:
        ranks = [ckpt.canonicalize(s, norm) for s in source.module(idx)]
        used = set()
        for p in params:
            if p.neox is None:
                tensors = p.codec.to_hf(None)
            else:
                if any(p.neox not in r for r in ranks):
                    raise UnmappedWeightsError(
                        f"NeoX module {idx} has no '{p.neox}' (found: {sorted(ranks[0])}). "
                        "Does the config match the checkpoint?"
                    )
                full = ckpt.merge([r[p.neox] for r in ranks], p, parallel_residual)
                tensors = p.codec.to_hf(full)
                used.add(p.neox)
            for key, tensor in zip(p.hf, tensors):
                hf_state[prefix + key] = tensor
        leftover = sorted(
            k for k in ranks[0] if k not in used and not ckpt.IGNORABLE_KEY_RE.search(k)
        )
        if leftover:
            raise UnmappedWeightsError(
                f"NeoX module {idx} holds weights the {family.HF_CONFIG.model_type} export doesn't map: "
                f"{leftover}. The config probably enables a feature the HF class can't hold."
            )

    convert_module(ckpt.EMBEDDING, pmap.embedding)
    for i in range(num_layers):
        convert_module(
            ckpt.layer_module(i), pmap.layer, pmap.hf_layer_prefix.format(i=i)
        )
    convert_module(ckpt.final_norm_module(num_layers), pmap.final_norm)
    if pmap.head:
        convert_module(ckpt.head_module(num_layers), pmap.head)

    vocab_size = hf_state[pmap.embedding[0].hf[0]].shape[0]
    hf_config = family.to_hf_config(cfg, vocab_size, head)
    hf_config.architectures = [hf_class_name(family, head)]
    _check_against_hf_class(hf_config, hf_state, family, head)
    return hf_config, hf_state


def _build_meta_model(hf_config, family: ModuleType, head: Head):
    model_class = getattr(transformers, hf_class_name(family, head))
    with torch.device("meta"):
        return model_class(hf_config)


def _tied_keys(model) -> set:
    if not getattr(model.config, "tie_word_embeddings", False):
        return set()
    return set(getattr(model, "_tied_weights_keys", None) or [])


def _check_against_hf_class(
    hf_config, hf_state, family: ModuleType, head: Head
) -> None:
    """Every parameter the HF class has is filled, with the right shape, and nothing else."""
    model = _build_meta_model(hf_config, family, head)
    expected = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    for key in _tied_keys(model):
        expected.pop(key, None)
    got = {k: tuple(v.shape) for k, v in hf_state.items()}
    missing = sorted(set(expected) - set(got))
    extra = sorted(set(got) - set(expected))
    wrong = sorted(k for k in set(got) & set(expected) if got[k] != expected[k])
    if missing or extra or wrong:
        raise UnmappedWeightsError(
            f"The converted weights don't fit {hf_class_name(family, head)}: "
            f"missing={missing} extra={extra} "
            f"wrong_shape={[(k, got[k], expected[k]) for k in wrong]}"
        )


def save_hf(
    hf_config,
    hf_state: Dict[str, torch.Tensor],
    out_dir: str,
    dtype: torch.dtype,
    family: ModuleType,
    head: Head,
) -> None:
    """Write config.json and safetensors weights without materialising the model."""
    # save_pretrained records the dtype of the model's own (meta) parameters
    model = _build_meta_model(hf_config, family, head).to(dtype)
    state = {k: v.to(dtype).contiguous() for k, v in hf_state.items()}
    model.save_pretrained(out_dir, state_dict=state, safe_serialization=True)


def export_to_hf(
    checkpoint_dir: str,
    cfg: NeoXConfig,
    out_dir: str,
    architecture: str,
    dtype: Optional[torch.dtype] = None,
) -> Any:
    """Convert a NeoX checkpoint into an HF model directory. Returns the HF config."""
    family = get_family(architecture)
    head = head_for(cfg)
    hf_config, hf_state = neox_to_hf_state_dict(checkpoint_dir, cfg, family, head)
    save_hf(hf_config, hf_state, out_dir, dtype or checkpoint_dtype(cfg), family, head)
    return hf_config


# HF -> NeoX


def padded_vocab_args(vocab_size: int, tp: int) -> Tuple[int, Dict[str, Any]]:
    """Vocab padding so NeoX builds an embedding exactly as large as HF's.

    NeoX pads the tokenizer's vocab up to a multiple of
    make_vocab_size_divisible_by * model_parallel_size. Setting the divisor to
    vocab_size / tp makes the padded size equal the HF embedding size for any
    tokenizer no larger than it. If tp doesn't divide the HF size, the
    embedding gets zero rows appended.
    """
    padded = math.ceil(vocab_size / tp) * tp
    return padded, {"make_vocab_size_divisible_by": padded // tp}


def check_tp_size(cfg: NeoXConfig, tp: int) -> None:
    """NeoX gives each tensor-parallel rank whole attention heads (and KV heads)."""
    heads, kv_heads = cfg.num_heads, cfg.num_kv_heads
    if kv_heads > heads or heads % kv_heads:
        raise UnsupportedConfigError(
            f"{kv_heads} KV heads for {heads} attention heads: each KV head must "
            "serve a whole number of query heads."
        )
    if heads % tp or kv_heads % tp:
        valid = [
            n
            for n in range(1, math.gcd(heads, kv_heads) + 1)
            if heads % n == 0 and kv_heads % n == 0
        ]
        raise UnsupportedConfigError(
            f"tp={tp} can't split {heads} attention heads and {kv_heads} KV heads "
            f"evenly across ranks. Valid tensor-parallel sizes: {valid}."
        )


def hf_to_neox_modules(
    hf_config,
    hf_state: Dict[str, torch.Tensor],
    family: ModuleType,
    tp: int = 1,
    head: Head = Head.CAUSAL_LM,
    raw_config: Optional[Dict[str, Any]] = None,
    ignore_hf_fields: Sequence[str] = (),
) -> Tuple[Dict[str, Any], Dict[int, ckpt.Module]]:
    """Convert an HF config and state dict into NeoX args and per-rank modules.

    raw_config is config.json as a dict; pass it when you have it, since the
    config object may already have overwritten fields (see hf_fields.py).
    """
    check_hf_config(
        family,
        raw_config if raw_config is not None else hf_config.to_dict(),
        ignore_hf_fields,
    )
    if head == Head.SEQ_CLS and hf_config.num_labels != 1:
        raise UnsupportedConfigError(
            f"num_labels={hf_config.num_labels}: NeoX's reward head has one output."
        )
    neox_args = family.from_hf_config(hf_config)
    if head == Head.SEQ_CLS:
        # NeoX's reward head replaces the output layer, so it can't be tied
        neox_args.update(train_impl="rm", no_weight_tying=True)
    cfg = NeoXConfig(neox_args)
    family.validate_config(cfg)  # the generated config must itself be exportable
    check_tp_size(cfg, tp)

    pmap = family.weight_map(cfg, head)
    embed_key = pmap.embedding[0].hf[0]
    embed_rows = hf_state[embed_key].shape[0]
    if hf_config.vocab_size != embed_rows:
        raise UnsupportedConfigError(
            f"config.json says vocab_size={hf_config.vocab_size}, but the embedding "
            f"has {embed_rows} rows."
        )
    padded, vocab_args = padded_vocab_args(embed_rows, tp)
    neox_args.update(vocab_args)
    neox_args["model_parallel_size"] = tp
    hf_state = _pad_vocab(dict(hf_state), pmap, padded)

    parallel_residual = bool(cfg.get("gpt_j_residual"))
    used = set()
    modules: Dict[int, ckpt.Module] = {}

    def convert_module(idx: int, params, prefix: str = "") -> None:
        ranks = [dict() for _ in range(tp)]
        for p in params:
            keys = [prefix + k for k in p.hf]
            missing = [k for k in keys if k not in hf_state]
            if missing:
                raise UnmappedWeightsError(f"The HF model has no {missing}")
            full = p.codec.to_neox([hf_state[k] for k in keys])
            used.update(keys)
            if p.neox is None:
                continue
            for r, shard in enumerate(ckpt.split(full, p, tp, parallel_residual)):
                ranks[r][p.neox] = shard
        modules[idx] = ranks

    num_layers = cfg.num_layers
    convert_module(ckpt.EMBEDDING, pmap.embedding)
    for i in range(num_layers):
        convert_module(
            ckpt.layer_module(i), pmap.layer, pmap.hf_layer_prefix.format(i=i)
        )
    convert_module(ckpt.final_norm_module(num_layers), pmap.final_norm)
    if pmap.head:
        convert_module(ckpt.head_module(num_layers), pmap.head)

    tied = set()
    if hf_config.tie_word_embeddings:
        tied = _tied_keys(_build_meta_model(hf_config, family, head))
    leftover = sorted(set(hf_state) - used - tied)
    if leftover:
        raise UnmappedWeightsError(
            f"The HF model has weights the {family.HF_CONFIG.model_type} import doesn't map: {leftover}"
        )
    return to_neox_types(neox_args), modules


def _pad_vocab(hf_state, pmap: ParamMap, padded: int):
    for p in pmap.embedding + pmap.head:
        if p.shard != Shard.COLUMN:
            continue
        for key in p.hf:
            t = hf_state[key]
            if t.shape[0] < padded:
                hf_state[key] = torch.cat(
                    [t, t.new_zeros(padded - t.shape[0], *t.shape[1:])]
                )
    return hf_state


def import_from_hf(
    model_name_or_path: str,
    out_dir: str,
    tp: int = 1,
    layout: str = "sequential",
    architecture: Optional[str] = None,
    dtype: Optional[torch.dtype] = None,
    save_tokenizer: bool = True,
    ignore_hf_fields: Sequence[str] = (),
) -> Dict[str, Any]:
    """Convert an HF model into a NeoX checkpoint plus a model config.

    Writes <out_dir>/global_step0/, <out_dir>/latest and
    <out_dir>/neox_config.yml. Returns the NeoX args written to the YAML.
    ignore_hf_fields lists config.json fields to accept even though the HF
    config class doesn't define them (check what they do first).
    """
    raw_config = transformers.PretrainedConfig.get_config_dict(model_name_or_path)[0]
    hf_config = transformers.AutoConfig.from_pretrained(model_name_or_path)
    family = (
        get_family(architecture) if architecture else family_for_hf_config(hf_config)
    )
    check_hf_config(family, raw_config, ignore_hf_fields)  # before loading any weights
    head = (
        Head.SEQ_CLS
        if family.SEQ_CLS and family.SEQ_CLS in (hf_config.architectures or [])
        else Head.CAUSAL_LM
    )
    model_class = getattr(transformers, hf_class_name(family, head))
    model = model_class.from_pretrained(model_name_or_path, torch_dtype=dtype or "auto")
    hf_state = model.state_dict()
    neox_args, modules = hf_to_neox_modules(
        model.config, hf_state, family, tp, head, raw_config, ignore_hf_fields
    )
    del model, hf_state

    write_checkpoint_dtype = next(iter(modules[ckpt.EMBEDDING][0].values())).dtype
    neox_args["precision"] = {
        torch.float16: "fp16",
        torch.bfloat16: "bfloat16",
    }.get(write_checkpoint_dtype, "fp32")
    neox_args["pipe_parallel_size"] = 0 if layout == "sequential" else 1
    neox_args["load"] = os.path.abspath(out_dir)
    neox_args["finetune"] = True  # the checkpoint has no optimizer or RNG state
    neox_args = to_neox_types(neox_args)

    ckpt.write_checkpoint(out_dir, modules, tp, layout)

    if save_tokenizer:
        _save_tokenizer(model_name_or_path, out_dir, neox_args)

    with open(os.path.join(out_dir, "neox_config.yml"), "w") as f:
        f.write(
            f"# Converted from {model_name_or_path} by tools/ckpts/hf_conversion.\n"
            "# Model, tokenizer, parallelism and load args only: merge with your\n"
            "# training and data config. finetune: true because the checkpoint\n"
            "# holds no optimizer or RNG state.\n"
        )
        yaml.safe_dump(neox_args, f, sort_keys=False)
    return neox_args


def _save_tokenizer(
    model_name_or_path: str, out_dir: str, neox_args: Dict[str, Any]
) -> None:
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(model_name_or_path)
    except (OSError, ValueError):
        return
    tok_dir = os.path.join(out_dir, "tokenizer")
    tokenizer.save_pretrained(tok_dir)
    tok_json = os.path.join(tok_dir, "tokenizer.json")
    if os.path.exists(tok_json):
        neox_args["tokenizer_type"] = "HFTokenizer"
        neox_args["vocab_file"] = os.path.abspath(tok_json)
        if tokenizer.eos_token is not None:
            neox_args["tokenizer_eod_token"] = tokenizer.eos_token
