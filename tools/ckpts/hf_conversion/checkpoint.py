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

"""Reading and writing NeoX checkpoints, and merging/splitting TP shards.

Both of NeoX's on-disk layouts are supported:

  sequential  (pipe_parallel_size: 0): one mp_rank_XX_model_states.pt per TP
              rank, holding every module under "sequential.<idx>.<name>".
  pipeline    (pipe_parallel_size >= 1): one layer_<idx>-model_<rank>-model_states.pt
              per module and TP rank, plus mp_rank_XX files without weights.
"""

import glob
import os
import re
import warnings
from typing import Dict, List

import torch

from .weights import Param, Shard

Module = List[Dict[str, torch.Tensor]]  # one state dict per TP rank

EMBEDDING = 0


def layer_module(i: int) -> int:
    return i + 2  # after the embedding and an empty _pre_transformer_block


def final_norm_module(num_layers: int) -> int:
    return num_layers + 3


def head_module(num_layers: int) -> int:
    return num_layers + 4


# Keys that may sit in a module without being model weights.
IGNORABLE_KEY_RE = re.compile(r"(_extra_state$|rotary_emb\.inv_freq$)")


def _load(path: str):
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except (
        RuntimeError
    ):  # files written with the legacy (non-zip) format can't be mmapped
        return torch.load(path, map_location="cpu", weights_only=False)


class NeoXCheckpoint:
    """Read-only access to one NeoX checkpoint directory (e.g. .../global_step1000)."""

    def __init__(self, path: str):
        self.path = path
        pipeline_files = glob.glob(
            os.path.join(path, "layer_00-model_*-model_states.pt")
        )
        sequential_files = glob.glob(os.path.join(path, "mp_rank_*_model_states.pt"))
        if pipeline_files:
            self.layout = "pipeline"
            self.tp_size = len(pipeline_files)
        elif sequential_files:
            self.layout = "sequential"
            self.tp_size = len(sequential_files)
            self._ranks = [
                _load(os.path.join(path, f"mp_rank_{r:02}_model_states.pt"))["module"]
                for r in range(self.tp_size)
            ]
        else:
            raise FileNotFoundError(
                f"No NeoX checkpoint files in {path}. Point at a tagged directory "
                "such as .../global_step1000."
            )

    def module(self, idx: int) -> Module:
        """Per-rank weights of module `idx`, keyed relative to the module."""
        if self.layout == "sequential":
            prefix = f"sequential.{idx}."
            return [
                {k[len(prefix) :]: v for k, v in rank.items() if k.startswith(prefix)}
                for rank in self._ranks
            ]
        states = []
        for r in range(self.tp_size):
            path = os.path.join(
                self.path, f"layer_{idx:02}-model_{r:02}-model_states.pt"
            )
            states.append(_load(path) if os.path.exists(path) else {})
        return states


def write_checkpoint(
    out_dir: str,
    modules: Dict[int, Module],
    tp_size: int,
    layout: str = "sequential",
    tag: str = "global_step0",
) -> str:
    """Write a NeoX checkpoint that `load: <out_dir>` picks up.

    The files hold weights only (no optimizer or RNG state), so load them with
    `finetune: true`, or with `no_load_optim: true` and `no_load_rng: true`.
    """
    if layout not in ("sequential", "pipeline"):
        raise ValueError(f"layout must be 'sequential' or 'pipeline', not {layout!r}")
    ckpt_dir = os.path.join(out_dir, tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    meta = {
        "dp_world_size": 1,
        "mp_world_size": tp_size,
        "optimizer": None,
        "global_steps": 0,
        "skipped_steps": 0,
        "iteration": 0,
    }
    for r in range(tp_size):
        if layout == "sequential":
            module = {
                f"sequential.{idx}.{k}": v
                for idx in sorted(modules)
                for k, v in modules[idx][r].items()
            }
        else:
            module = None  # DeepSpeed's pipeline engine reads the layer files
            # One file per module, even a weightless one (e.g. a non-parametric
            # norm): DeepSpeed saves and loads a file for every layer with a state_dict.
            for idx in sorted(modules):
                torch.save(
                    modules[idx][r],
                    os.path.join(
                        ckpt_dir, f"layer_{idx:02}-model_{r:02}-model_states.pt"
                    ),
                )
        torch.save(
            {**meta, "module": module},
            os.path.join(ckpt_dir, f"mp_rank_{r:02}_model_states.pt"),
        )
    with open(os.path.join(out_dir, "latest"), "w") as f:
        f.write(tag)
    return ckpt_dir


# Older names for NeoX parameters, mapped to the current ones.
_RENAMES = [
    # MLP before #1212 renamed it
    (re.compile(r"^mlp\.dense_h_to_4h\."), "mlp.linear1."),
    (re.compile(r"^mlp\.dense_4h_to_h\."), "mlp.linear2."),
    (re.compile(r"^mlp\.w2\."), "mlp.linear2."),
    # Transformer Engine modules
    (re.compile(r"^mlp\.fc1_(weight|bias)$"), r"mlp.linear1.\1"),
    (re.compile(r"^mlp\.fc2_(weight|bias)$"), r"mlp.linear2.\1"),
    (re.compile(r"^attention\.qkv\."), "attention.query_key_value."),
    (re.compile(r"^attention\.proj\."), "attention.dense."),
    (re.compile(r"^mlp\.layer_norm_(weight|bias)$"), r"post_attention_layernorm.\1"),
    # te_layernorm / te_rmsnorm wrap the norm in a `.norm` submodule
    (re.compile(r"^(\w*norm)\.norm\.(weight|bias)$"), r"\1.\2"),
]


def canonicalize(state: Dict[str, torch.Tensor], norm: str) -> Dict[str, torch.Tensor]:
    """Rename one rank's module weights to the current NeoX names."""
    out = {}
    for key, value in state.items():
        for pattern, replacement in _RENAMES:
            key = pattern.sub(replacement, key)
        if norm in ("rmsnorm", "te_rmsnorm"):
            # RMSNorm calls its weight `scale`; Transformer Engine calls it `weight`
            key = re.sub(r"^(\w*norm)\.weight$", r"\1.scale", key)
        out[key] = value
    # Legacy Llama MLP: w1 (gate) and w3 (up) instead of linear1 = [up; gate]
    if "mlp.w1.weight" in out and "mlp.w3.weight" in out:
        out["mlp.linear1.weight"] = torch.cat(
            [out.pop("mlp.w3.weight"), out.pop("mlp.w1.weight")]
        )
    return out


def merge(
    shards: List[torch.Tensor], param: Param, parallel_residual: bool
) -> torch.Tensor:
    """Join one parameter's per-rank shards into the full tensor."""
    kind = param.shard
    if kind == Shard.COLUMN:
        if param.parts:
            tp = len(shards)
            split_sizes = [_divide(p, tp, param) for p in param.parts]
            per_rank = [s.split(split_sizes, dim=0) for s in shards]
            return torch.cat(
                [
                    torch.cat([parts[i] for parts in per_rank])
                    for i in range(len(param.parts))
                ]
            )
        return torch.cat(shards, dim=0)
    if kind == Shard.ROW:
        return torch.cat(shards, dim=1)
    if kind == Shard.ROW_BIAS:
        if parallel_residual:
            return sum(shards[1:], shards[0].clone())
        _warn_if_differs(shards, param)
        return shards[0]
    if kind == Shard.REPLICATED:
        _warn_if_differs(shards, param)
        return shards[0]
    raise ValueError(kind)


def split(
    full: torch.Tensor, param: Param, tp: int, parallel_residual: bool
) -> List[torch.Tensor]:
    """Cut a full tensor into per-rank shards (each its own storage, ready to save)."""
    kind = param.shard
    if kind == Shard.COLUMN:
        if param.parts:
            parts = full.split(list(param.parts), dim=0)
            chunks = [p.split(_divide(p.shape[0], tp, param), dim=0) for p in parts]
            return [torch.cat([c[r] for c in chunks]).clone() for r in range(tp)]
        size = _divide(full.shape[0], tp, param)
        return [t.clone() for t in full.split(size, dim=0)]
    if kind == Shard.ROW:
        size = _divide(full.shape[1], tp, param)
        return [t.clone() for t in full.split(size, dim=1)]
    if kind == Shard.ROW_BIAS and parallel_residual:
        return [full / tp for _ in range(tp)]
    return [full.clone() for _ in range(tp)]


def _divide(n: int, tp: int, param: Param) -> int:
    if n % tp:
        raise ValueError(
            f"{param.neox or param.hf}: size {n} doesn't divide across {tp} tensor-parallel ranks"
        )
    return n // tp


def _warn_if_differs(shards: List[torch.Tensor], param: Param) -> None:
    for s in shards[1:]:
        if not torch.equal(s, shards[0]):
            warnings.warn(
                f"{param.neox}: tensor-parallel ranks hold different copies; using rank 0's"
            )
            return
