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

"""Bidirectional weight mappings and tensor-parallel sharding rules."""

import enum
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch


class Shard(enum.Enum):
    """How NeoX splits a parameter across tensor-parallel ranks."""

    COLUMN = (
        "column"  # split on dim 0: column-parallel outputs, vocab-parallel embeddings
    )
    ROW = "row"  # split on dim 1: row-parallel inputs
    REPLICATED = "replicated"  # a full copy on every rank: norms
    # A row-parallel layer's bias. Every rank holds the full bias, except with
    # gpt_j_residual, where each rank adds its share before the all-reduce.
    ROW_BIAS = "row_bias"


class Head(enum.Enum):
    CAUSAL_LM = "causal_lm"
    SEQ_CLS = "seq_cls"  # NeoX reward models (train_impl: rm)


class UnrepresentableWeightsError(ValueError):
    """The weights hold values the target format has no place for."""


# Codecs map one whole NeoX tensor to the HF tensor(s) it holds, and back.
# Round-tripping must be exact: to_neox(to_hf(t)) == t.


class Codec:
    def to_hf(self, tensor: Optional[torch.Tensor]) -> List[torch.Tensor]:
        raise NotImplementedError

    def to_neox(self, tensors: Sequence[torch.Tensor]) -> Optional[torch.Tensor]:
        raise NotImplementedError


class Identity(Codec):
    def to_hf(self, tensor):
        return [tensor]

    def to_neox(self, tensors):
        return tensors[0]


IDENTITY = Identity()


@dataclass(frozen=True)
class Split(Codec):
    """NeoX packs several HF tensors along dim 0 (e.g. GQA [Q; K; V], gated MLP [up; gate])."""

    sizes: Tuple[int, ...]

    def to_hf(self, tensor):
        if tensor.shape[0] != sum(self.sizes):
            raise ValueError(
                f"expected dim 0 of size {sum(self.sizes)} to split into {self.sizes}, "
                f"got shape {tuple(tensor.shape)}"
            )
        return list(tensor.split(list(self.sizes), dim=0))

    def to_neox(self, tensors):
        return torch.cat(list(tensors), dim=0)


@dataclass(frozen=True)
class InterleavedQKV(Codec):
    """NeoX's attention without GQA: Q, K and V interleaved per head, [heads, 3, head_dim, ...]."""

    head_dim: int

    def to_hf(self, tensor):
        qkv = tensor.unflatten(0, (-1, 3, self.head_dim))
        return [t.flatten(0, 1) for t in qkv.unbind(1)]

    def to_neox(self, tensors):
        return torch.stack(
            [t.unflatten(0, (-1, self.head_dim)) for t in tensors], dim=1
        ).flatten(0, 2)


@dataclass(frozen=True)
class Zeros(Codec):
    """An HF parameter that NeoX doesn't have, so it is exported as zeros.

    Used where the HF class can't turn a parameter off on its own, e.g. a
    zero output-projection bias next to Q/K/V biases. Importing it back
    requires it to still be zero.
    """

    shape: Tuple[int, ...]
    reason: str = ""

    def to_hf(self, tensor):
        return [torch.zeros(self.shape)]

    def to_neox(self, tensors):
        if torch.count_nonzero(tensors[0]):
            raise UnrepresentableWeightsError(
                f"this HF parameter is non-zero, but the NeoX model has no such "
                f"parameter{': ' + self.reason if self.reason else ''}"
            )
        return None


@dataclass(frozen=True)
class Param:
    """One NeoX parameter and the HF parameter(s) it corresponds to.

    neox:  key inside its NeoX module, e.g. "attention.dense.weight"; None for
           an HF parameter NeoX lacks (see Zeros).
    hf:    HF key(s). Layer params are relative to ParamMap.hf_layer_prefix.
    shard: how NeoX splits it across tensor-parallel ranks.
    parts: for column-parallel params that pack several tensors, the full size
           of each one. Each rank holds its slice of every part, back to back
           (e.g. a GQA rank holds [Q_r; K_r; V_r]), and the merged tensor is
           [part_0; part_1; ...].
    codec: maps the merged NeoX tensor to the HF tensor(s).
    """

    neox: Optional[str]
    hf: Tuple[str, ...]
    shard: Shard = Shard.REPLICATED
    parts: Optional[Tuple[int, ...]] = None
    codec: Codec = IDENTITY


def column(neox, hf, parts=None, codec=None) -> Param:
    hf = (hf,) if isinstance(hf, str) else tuple(hf)
    if codec is None:
        codec = Split(tuple(parts)) if parts and len(hf) > 1 else IDENTITY
    return Param(neox, hf, Shard.COLUMN, tuple(parts) if parts else None, codec)


def row(neox, hf) -> Param:
    return Param(neox, (hf,), Shard.ROW)


def row_bias(neox, hf) -> Param:
    return Param(neox, (hf,), Shard.ROW_BIAS)


def replicated(neox, hf) -> Param:
    return Param(neox, (hf,), Shard.REPLICATED)


def zeros(hf, shape, reason="") -> Param:
    return Param(None, (hf,), Shard.REPLICATED, None, Zeros(tuple(shape), reason))


@dataclass
class ParamMap:
    """Every parameter of one model, grouped by NeoX module.

    NeoX checkpoints number their modules: 0 is the embedding, 2..L+1 the
    transformer layers, L+3 the final norm and L+4 the untied output layer.
    """

    hf_layer_prefix: str  # e.g. "model.layers.{i}."
    embedding: List[Param]
    layer: List[Param]
    final_norm: List[Param]
    head: List[Param] = field(default_factory=list)  # empty when tied to the embedding

    def all_hf_keys(self, num_layers: int) -> List[str]:
        keys = [k for p in self.embedding + self.final_norm + self.head for k in p.hf]
        for i in range(num_layers):
            prefix = self.hf_layer_prefix.format(i=i)
            keys += [prefix + k for p in self.layer for k in p.hf]
        return keys
