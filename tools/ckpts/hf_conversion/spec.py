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

"""What an architecture spec declares, and the registry of specs.

A spec says, for one HF model family, how NeoX parameters map to HF ones. It
never touches tensor-parallel shards or checkpoint files: it works on whole
(merged) tensors, and the shared converter does the merging and splitting
from each parameter's ``Shard`` kind.
"""

import enum
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple, Type

import torch

from .config import (
    NeoXConfig,
    UnsupportedConfigError,
    check_attention_types,
    unhandled_args,
)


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


class ArchSpec:
    """Base class for one HF model class. Subclass it in archs/<family>.py.

    A spec implements:
      - handled_args: the guarded NeoX args it reads (see config.py);
      - validate(): rejects values of those args the HF class can't represent;
      - hf_mapped_fields / hf_inert_fields / hf_aliases: how it treats every
        field of its HF config class (see hf_fields.py);
      - to_hf_config() / from_hf_config(): config mapping both ways;
      - param_map(): the parameters, for the shared converter.
    """

    name: str  # CLI name, e.g. "llama"
    hf_model_type: str  # HF config.model_type
    hf_config_class: Type = None
    causal_lm_class: str = None  # e.g. "LlamaForCausalLM"
    seq_cls_class: Optional[str] = None  # e.g. "LlamaForSequenceClassification"
    handled_args: FrozenSet[str] = frozenset()
    attention_types: FrozenSet[str] = frozenset({"global", "flash"})

    # Every field of hf_config_class beyond PretrainedConfig's must be in one of
    # these (tests check it, and import refuses a spec that misses one).
    # Fields from_hf_config reads and to_hf_config writes:
    hf_mapped_fields: FrozenSet[str] = frozenset()
    # Fields that can't change the weights or the forward pass, with the reason:
    hf_inert_fields: Dict[str, str] = {"use_cache": "a generation switch"}
    # Fields the config class overwrites from another field (alias -> field);
    # import requires config.json to agree.
    hf_aliases: Dict[str, str] = {}

    # Mapped by common_hf_config_args / common_neox_args, for every class
    COMMON_HF_MAPPED = frozenset(
        {
            "vocab_size",  # checked against the embedding on import
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "max_position_embeddings",
            "initializer_range",
            "attention_dropout",
        }
    )

    @property
    def hf_architectures(self) -> List[str]:
        return [c for c in (self.causal_lm_class, self.seq_cls_class) if c]

    def hf_class_name(self, head: Head) -> str:
        if head == Head.SEQ_CLS:
            if not self.seq_cls_class:
                raise UnsupportedConfigError(
                    f"{self.name} has no sequence-classification export"
                )
            return self.seq_cls_class
        return self.causal_lm_class

    def check(self, cfg: NeoXConfig) -> None:
        """Raise UnsupportedConfigError unless every feature in cfg can be exported."""
        unhandled = unhandled_args(cfg, self.handled_args)
        if unhandled:
            listed = ", ".join(f"{k}={v!r}" for k, v in unhandled.items())
            raise UnsupportedConfigError(
                f"The {self.causal_lm_class} export doesn't support these NeoX settings: "
                f"{listed}. Leave them at their defaults, or teach "
                f"archs/{self.name}.py to handle them."
            )
        check_attention_types(cfg, self.attention_types)
        self.validate(cfg)

    def validate(self, cfg: NeoXConfig) -> None:
        pass

    def check_hf_config(self, raw: Dict[str, Any], ignore: Sequence[str] = ()) -> None:
        """Raise UnsupportedConfigError unless every field of config.json is accounted for."""
        from .hf_fields import check_hf_config

        check_hf_config(self, raw, ignore)

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        raise NotImplementedError

    def from_hf_config(self, hf_config) -> Dict[str, Any]:
        """NeoX args that rebuild this HF model (architecture args only)."""
        raise NotImplementedError

    def param_map(self, cfg: NeoXConfig, head: Head) -> ParamMap:
        raise NotImplementedError

    @staticmethod
    def common_hf_config_args(cfg: NeoXConfig, vocab_size: int) -> Dict[str, Any]:
        return {
            "vocab_size": vocab_size,
            "hidden_size": cfg.hidden_size,
            "num_hidden_layers": cfg.num_layers,
            "num_attention_heads": cfg.num_heads,
            "max_position_embeddings": cfg.get("max_position_embeddings")
            or cfg.get("seq_length"),
            "initializer_range": cfg.get("init_method_std"),
            "tie_word_embeddings": not cfg.get("no_weight_tying"),
            "attention_dropout": cfg.get("attention_dropout"),
            "use_cache": True,
        }

    @staticmethod
    def common_neox_args(hf_config) -> Dict[str, Any]:
        heads = hf_config.num_attention_heads
        head_dim = getattr(hf_config, "head_dim", None)
        if head_dim is not None and head_dim * heads != hf_config.hidden_size:
            raise UnsupportedConfigError(
                f"head_dim={head_dim} with {heads} heads doesn't match hidden_size="
                f"{hf_config.hidden_size}; NeoX derives head_dim from hidden_size."
            )
        return {
            "num_layers": hf_config.num_hidden_layers,
            "hidden_size": hf_config.hidden_size,
            "num_attention_heads": heads,
            "seq_length": hf_config.max_position_embeddings,
            "max_position_embeddings": hf_config.max_position_embeddings,
            "no_weight_tying": not hf_config.tie_word_embeddings,
            "init_method_std": hf_config.initializer_range,
            "attention_dropout": hf_config.attention_dropout,
        }


_REGISTRY: Dict[str, ArchSpec] = {}


def register(cls: Type[ArchSpec]) -> Type[ArchSpec]:
    """Class decorator: make a spec findable by its name and HF class names."""
    spec = cls()
    for key in [spec.name, *spec.hf_architectures]:
        if key in _REGISTRY:
            raise ValueError(f"'{key}' is registered twice")
        _REGISTRY[key] = spec
    return cls


def get_spec(name: str) -> ArchSpec:
    from . import archs  # noqa: F401  (registers the specs)

    if name not in _REGISTRY:
        raise KeyError(
            f"No converter for '{name}'. Known: {', '.join(sorted(available_specs()))}"
        )
    return _REGISTRY[name]


def spec_for_hf_config(hf_config) -> ArchSpec:
    """Find the spec for an HF config, from its architectures list."""
    for arch in getattr(hf_config, "architectures", None) or []:
        try:
            return get_spec(arch)
        except KeyError:
            pass
    raise KeyError(
        f"No converter for HF architectures {hf_config.architectures} "
        f"(model_type '{hf_config.model_type}')."
    )


def available_specs() -> List[str]:
    from . import archs  # noqa: F401

    return sorted({spec.name for spec in _REGISTRY.values()})
