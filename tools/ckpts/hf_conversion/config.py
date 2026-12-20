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

"""Read NeoX configs and reject explicitly supplied fields a family cannot export."""

import dataclasses
import importlib.util
import os
import sys
from typing import Any, Dict, FrozenSet, Iterable, List, Literal, Optional, Union

import yaml

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)
)


def _load_args_module(name: str):
    """Read argument definitions without importing megatron or DeepSpeed."""
    args_dir = os.path.join(_REPO_ROOT, "megatron", "neox_arguments")
    had_template = "template" in sys.modules
    sys.path.insert(0, args_dir)
    cwd = os.getcwd()
    os.chdir(_REPO_ROOT)  # neox_args.py runs `git describe` for a default value
    try:
        spec = importlib.util.spec_from_file_location(
            f"_{name}_for_hf_conversion", os.path.join(args_dir, f"{name}.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        os.chdir(cwd)
        sys.path.remove(args_dir)
        if not had_template:
            sys.modules.pop("template", None)
    return module


_NEOX_ARGS = _load_args_module("neox_args")
_DEEPSPEED_ARGS = _load_args_module("deepspeed_args")


def _argument_fields():
    for module in (_NEOX_ARGS, _DEEPSPEED_ARGS):
        for cls in vars(module).values():
            if isinstance(cls, type) and dataclasses.is_dataclass(cls):
                yield from dataclasses.fields(cls)


def _field_default(field: dataclasses.Field) -> Any:
    if field.default is not dataclasses.MISSING:
        return field.default
    if field.default_factory is not dataclasses.MISSING:
        return field.default_factory()
    return None


REAL_NEOX_DEFAULTS = {field.name: _field_default(field) for field in _argument_fields()}
NEOX_DEFAULTS = dict(REAL_NEOX_DEFAULTS)
NEOX_TYPES = {field.name: field.type for field in _argument_fields()}
MODEL_ARGS: FrozenSet[str] = frozenset(
    f.name for f in dataclasses.fields(_NEOX_ARGS.NeoXArgsModel)
)
normalize_attention_bias = _NEOX_ARGS.normalize_attention_bias


# Args whose value never changes the weights' meaning or the forward pass:
# kernel fusions, initialisation, Transformer Engine module choice (the
# checkpoint reader maps TE parameter names) and serving options.
NO_MATH_ARGS = frozenset(
    {
        "layernorm_fusion",
        "rmsnorm_fusion",
        "use_flashattn_swiglu",
        "scaled_upper_triang_masked_softmax_fusion",
        "scaled_masked_softmax_fusion",
        "bias_dropout_fusion",
        "fused_kernels_build_path",
        "fp16_lm_cross_entropy",
        "cross_entropy_fusion",
        "init_truncation",
        "apply_query_key_layer_scaling",
        "use_cpu_initialization",
        "attention_softmax_in_fp32",
        "init_method",
        "output_layer_init_method",
        "mamba_selective_scan_fusion",
        "mamba_causal_conv_fusion",
        "mamba_inner_func_fusion",
        "serve_model_weights",
        "weight_server_port",
        "online_dataserver_ips",
        "online_dataserver_ports",
        "te_columnparallel",
        "te_rowparallel",
        "te_layernorm_mlp",
        "te_mha",
        "te_fp8_format",
        "te_fp8_wgrad",
        "te_fp8_amax_history_len",
        "te_fp8_amax_compute_algo",
        "te_fp8_margin",
        "te_fp8_mha",
    }
)

# Args the shared converter reads for every architecture.
CORE_ARGS = frozenset(
    {
        "precision",
        "num_layers",
        "hidden_size",
        "intermediate_size",
        "mlp_multiple_of",
        "expansion_factor",
        "num_attention_heads",
        "num_kv_heads",
        "seq_length",
        "max_position_embeddings",
        "make_vocab_size_divisible_by",
        "no_weight_tying",
        "output_layer_parallelism",  # validated by check_neox_config()
        "attention_config",  # checked by check_attention_types()
        "init_method_std",
        "head_dim",  # NeoXConfig.head_dim; converters reject it where the HF class can't hold it
    }
)

# These model options are implemented on companion NeoX branches. Keep their
# defaults here until their definitions land in neox_args.py.
PENDING_ARGS = {
    "head_dim": None,  # EleutherAI/gpt-neox#1436
    "embedding_multiplier": 1.0,  # aflah02/gpt-neox:embedding_multiplier
    "embedding_multiplier_dtype_rounding": False,
    "attention_softmax_scale": None,  # EleutherAI/gpt-neox#1535
    "output_logit_scale": 1.0,  # EleutherAI/gpt-neox#1542
}
for name, default in PENDING_ARGS.items():
    NEOX_DEFAULTS.setdefault(name, default)

# Model features declared alongside the training and MoE arguments.
EXTRA_GUARDED_ARGS = {
    "parameterization",
    "completep_alpha",
    "hidden_dropout",
    "embedding_dropout",
    *(key for key in REAL_NEOX_DEFAULTS if key.startswith("mup_")),
    *(field.name for field in dataclasses.fields(_NEOX_ARGS.NeoXArgsMoE)),
}

GUARDED_ARGS = (
    (MODEL_ARGS | EXTRA_GUARDED_ARGS | PENDING_ARGS.keys()) - NO_MATH_ARGS - CORE_ARGS
)

# Attention types that compute ordinary softmax attention.
STANDARD_ATTENTION_TYPES = frozenset({"global", "flash"})


class UnsupportedConfigError(ValueError):
    """The NeoX config uses features the target HF class can't represent."""


_MISSING = object()


class NeoXConfig:
    """Read-only view of a NeoX YAML config.

    Keys may use hyphens or underscores. An arg left out of the config reads
    as its NeoXArgs default, so converters don't repeat defaults.
    """

    def __init__(self, values: Dict[str, Any]):
        self.values = {k.replace("-", "_"): v for k, v in (values or {}).items()}

    @classmethod
    def from_yaml(cls, paths: Union[str, Iterable[str]]) -> "NeoXConfig":
        """Merge one or more YAML files; later files override earlier ones."""
        if isinstance(paths, str):
            paths = [paths]
        merged: Dict[str, Any] = {}
        for path in paths:
            with open(path) as f:
                merged.update(
                    {
                        k.replace("-", "_"): v
                        for k, v in (yaml.safe_load(f) or {}).items()
                    }
                )
        return cls(merged)

    def is_set(self, key: str) -> bool:
        return key in self.values

    def get(self, key: str, default: Any = _MISSING) -> Any:
        if key in self.values:
            return self.values[key]
        if default is not _MISSING:
            return default
        if key in NEOX_DEFAULTS:
            return NEOX_DEFAULTS[key]
        raise KeyError(f"'{key}' is not a NeoX argument")

    # Derived values every architecture needs.

    @property
    def num_layers(self) -> int:
        return int(self.get("num_layers"))

    @property
    def hidden_size(self) -> int:
        return int(self.get("hidden_size"))

    @property
    def num_heads(self) -> int:
        return int(self.get("num_attention_heads"))

    @property
    def num_kv_heads(self) -> int:
        return int(self.get("num_kv_heads") or self.num_heads)

    @property
    def head_dim(self) -> int:
        """Attention head width: head_dim if set (#1436), else hidden_size / heads."""
        explicit = self.values.get("head_dim", NEOX_DEFAULTS.get("head_dim"))
        if explicit is not None:
            return int(explicit)
        return self.hidden_size // self.num_heads

    @property
    def query_size(self) -> int:
        """Total query width, heads * head_dim (hidden_size unless head_dim decouples it)."""
        return self.num_heads * self.head_dim

    @property
    def decoupled_head_dim(self) -> bool:
        return self.query_size != self.hidden_size

    @property
    def uses_gqa(self) -> bool:
        """Whether NeoX built the GQA attention layout (Q, K, V packed per rank).

        Without it, NeoX interleaves Q, K and V per head.
        """
        return self.num_kv_heads != self.num_heads

    @property
    def attention_bias(self) -> str:
        """use_bias_in_attn_linear as one of 'all', 'none', 'qkv'."""
        return normalize_attention_bias(self.get("use_bias_in_attn_linear"))

    def mlp_sizes(self, gated: bool):
        """(linear1 output size, linear2 input size), as ParallelMLP builds them."""
        if self.get("intermediate_size"):
            ffn_dim = int(self.get("intermediate_size"))
        elif self.get("expansion_factor"):
            ffn_dim = int(self.get("expansion_factor") * self.hidden_size)
        else:
            ffn_dim = 4 * self.hidden_size
        ffn_dim_in = ffn_dim
        if gated:
            ffn_dim = int(ffn_dim * 2 / 3)
            ffn_dim_in = ffn_dim // 2
        multiple_of = int(self.get("mlp_multiple_of"))
        ffn_dim = (2 * multiple_of) * (
            (ffn_dim + 2 * multiple_of - 1) // (2 * multiple_of)
        )
        ffn_dim_in = multiple_of * ((ffn_dim_in + multiple_of - 1) // multiple_of)
        return ffn_dim, ffn_dim_in

    def attention_types(self) -> List[str]:
        """The per-layer attention types, expanded as NeoX expands them."""
        config = self.get("attention_config")
        if config is None:
            return ["global"] * self.num_layers
        if all(isinstance(item, str) for item in config):
            return list(config)
        expanded: List[str] = []
        for pattern, count in config:
            if count == "all":
                return list(pattern) * (self.num_layers // len(pattern))
            for _ in range(count):
                expanded.extend(pattern)
        return expanded


def _same(value: Any, default: Any) -> bool:
    if value == default:
        return True
    # YAML reads "1e-5" as a string; compare numbers as numbers.
    if isinstance(default, (int, float)) and not isinstance(default, bool):
        try:
            return float(value) == float(default)
        except (TypeError, ValueError):
            return False
    return False


def check_attention_types(cfg: NeoXConfig, allowed=STANDARD_ATTENTION_TYPES) -> None:
    unsupported = sorted(set(cfg.attention_types()) - set(allowed))
    if unsupported:
        raise UnsupportedConfigError(
            f"attention_config uses {unsupported}; this converter supports only "
            f"{sorted(allowed)} attention."
        )


def unhandled_args(cfg: NeoXConfig, handled: Iterable[str]) -> Dict[str, Any]:
    """Return unknown keys and explicitly supplied model fields the family cannot export."""
    supplied = cfg.values.keys()
    unknown = supplied - NEOX_DEFAULTS.keys()
    unsupported = supplied & (GUARDED_ARGS - set(handled))
    return {key: cfg.values[key] for key in sorted(unknown | unsupported)}


def check_neox_config(cfg: NeoXConfig, handled_args, target: str) -> None:
    """Reject unsupported NeoX features before reading the weights."""
    unhandled = unhandled_args(cfg, handled_args)
    if unhandled:
        fields = ", ".join(unhandled)
        raise UnsupportedConfigError(
            f"{target} does not support these explicit NeoX config fields: {fields}. "
            "Remove them from the export config or select a family that supports them."
        )
    if cfg.get("activation") != "gelu":
        require(cfg, "bias_gelu_fusion", [False], target)
    require(cfg, "output_layer_parallelism", ["column"], target)
    check_attention_types(cfg)


def require(cfg: NeoXConfig, key: str, allowed: Iterable[Any], target: str) -> Any:
    """Return cfg[key], or raise if it isn't one of the values `target` supports."""
    value = cfg.get(key)
    allowed = list(allowed)
    if key == "use_bias_in_attn_linear":  # booleans and strings both appear in configs
        value = normalize_attention_bias(value)
        allowed = [normalize_attention_bias(a) for a in allowed]
    if not any(_same(value, a) for a in allowed):
        raise UnsupportedConfigError(
            f"{key}={value!r} can't be exported to {target}, which supports "
            f"{' or '.join(repr(a) for a in allowed)}."
        )
    return value


def to_neox_types(args: Dict[str, Any]) -> Dict[str, Any]:
    """Give generated args the types NeoXArgs.validate_types() accepts.

    HF configs hold some values NeoX types differently (rope_theta is a float,
    NeoX's rotary_emb_base an int). Integral floats become ints; anything else
    that doesn't fit raises here rather than when NeoX starts.
    """
    out = {}
    for key, value in args.items():
        expected = NEOX_TYPES.get(key)
        if value is None or expected is None or type(value) is expected:
            out[key] = value
            continue
        if expected is int and isinstance(value, float) and value.is_integer():
            value = int(value)
        elif expected is float and type(value) is int:
            pass  # NeoX accepts ints for float fields
        elif getattr(expected, "__origin__", None) is Literal:
            if value not in expected.__args__:
                raise UnsupportedConfigError(
                    f"{key}={value!r} isn't one of {expected.__args__}"
                )
        elif getattr(expected, "__origin__", None) is Union:
            if type(value) not in expected.__args__:
                raise UnsupportedConfigError(
                    f"{key}={value!r} isn't any of {expected.__args__}"
                )
        elif not isinstance(value, getattr(expected, "__origin__", None) or expected):
            raise UnsupportedConfigError(
                f"{key}={value!r} is a {type(value).__name__}; NeoX expects {expected}"
            )
        out[key] = value
    return out


def describe_defaults(keys: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    keys = GUARDED_ARGS if keys is None else keys
    return {k: NEOX_DEFAULTS.get(k) for k in sorted(keys)}
