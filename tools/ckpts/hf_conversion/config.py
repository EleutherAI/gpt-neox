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

"""NeoX config access, and the guard against NeoX features an HF class can't hold.

The guard works by elimination. Every field of ``NeoXArgsModel`` is assumed to
change the model's forward pass, unless this file lists it as one that doesn't
(``NO_MATH_ARGS``), as one that only matters once another arg turns a feature
on (``DEPENDENT_ARGS``), or as one the shared converter handles for every
architecture (``CORE_ARGS``). A family module must list each remaining arg
it reads in ``HANDLED_ARGS``. Any arg that is neither handled nor at its NeoX
default stops the conversion.

So a new model arg added to ``NeoXArgsModel`` is guarded the day it lands:
every exporter refuses checkpoints that use it until someone either teaches a
family module to handle it or classifies it here.
"""

import dataclasses
import importlib.util
import math
import os
import sys
from typing import Any, Dict, FrozenSet, Iterable, List, Literal, Optional, Union

import yaml

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)
)


def _load_neox_args_module():
    """Load megatron/neox_arguments/neox_args.py without importing megatron.

    neox_args.py is written to be importable on its own (it falls back to
    ``from template import ...``). Loading it by path skips
    megatron/__init__.py, which pulls in DeepSpeed, so conversion only needs
    torch, transformers and pyyaml.
    """
    args_dir = os.path.join(_REPO_ROOT, "megatron", "neox_arguments")
    had_template = "template" in sys.modules
    sys.path.insert(0, args_dir)
    cwd = os.getcwd()
    os.chdir(_REPO_ROOT)  # neox_args.py runs `git describe` for a default value
    try:
        spec = importlib.util.spec_from_file_location(
            "_neox_args_for_hf_conversion", os.path.join(args_dir, "neox_args.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        os.chdir(cwd)
        sys.path.remove(args_dir)
        if not had_template:
            sys.modules.pop("template", None)
    return module


_NEOX_ARGS = _load_neox_args_module()


def _field_types() -> Dict[str, Any]:
    types = {}
    for obj in vars(_NEOX_ARGS).values():
        if (
            isinstance(obj, type)
            and dataclasses.is_dataclass(obj)
            and obj.__name__.startswith("NeoXArgs")
        ):
            for field in dataclasses.fields(obj):
                types.setdefault(field.name, field.type)
    return types


def _field_default(field: dataclasses.Field) -> Any:
    if field.default is not dataclasses.MISSING:
        return field.default
    if field.default_factory is not dataclasses.MISSING:
        return field.default_factory()
    return None


def _collect_defaults() -> Dict[str, Any]:
    defaults = {}
    for obj in vars(_NEOX_ARGS).values():
        if (
            isinstance(obj, type)
            and dataclasses.is_dataclass(obj)
            and obj.__name__.startswith("NeoXArgs")
        ):
            for field in dataclasses.fields(obj):
                defaults.setdefault(field.name, _field_default(field))
    return defaults


# Defaults of the args neox_args.py defines (PENDING_ARGS below adds more)
REAL_NEOX_DEFAULTS: Dict[str, Any] = _collect_defaults()
NEOX_DEFAULTS: Dict[str, Any] = dict(REAL_NEOX_DEFAULTS)
NEOX_TYPES: Dict[str, Any] = _field_types()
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
        "rope_fusion",
        "fused_kernels_build_path",
        "fp16_lm_cross_entropy",
        "cross_entropy_fusion",
        "init_truncation",
        "apply_query_key_layer_scaling",
        "use_cpu_initialization",
        "attention_softmax_in_fp32",
        "rotary_save_freqs_buffer",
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

# Args that only matter when another (guarded) arg turns a feature on. The
# parent's check covers them, and a family that supports the parent's value
# reads the children it needs itself.
DEPENDENT_ARGS = {
    "layernorm_epsilon": "norm",
    "rms_norm_epsilon": "norm",
    "scalenorm_epsilon": "norm",
    "qk_norm": "use_qk_norm",
    "qk_norm_type": "use_qk_norm",
    "qk_norm_across_tp": "use_qk_norm",
    "qk_norm_separate": "use_qk_norm",
    "rpe_num_buckets": "pos_emb",
    "rpe_max_distance": "pos_emb",
    "opt_pos_emb_offset": "pos_emb",
    "param_sharing_style": "num_unique_layers",
    "attn_softmax_clipping_zeta": "attn_softmax_clipping",
    "attn_softmax_clipping_gamma": "attn_softmax_clipping",
    "gmlp_attn_dim": "attention_config",
    "mamba_selective_fp32_params": "attention_config",
    "mamba_use_bias_in_conv": "attention_config",
    "mamba_use_bias_in_linears": "attention_config",
    "dim_att": "attention_config",
    "head_size": "attention_config",
    "ffn_dim": "attention_config",
    "gegelu_limit": "activation",
    "v_norm": "use_v_norm",
    "v_norm_type": "use_v_norm",
    "v_norm_across_tp": "use_v_norm",
}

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
        "attention_config",  # checked by check_attention_types()
        "init_method_std",
        "head_dim",  # NeoXConfig.head_dim; converters reject it where the HF class can't hold it
    }
)

# NeoX model args from open PRs that the converters already handle. Until its
# PR merges, an arg here isn't in neox_args.py, so this gives it its default
# and its place in the guard: "core" (handled for every architecture, like
# CORE_ARGS), "guarded" (converters must handle it or leave it at its default), or
# "dependent" (only matters once `parent` leaves its default). Configs that
# set these only run with the PR applied. Once a PR merges, its args' real
# definitions take over, and a test asks for the entries to be removed.
PENDING_ARGS = {
    "head_dim": {
        "default": None,
        "kind": "core",
        "pr": "EleutherAI/gpt-neox#1436 (explicit attention head_dim)",
    },
    "embedding_multiplier": {
        "default": 1.0,
        "kind": "guarded",
        "pr": "aflah02/gpt-neox:embedding_multiplier (token embedding multiplier)",
    },
    "embedding_multiplier_dtype_rounding": {
        "default": False,
        "kind": "dependent",
        "parent": "embedding_multiplier",
        "pr": "aflah02/gpt-neox:embedding_multiplier",
    },
    "attention_softmax_scale": {
        "default": None,
        "kind": "guarded",
        "pr": "EleutherAI/gpt-neox#1535 (attention softmax scale)",
    },
    "output_logit_scale": {
        "default": 1.0,
        "kind": "guarded",
        "pr": "EleutherAI/gpt-neox#1542 (output logit scale)",
    },
}
for _name, _info in PENDING_ARGS.items():
    NEOX_DEFAULTS.setdefault(_name, _info["default"])
    if _info["kind"] == "dependent":
        DEPENDENT_ARGS.setdefault(_name, _info["parent"])

# Args outside NeoXArgsModel that change the forward pass. Their own options
# (mup_*, moe_*) only matter once these leave their defaults.
EXTRA_GUARDED_ARGS = frozenset({"parameterization", "moe_num_experts"})

PENDING_GUARDED_ARGS = frozenset(
    name for name, info in PENDING_ARGS.items() if info["kind"] == "guarded"
)

GUARDED_ARGS: FrozenSet[str] = frozenset(
    (MODEL_ARGS | EXTRA_GUARDED_ARGS | PENDING_GUARDED_ARGS)
    - NO_MATH_ARGS
    - set(DEPENDENT_ARGS)
    - CORE_ARGS
)

# Values that equal an arg's default for a given config although they're
# spelled differently, e.g. an attention_softmax_scale of 1 / sqrt(head_dim).
# Guarded args that change nothing unless the condition holds. With
# activation "gelu", bias_gelu_fusion swaps the exact GELU for NeoX's fused
# kernel, which is the tanh approximation; other activations ignore it.
ONLY_MATTERS_WHEN = {
    "bias_gelu_fusion": lambda cfg: cfg.get("activation") == "gelu",
}

EQUIVALENT_DEFAULTS = {
    "attention_softmax_scale": lambda cfg: cfg.head_dim**-0.5,
}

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


def unhandled_args(cfg: NeoXConfig, handled: Iterable[str]) -> Dict[str, Any]:
    """Guarded args that are set away from their defaults but not handled."""
    handled = set(handled)
    found = {}
    for key in sorted(GUARDED_ARGS - handled):
        if not cfg.is_set(key):
            continue
        if key in ONLY_MATTERS_WHEN and not ONLY_MATTERS_WHEN[key](cfg):
            continue
        value = cfg.get(key)
        default = NEOX_DEFAULTS.get(key)
        if key == "use_bias_in_attn_linear":
            value, default = normalize_attention_bias(value), normalize_attention_bias(
                default
            )
        if not _same(value, default):
            equivalent = EQUIVALENT_DEFAULTS.get(key)
            if (
                equivalent
                and value is not None
                and math.isclose(float(value), equivalent(cfg), rel_tol=1e-12)
            ):
                continue
            found[key] = value
    return found


def check_attention_types(cfg: NeoXConfig, allowed=STANDARD_ATTENTION_TYPES) -> None:
    unsupported = sorted(set(cfg.attention_types()) - set(allowed))
    if unsupported:
        raise UnsupportedConfigError(
            f"attention_config uses {unsupported}; this converter supports only "
            f"{sorted(allowed)} attention."
        )


def check_neox_config(cfg: NeoXConfig, handled_args, target: str) -> None:
    """Reject unsupported NeoX features before reading the weights."""
    unhandled = unhandled_args(cfg, handled_args)
    if unhandled:
        listed = ", ".join(f"{key}={value!r}" for key, value in unhandled.items())
        raise UnsupportedConfigError(
            f"The {target} export doesn't support these NeoX settings: {listed}. "
            "Leave them at their defaults or extend the family module in hf_conversion/archs/."
        )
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
