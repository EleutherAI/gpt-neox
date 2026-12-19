# Copyright (c) 2025, EleutherAI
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

import base64
import os
from pathlib import Path
import yaml
import json
import logging
import math
import copy
import torch
import argparse
import zlib
import packaging.version
from importlib.metadata import version

from dataclasses import dataclass
from typing import List, Dict
from socket import gethostname

try:
    from typing import Literal, Union
except ImportError:
    from typing_extensions import Literal, Union
from deepspeed.launcher.runner import DLTS_HOSTFILE
from deepspeed.utils import logger as ds_logger
from megatron.logging import Tee
from megatron.tokenizer import build_tokenizer
from megatron.utils import obtain_resource_pool, expand_attention_types
from .deepspeed_args import NeoXArgsDeepspeedConfig, NeoXArgsDeepspeedRunner
from .neox_args import (
    NeoXArgsModel,
    NeoXArgsTokenizer,
    NeoXArgsTraining,
    NeoXArgsParallelism,
    NeoXArgsMoE,
    NeoXArgsLogging,
    NeoXArgsOther,
    NeoXArgsTextgen,
    NeoXArgsOptimizer,
    NeoXArgsLRScheduler,
    ATTENTION_TYPE_CHOICES,
    normalize_attention_bias,
)

### ANSI escape codes ###
END = "\033[0m"
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"

### Formatted logging prefixes ###
ERROR = f"{RED}[ERROR]{END} "
FAIL = f"{RED}[FAIL]{END}"
INFO = "[INFO]"
OKAY = f"{GREEN}[OKAY]{END}"
SUCCESS = f"{GREEN} [SUCCESS] {END}"
WARNING = f"{YELLOW}[WARNING]{END}"

# ZERO defaults by deespeed
# These values should not be changed unless defaults in deepspeed are changed
# for all zero_optimization options, see https://www.deepspeed.ai/docs/config-json/#zero-optimizations-for-fp16-training
ZERO_DEFAULTS = {
    "stage": 0,
    "allgather_partitions": True,
    "reduce_scatter": True,
    "allgather_bucket_size": int(5e8),
    "overlap_comm": False,
    "reduce_scatter": True,
    "reduce_bucket_size": int(5e8),
    "contiguous_gradients": False,
}

# Deep(er)Speed mixed-precision defaults. Supplying the complete FP16 set is
# intentional: DeepSpeed only materializes its dynamic-loss-scaling dictionary
# when at least one of these options is present, and its optimizer wrappers have
# inconsistent fallback values when that dictionary is absent.
FP16_DEFAULTS = {
    "enabled": True,
    "auto_cast": False,
    "loss_scale": 0,
    "initial_scale_power": 16,
    "loss_scale_window": 1000,
    "hysteresis": 2,
    "consecutive_hysteresis": False,
    "min_loss_scale": 1,
    "fp16_master_weights_and_grads": False,
}
BF16_DEFAULTS = {
    "enabled": True,
    "immediate_grad_update": False,
}

# Defaults that calculate_derived() fills in from other arguments. They are not
# sent to workers, so each worker derives them after its own overwrite_values.
DERIVED_DEFAULT_ARGS = ("attention_config", "text_gen_type")


def _resolve_precision(precision, config):
    """Validate DeepSpeed precision options and enable the selected mode."""
    if isinstance(precision, str):
        precision = precision.lower()
    if precision not in (None, "fp16", "bfloat16", "fp32"):
        raise ValueError(
            f"Unsupported precision {precision!r}. Use fp16, bfloat16 or fp32."
        )

    # DeeperSpeed also accepts the older spelling inside its config.
    if "bfloat16" in config:
        if "bf16" in config:
            raise ValueError(
                "Specify BF16 options only once using 'bf16' or 'bfloat16'."
            )
        config["bf16"] = config.pop("bfloat16")

    for key, mode, defaults in (
        ("fp16", "fp16", FP16_DEFAULTS),
        ("bf16", "bfloat16", BF16_DEFAULTS),
    ):
        if key not in config:
            continue
        options = config[key]
        if not isinstance(options, dict):
            raise TypeError(f"{key} must be a dictionary")
        unsupported = sorted(
            f"{key}.{name}" for name in options if name not in defaults
        )
        if unsupported:
            if key == "fp16" and ("type" in options or "fp16" in options):
                raise ValueError(
                    f"Unsupported legacy FP16 configuration: {', '.join(unsupported)}. "
                    "Remove the legacy keys for FP16. For BF16 replace the fp16 "
                    "section with top-level 'precision: bfloat16'."
                )
            raise ValueError(
                f"Unsupported {key.upper()} configuration option(s): {', '.join(unsupported)}. "
                f"Select {mode} with top-level 'precision' or '{key}.enabled'."
            )
        if "enabled" in options and not isinstance(options["enabled"], bool):
            raise TypeError(f"{key}.enabled must be a boolean")
        if options.get("enabled"):
            if precision is not None and precision != mode:
                raise ValueError(
                    f"{key}.enabled conflicts with precision {precision!r}"
                )
            precision = mode

    if precision in ("fp16", "bfloat16"):
        key = "fp16" if precision == "fp16" else "bf16"
        config[key] = {**config.get(key, {}), "enabled": True}
    return precision or "fp32"


# NeoX optimizer defaults
OPT_DEFAULT = "Adam"
OPT_PARAMS_DEFAULTS = {
    "lr": 0.001,
    "betas": [0.9, 0.999],
    "eps": 1.0e-8,
    "weight_decay": 0,
    "freeze_step": 400,
    "momentum": 0.0,
    "cuda_aware": False,
}


AUTOTUNING_ARGS = (
    "train_batch_size",
    "train_micro_batch_size_per_gpu",
    "gradient_accumulation_steps",
    "zero_optimization",
    "autotuning",
)

# deprecated config key -> its replacement (None if it has none)
DEPRECATED_ARGS = {
    "clip_grad": "gradient_clipping",
    "sparse_attention": None,
    "sparsity_config": None,
    "deepscale": None,
    "use_mup": None,
    "save_base_shapes": None,
    "base_shapes_file": None,
    "mup_width_scale": None,
    "mup_init_scale": None,
    "short_seq_prob": None,
    "moe_lbl_in_fp32": None,
}

REMOVED_ATTENTION_TYPES = (
    "local",
    "sparse_fixed",
    "sparse_variable",
    "bigbird",
    "bslongformer",
)

MUP_ARGS_REMOVED = (
    "μP no longer uses the mup package or base shapes files. "
    "Set parameterization: mup and mup_base_hidden_size instead."
)


def _validate_norm_across_tp_kernel(
    prefix, label, resolved_norm, layernorm_fusion, rmsnorm_fusion
):
    """Reject `<prefix>_norm_across_tp` for norms whose kernels compute their
    statistics internally, so they can't be reduced across TP ranks."""
    flag = f"`{prefix}_norm_across_tp=True`"
    if resolved_norm in ("te_rmsnorm", "te_layernorm"):
        native_norm = resolved_norm[3:]
        raise ValueError(
            f"{flag} does not support "
            f"`{prefix}_norm={resolved_norm!r}` because Transformer Engine "
            "computes normalization statistics inside its kernel. Set "
            f"`{prefix}_norm={native_norm!r}`, or disable "
            f"`{prefix}_norm_across_tp`."
        )
    if resolved_norm == "rmsnorm" and rmsnorm_fusion:
        raise ValueError(
            f"{flag} cannot be combined with "
            f"`rmsnorm_fusion=True` for {label} because the fused kernel computes "
            "its statistics internally. Set `rmsnorm_fusion=False`, select "
            f"a different native `{prefix}_norm`, or disable "
            f"`{prefix}_norm_across_tp`."
        )
    if resolved_norm == "layernorm" and layernorm_fusion:
        raise ValueError(
            f"{flag} cannot be combined with "
            f"`layernorm_fusion=True` for {label} because the fused kernel "
            "computes its statistics internally. Set "
            f"`layernorm_fusion=False`, select a different native `{prefix}_norm`, "
            f"or disable `{prefix}_norm_across_tp`."
        )


_SANDWICH_NORM_PLACEMENTS = (
    "sandwich_norm_inside_residual",
    "sandwich_norm_outside_residual",
)


def _validate_norm_placement(norm_placement, gpt_j_residual, te_layernorm_mlp):
    """Reject placements whose residual topology or fused MLP cannot apply them."""
    if norm_placement not in (
        "pre_norm",
        "post_norm_outside_residual",
        "post_norm_inside_residual",
        *_SANDWICH_NORM_PLACEMENTS,
    ):
        raise ValueError(
            f"Invalid norm_placement {norm_placement!r}; expected 'pre_norm', "
            "'post_norm_outside_residual', 'post_norm_inside_residual', "
            "'sandwich_norm_inside_residual', or 'sandwich_norm_outside_residual'."
        )
    if gpt_j_residual and norm_placement in (
        "post_norm_outside_residual",
        "sandwich_norm_outside_residual",
    ):
        raise ValueError(
            "Outside-residual norm placements require gpt_j_residual=False: "
            "there is no separate residual addition for each parallel branch."
        )
    if norm_placement != "pre_norm" and te_layernorm_mlp:
        raise ValueError(
            "Non-default norm placements require te_layernorm_mlp=False: "
            "the fused MLP applies its own input normalization."
        )


def _validate_norm_block_types(norm_placement, attention_config):
    if norm_placement != "pre_norm" and any(
        kind not in ("global", "flash") for kind in attention_config
    ):
        raise ValueError(
            f"norm_placement={norm_placement!r} supports only global/flash "
            "transformer blocks; other block types have their own normalization."
        )


def _validate_norm_placement_args(neox_args):
    _validate_norm_placement(
        neox_args.norm_placement, neox_args.gpt_j_residual, neox_args.te_layernorm_mlp
    )
    _validate_norm_block_types(neox_args.norm_placement, neox_args.attention_config)
    if type(neox_args.final_norm) is not bool:
        raise ValueError("final_norm must be a boolean.")

    depth_init = neox_args.sandwich_norm_depth_init
    sandwich = neox_args.norm_placement in _SANDWICH_NORM_PLACEMENTS
    if not sandwich and depth_init is not None:
        raise ValueError(
            "`sandwich_norm_depth_init` requires a sandwich norm placement."
        )
    if sandwich and neox_args.norm in ("te_layernorm", "te_rmsnorm"):
        raise ValueError(
            "Sandwich norm requires a native norm, not Transformer Engine normalization."
        )

    # The current expert-parallel implementation assumes replicated input tokens
    # across the TP group. Sequence sharding violates that assumption.
    if (
        neox_args.norm_placement != "pre_norm"
        and neox_args.moe_num_experts > 1
        and neox_args.sequence_parallel
        and neox_args.model_parallel_size > 1
    ):
        raise ValueError(
            "Non-default norm placements with MoE require sequence_parallel=False "
            "when model_parallel_size > 1."
        )

    if sandwich or (
        neox_args.norm_placement != "pre_norm"
        and (
            neox_args.gpt_j_residual
            or (neox_args.sequence_parallel and neox_args.model_parallel_size > 1)
        )
    ):
        te_options = (
            "te_mha",
            "te_fp8_mha",
            "te_layernorm_mlp",
            "te_columnparallel",
            "te_rowparallel",
        )
        enabled_te = [name for name in te_options if getattr(neox_args, name)]
        if enabled_te:
            raise ValueError(
                "Sandwich norm, parallel post-norm, and non-default placements "
                "with sequence parallelism require native projections; disable "
                + ", ".join(enabled_te) + "."
            )

    if depth_init is not None:
        if neox_args.norm != "rmsnorm":
            raise ValueError("`sandwich_norm_depth_init` requires `norm='rmsnorm'`.")
        if not isinstance(depth_init, dict) or set(depth_init) != {"attention", "mlp"}:
            raise ValueError(
                "`sandwich_norm_depth_init` must be a mapping with exactly "
                "'attention' and 'mlp' keys."
            )
        for branch, gain in depth_init.items():
            if (
                isinstance(gain, bool)
                or not isinstance(gain, (int, float))
                or not math.isfinite(gain)
                or gain < 0
            ):
                raise ValueError(
                    f"`sandwich_norm_depth_init.{branch}` must be a finite, "
                    "non-negative number."
                )
        if neox_args.num_layers is None or neox_args.num_layers <= 0:
            raise ValueError(
                "`sandwich_norm_depth_init` requires positive `num_layers`."
            )


def _validate_qk_norm_args(
    use_qk_norm,
    qk_norm,
    qk_norm_type,
    qk_norm_separate,
    qk_norm_across_tp,
    norm,
    layernorm_fusion,
    rmsnorm_fusion,
    hidden_size,
    num_attention_heads,
    num_kv_heads,
    model_parallel_size,
    te_mha=False,
):
    """Validate QK normalization options before model construction."""
    if use_qk_norm and te_mha:
        raise ValueError(
            "`use_qk_norm=True` is not supported with `te_mha`/`te_fp8_mha`: "
            "Transformer Engine attention does not apply Q/K normalization."
        )

    if qk_norm_type not in ("per_head", "across_heads"):
        raise ValueError(
            f"Invalid qk_norm_type {qk_norm_type!r}; expected "
            "'per_head' or 'across_heads'."
        )

    if qk_norm is not None and not use_qk_norm:
        raise ValueError("Setting `qk_norm` requires `use_qk_norm=True`.")
    if qk_norm_separate and not use_qk_norm:
        raise ValueError("`qk_norm_separate=True` requires `use_qk_norm=True`.")

    resolved_qk_norm = qk_norm or norm
    if qk_norm_across_tp:
        if not use_qk_norm:
            raise ValueError("`qk_norm_across_tp=True` requires `use_qk_norm=True`.")
        if qk_norm_type != "across_heads":
            raise ValueError(
                "`qk_norm_across_tp=True` requires "
                "`qk_norm_type='across_heads'`. Disable the flag to use "
                "per-head QK normalization."
            )
        _validate_norm_across_tp_kernel(
            "qk", "Q/K", resolved_qk_norm, layernorm_fusion, rmsnorm_fusion
        )

    effective_num_kv_heads = num_kv_heads or num_attention_heads
    if (
        use_qk_norm
        and qk_norm_type == "across_heads"
        and effective_num_kv_heads != num_attention_heads
        and not qk_norm_separate
    ):
        head_size = hidden_size // num_attention_heads
        q_norm_size = num_attention_heads // model_parallel_size * head_size
        k_norm_size = effective_num_kv_heads // model_parallel_size * head_size
        raise ValueError(
            "QK normalization cannot share query and key norm parameters because "
            f"their normalized sizes differ (query={q_norm_size}, "
            f"key={k_norm_size}). This happens when "
            "`qk_norm_type='across_heads'` is used with GQA/MQA. Set "
            "`qk_norm_separate=True`, use `qk_norm_type='per_head'`, or set "
            "`num_kv_heads` equal to "
            "`num_attention_heads`."
        )


def _validate_v_norm_args(
    use_v_norm,
    v_norm,
    v_norm_type,
    v_norm_across_tp,
    norm,
    layernorm_fusion,
    rmsnorm_fusion,
    te_mha=False,
):
    """Validate V normalization options before model construction."""
    if use_v_norm and te_mha:
        raise ValueError(
            "`use_v_norm=True` is not supported with `te_mha`/`te_fp8_mha`: "
            "Transformer Engine attention computes Q/K/V internally and does not "
            "apply V normalization."
        )

    if v_norm_type not in ("per_head", "across_heads"):
        raise ValueError(
            f"Invalid v_norm_type {v_norm_type!r}; expected "
            "'per_head' or 'across_heads'."
        )

    if not use_v_norm:
        if v_norm is not None:
            raise ValueError("Setting `v_norm` requires `use_v_norm=True`.")
        if v_norm_type != "per_head":
            raise ValueError("Setting `v_norm_type` requires `use_v_norm=True`.")
        if v_norm_across_tp:
            raise ValueError("`v_norm_across_tp=True` requires `use_v_norm=True`.")
        return

    if v_norm_across_tp:
        if v_norm_type != "across_heads":
            raise ValueError(
                "`v_norm_across_tp=True` requires "
                "`v_norm_type='across_heads'`. Disable the flag to use "
                "per-head V normalization."
            )
        _validate_norm_across_tp_kernel(
            "v", "V", v_norm or norm, layernorm_fusion, rmsnorm_fusion
        )


DEFAULT_WEIGHT_DECAY_EXCLUSIONS = ("norms", "biases")
WEIGHT_DECAY_EXCLUDE_GROUPS = (
    *DEFAULT_WEIGHT_DECAY_EXCLUSIONS,
    "input_embeddings",
    "position_embeddings",
    "output_layer",
    "router",
    "non_matrix",
)


def _validate_weight_decay_args(
    weight_decay,
    weight_decay_exclude,
    no_weight_tying,
    pos_emb,
    moe_num_experts,
):
    """Validate the weight decay exemption options before model construction."""
    if weight_decay_exclude is None:
        return
    if weight_decay == 0:
        raise ValueError(
            "`weight_decay_exclude` cannot be set when `weight_decay` is 0."
        )

    exclude = weight_decay_exclude
    unknown = [group for group in exclude if group not in WEIGHT_DECAY_EXCLUDE_GROUPS]
    if unknown:
        raise ValueError(
            f"Unknown `weight_decay_exclude` group(s) {unknown}; choose from "
            + ", ".join(repr(group) for group in WEIGHT_DECAY_EXCLUDE_GROUPS)
            + "."
        )

    if not no_weight_tying and ("input_embeddings" in exclude) != (
        "output_layer" in exclude
    ):
        raise ValueError(
            "With tied embeddings (`no_weight_tying: false`) the input embedding "
            "and the output layer are the same tensor, so exempting one exempts "
            "the other. List both 'input_embeddings' and 'output_layer' in "
            "`weight_decay_exclude`, or neither."
        )

    if "position_embeddings" in exclude and pos_emb not in ("learned", "rpe"):
        raise ValueError(
            "`weight_decay_exclude: ['position_embeddings']` requires learned "
            f"position parameters (`pos_emb: learned` or `rpe`), but `pos_emb` is "
            f"{pos_emb!r}."
        )

    if "router" in exclude and moe_num_experts <= 1:
        raise ValueError(
            "`weight_decay_exclude: ['router']` requires a mixture-of-experts "
            "model (`moe_num_experts` > 1)."
        )


def _reject_renamed_args(config):
    if "use_qk_layernorm" in config:
        raise ValueError(
            "`use_qk_layernorm` was renamed to `use_qk_norm`. Q/K norm weights are "
            "now stored as `q_layernorm`/`k_layernorm` with a different shape, so "
            "checkpoints trained with the old flag will not load."
        )


BASE_CLASSES = [
    NeoXArgsDeepspeedRunner,
    NeoXArgsDeepspeedConfig,
    NeoXArgsModel,
    NeoXArgsMoE,
    NeoXArgsLRScheduler,
    NeoXArgsOptimizer,
    NeoXArgsTokenizer,
    NeoXArgsTraining,
    NeoXArgsParallelism,
    NeoXArgsLogging,
    NeoXArgsTextgen,
    NeoXArgsOther,
]

DEEPSPEED_ARG_CLASSES = [NeoXArgsDeepspeedRunner, NeoXArgsDeepspeedConfig]
NEOX_ARG_CLASSES = [i for i in BASE_CLASSES if i not in DEEPSPEED_ARG_CLASSES]

if "DLTS_HOSTFILE" in os.environ:
    DLTS_HOSTFILE = os.environ["DLTS_HOSTFILE"]


@dataclass
class NeoXArgs(*BASE_CLASSES):
    """
    data class containing all configurations

    NeoXArgs inherits from a number of small configuration classes
    """

    ############################################################################################################################
    # start of instantiation

    def __post_init__(self):
        """
        after initialization of default or loaded values
        a number of functions are performed in order to
        calculate values, assert consistency and do typechecking.
        """
        if not NeoXArgs.validate_keys():
            raise ValueError(
                self.__class__.__name__
                + ".__post_init__() NeoXArgs keys cannot be validated"
            )

        self.enable_logging()

        self._derived_defaults = [
            key for key in DERIVED_DEFAULT_ARGS if getattr(self, key) is None
        ]
        self.calculate_derived()

        if not self.validate_types():
            raise ValueError(
                self.__class__.__name__
                + ".__post_init__() NeoXArgs types cannot be validated"
            )

        if not self.validate_values():
            raise ValueError(
                self.__class__.__name__
                + ".__post_init__() NeoXArgs values cannot be validated"
            )

    def build_tokenizer(self):
        self.tokenizer = build_tokenizer(self)

    def initialize_tensorboard_writer(self):
        if self.tensorboard_dir and self.rank == 0:
            try:
                from torch.utils.tensorboard import SummaryWriter

                print("> setting up tensorboard ...")
                self.tensorboard_writer = SummaryWriter(log_dir=self.tensorboard_dir)
            except (ModuleNotFoundError, ImportError):
                print(
                    "WARNING: TensorBoard writing requested but is not "
                    "available (are you using PyTorch 1.1.0 or later and do you have tensorboard installed?), "
                    "no TensorBoard logs will be written.",
                    flush=True,
                )

    def initialize_comet(self):
        if self.use_comet and self.rank == 0:
            try:
                import comet_ml

                # Deactivate output logging to avoid any potential interference with Tee
                self.comet_experiment = comet_ml.start(
                    workspace=self.comet_workspace,
                    project=self.comet_project,
                    experiment_config=comet_ml.ExperimentConfig(
                        auto_output_logging=False
                    ),
                )
                self.comet_experiment.__internal_api__log_parameters__(
                    self.all_config,
                    framework="gpt-neox",
                    source="manual",
                    flatten_nested=True,
                )

                if self.comet_experiment_name:
                    self.comet_experiment.set_name(self.comet_experiment_name)

                if self.comet_tags:
                    self.comet_experiment.add_tags(self.comet_tags)

                if self.comet_others:
                    self.comet_experiment.log_others(self.comet_others)

                logging.info("> setting up comet ...")
            except ImportError as e:
                logging.error(
                    f'{FAIL} importing comet. Comet can be installed with "pip install comet_llm". See https://github.com/comet-ml/comet-llm for more info. Full error is:'
                )
                raise e
            except Exception as e:
                logging.error(
                    f'{FAIL} Error setting up Comet. Either set "use_comet: False" in your configuration file, or resolve the issue with Comet. Full error is:',
                )
                raise e

    @staticmethod
    def _strip_deprecated_config_keys(config: Dict) -> Dict:
        config = config.copy()
        for old, new in DEPRECATED_ARGS.items():
            if old not in config:
                continue
            value = config.pop(old)
            if new is None:
                hint = (
                    MUP_ARGS_REMOVED
                    if "mup" in old or "base_shapes" in old
                    else "delete it from your config."
                )
                raise ValueError(
                    f"Configuration option '{old}' has been removed; {hint}"
                )
            if new in config:
                raise ValueError(
                    f"Configuration sets both '{old}: {value}' and "
                    f"'{new}: {config[new]}'. '{old}' is deprecated: "
                    f"remove it and keep only '{new}'."
                )
            config[new] = value
            logging.warning(
                f"Configuration option '{old}' is deprecated and used as "
                f"'{new}: {value}'; use '{new}' instead."
            )
        return config

    @classmethod
    def from_ymls(cls, paths_to_yml_files: List[str], overwrite_values: Dict = None):
        """
        instantiates NeoXArgs while reading values from yml files

        paths_to_yml_files: list of paths to yml files

        overwrite_values: If provided, overwrite any values in the yamls with these values
        """

        print(cls.__name__ + ".from_ymls() " + str(paths_to_yml_files), flush=True)

        # initialize an empty config dictionary to be filled by yamls
        config = dict()
        config_files = dict()
        # iterate of all to be loaded yaml files
        for conf_file_name in paths_to_yml_files:
            # load file
            with open(conf_file_name) as conf_file:
                conf = yaml.load(conf_file, Loader=yaml.FullLoader)

            # check for key duplicates and load values
            for conf_key, conf_value in conf.items():
                if conf_key in config:
                    raise ValueError(
                        f"Conf file {conf_file_name} has the following duplicate keys with previously loaded file: {conf_key}"
                    )

                conf_key_converted = conf_key.replace(
                    "-", "_"
                )  # TODO remove replace and update configuration files?
                config[conf_key_converted] = conf_value

            # load original config files to save unchanged with checkpoint
            # saving the original config retains comments
            filename = os.path.basename(conf_file_name)
            assert (
                filename not in config_files
            ), "At least two config files have the same filename. This will result in conflicts when saving out configs with the checkpoint in one single directory. Please use unique names for configs."
            config_files[filename] = open(conf_file_name).read()

        # add config file content to neox args to make them accessible in code
        # this is used when saving checkpoints
        config["config_files"] = config_files

        # Configuration parameters not specified
        params_not_in_config = sorted(
            list(set(cls.__dataclass_fields__.keys()) - set(config.keys()))
        )
        if len(params_not_in_config) > 0:
            logging.debug(
                cls.__name__
                + ".from_ymls() Configuration parameters not specified (using defaults): "
                + ", ".join(params_not_in_config)
            )

        if overwrite_values is not None:
            for k, v in overwrite_values.items():
                config[k] = v

        # Accept obsolete configuration keys so older configs continue to load.
        config = cls._strip_deprecated_config_keys(config)

        # instantiate class and return
        # duplicate values and unrecognized keys are again checked upon instantiation
        _reject_renamed_args(config)
        return cls(**config)

    @classmethod
    def from_dict(cls, args_dict: Dict):
        """
        instantiates NeoXArgs while reading values from input dict
        """
        config = cls._strip_deprecated_config_keys(args_dict)
        _reject_renamed_args(config)
        return cls(**config)

    ############################################################################################################################
    # start of command line args interface

    @classmethod
    def consume_deepy_args(cls, input_args=None):
        """
        entry point for deepy.py configuring and consuming command line arguments.

        We can use `--wandb_group` / `--wandb_team` to overwrite those args from the command line, otherwise the value from the config is taken.
        """

        parser = argparse.ArgumentParser(
            description="GPT-NeoX Configuration", allow_abbrev=False
        )

        group = parser.add_argument_group(title="Training Configuration")

        group.add_argument(
            "user_script",
            type=str,
            help="User script to launch, followed by any required " "arguments.",
        )

        group.add_argument(
            "--conf_dir",
            "-d",
            type=str,
            default=None,
            help="Directory to prefix to all configuration file paths",
        )

        group.add_argument(
            "conf_file",
            type=str,
            nargs="+",
            help="Configuration file path. Multiple files can be provided and will be merged.",
        )

        group = parser.add_argument_group(title="Weights and Biases monitoring args")

        group.add_argument(
            "--wandb_group",
            type=str,
            default=None,
            help='Weights & Biases group name - used to group together "runs".',
        )
        group.add_argument(
            "--wandb_run_name",
            type=str,
            default=None,
            help="Weights & Biases run name for the current experiment.",
        )
        group.add_argument(
            "--wandb_team",
            type=str,
            default=None,
            help="Weights & Biases team name.",
        )

        group = parser.add_argument_group(title="Eval args")

        group.add_argument(
            "--eval_tasks",
            type=str,
            nargs="+",
            default=None,
            help="Optionally overwrite eval tasks to run for eval.py",
        )
        group.add_argument(
            "--iteration",
            type=int,
            default=None,
            help="Iteration to load checkpoint from in the eval.py and generate.py scripts. If None is provided, uses the latest iteration.",
        )
        group.add_argument(
            "--eval_results_prefix",
            type=str,
            default=None,
            help="prefix to append to eval results file",
        )
        parser.add_argument(
            "-H",
            "--hostfile",
            type=str,
            help="Hostfile path (in MPI style) that defines the "
            "resource pool available to the job (e.g., "
            "worker-0 slots=4)",
        )
        group = parser.add_argument_group(title="Generation args")
        group.add_argument(
            "-i",
            "--sample_input_file",
            type=str,
            default=None,
            help="Optionally overwrite `sample_input_file` for generate.py",
        )
        group.add_argument(
            "-o",
            "--sample_output_file",
            type=str,
            default=None,
            help="Optionally overwrite `sample_output_file` for generate.py",
        )

        tuning = parser.add_argument_group(title="DeepSpeed Autotuning")
        tuning.add_argument(
            "--autotuning",
            type=str,
            default=None,
            choices=("tune", "run"),
            help="Use DeepSpeed's autotuning feature to optimize certain hyperparameters. For more details refer to documentation here: https://www.deepspeed.ai/tutorials/autotuning/",
        )
        args_parsed = parser.parse_args(input_args)

        # Validate user_script exists
        assert os.path.exists(
            args_parsed.user_script
        ), f"User script could not be found: {args_parsed.user_script}"

        # load config files
        conf_files = args_parsed.conf_file
        if args_parsed.conf_dir:
            conf_files = [os.path.join(args_parsed.conf_dir, f) for f in conf_files]

        # enables us to pass in `125M` instead of `125M.yml`
        conf_files = [
            (cf if (cf.endswith(".yml") or cf.endswith(".json")) else cf + ".yml")
            for cf in conf_files
        ]

        # determine overwrite values
        overwrite_values = dict()
        for k, v in vars(args_parsed).items():
            if k == "autotuning" and v is not None:
                overwrite_values["autotuning_run"] = v
            elif k not in ["conf_dir", "conf_file"] and v is not None:
                overwrite_values[k] = v

        # load args
        neox_args = cls.from_ymls(
            paths_to_yml_files=conf_files, overwrite_values=overwrite_values
        )

        if neox_args.use_wandb:
            try:
                import wandb

                # Check if the W&B group name is configured
                if neox_args.wandb_group is None:
                    # Set a randomized string as group name if no group name is provided
                    neox_args.wandb_group = wandb.sdk.lib.runid.generate_id()
                else:
                    # Concatenate the W&B group name with a randomized string to ensure uniqueness.
                    neox_args.wandb_group += "_" + wandb.sdk.lib.runid.generate_id()
            except ModuleNotFoundError as e:
                if e.name == "wandb":
                    e.msg += "\nWeights & Biases monitoring was requested but `wandb` was not found. Install `wandb` to use Weights & Biases, or set the `use_wandb` configuration option to a boolean false to disable Weights & Biases logging."
                raise e

            neox_args.wandb_group += "_" + wandb.util.generate_id()

        if not neox_args.quiet:
            neox_args.print()

        return neox_args

    @classmethod
    def consume_neox_args(cls, overwrite_values=None, input_args=None):
        """
        Deepspeed launcher needs to pass the arguments for `pretrain_gpt2.py` across to all machines.

        In order not to have any problems with different configs being mismatched across machines, we instead read the .yaml configuration file from the main rank,
        then serialize the arguments to a dictionary, which the deepspeed launcher broadcasts to all machines (`--megatron_config`).

        We then instantiate a new NeoXArgs from the dictionary (`.from_dict`). This should ensure args are never inconsistent across machines.
        """

        parser = argparse.ArgumentParser(
            description="GPT-NeoX Configuration", allow_abbrev=False
        )
        parser.add_argument(
            "--megatron_config",
            type=str,
            default=None,
            help="json dict dumped as string in NeoXArgs.get_deepspeed_main_args()",
        )
        parser.add_argument(
            "--deepspeed_config",
            type=str,
            default=None,
            help="Only need this (at this stage) for autotuning",
        )
        args_parsed, _ = parser.parse_known_args(input_args)
        megatron_config = json.loads(
            zlib.decompress(base64.urlsafe_b64decode(args_parsed.megatron_config))
        )
        if args_parsed.deepspeed_config is not None:
            overwrite_values = cls.set_up_autotuning(
                args_parsed.deepspeed_config, overwrite_values
            )
        if overwrite_values is not None:
            megatron_config.update(overwrite_values)
        return cls.from_dict(args_dict=megatron_config)

    @staticmethod
    def set_up_autotuning(encoded_config, overwrite_values):
        config = json.loads(base64.urlsafe_b64decode(encoded_config).decode("utf-8"))
        overwrite_values = overwrite_values if overwrite_values else {}
        for tuning_param in AUTOTUNING_ARGS:
            # TODO: This is for autotuning specifically, may cause surprises for someone with a weird setup
            if tuning_param in config:
                overwrite_values[tuning_param] = config[tuning_param]
        return overwrite_values

    @staticmethod
    def convert_key_value_to_command_line_arg(k, v):
        if isinstance(v, bool):
            if v:
                return [f"--{k}"]
            else:
                return []
        if v is None:
            return []
        return [f"--{k}", str(v)]

    def get_extra_deepspeed_args(self):
        """
        Sets up the extra arguments for deepspeed. This is done by reading in the `deepspeed_extra_args` dictionary from
            the configuration file, and then adding any arguments where values differ from those specified in the dataclass.
        """
        neox_args = self.get_parent_class_value_dict(
            *self.__class__.__bases__, only_non_defaults=True
        )

        extra_ds_args = dict()

        for key, value in self.deepspeed_extra_args.items():
            # Check to make sure the key is not already changed from defaults, and raise an exception if it is
            # This is to prevent users from accidentally writing arguments both in deepspeed_extra_args and in the base level
            # of the configuration file
            if key in neox_args:
                raise ValueError(
                    f"Key {key} is already specified elsewhere. Reading in a different value from the 'deepspeed_extra_args' option in the configuration file will cause undefined behavior."
                )
            extra_ds_args[key] = value

        return extra_ds_args

    def get_deepspeed_main_args(self):
        args_list = list()

        if self.autotuning_run is not None:
            args_list.extend(
                self.convert_key_value_to_command_line_arg(
                    "autotuning", self.autotuning_run
                )
            )

        # get deepspeed runner args, and only pass them in to deepspeed launcher if they differ from defaults
        for key, default_value in NeoXArgsDeepspeedRunner().defaults():
            if key == "autotuning_run":
                continue
            configured_value = getattr(self, key)

            if key == "force_multi":
                if self.deepspeed_slurm or self.deepspeed_mpi:
                    configured_value = True
            if configured_value != default_value:
                args_list.extend(
                    self.convert_key_value_to_command_line_arg(key, configured_value)
                )

        if self.deepspeed_slurm:
            comment = getattr(self, "comment")
            if comment:
                args_list.extend(
                    self.convert_key_value_to_command_line_arg("comment", comment)
                )
            account = getattr(self, "account")
            if account:
                args_list.extend(
                    self.convert_key_value_to_command_line_arg("account", account)
                )

            # master_address = os.environ['SLURM_JOB_NODELIST'].split('\n')[0]
            # args_list.extend(
            #    self.convert_key_value_to_command_line_arg('master_addr', master_address)
            # )

        if "DLTS_HOSTFILE" in os.environ:
            args_list.extend(
                self.convert_key_value_to_command_line_arg(
                    "hostfile", os.environ["DLTS_HOSTFILE"]
                )
            )

        if "MASTER_ADDR" in os.environ:
            args_list.extend(
                self.convert_key_value_to_command_line_arg(
                    "master_addr", os.environ["MASTER_ADDR"]
                )
            )

        if (
            "--include" in args_list or "--exclude" in args_list
        ) and "--num_gpus" in args_list:
            print(
                "WARNING: both --include/--exclude and num_gpus were specified simultaneously - overriding num_gpus with --include/--exclude"
            )
            # cannot specify these both simultaneously, remove num_gpus from list
            idx = args_list.index("--num_gpus")
            # pop twice, once for the arg, once for its value
            args_list.pop(idx)
            args_list.pop(idx)

        # add user script
        args_list.append(self.user_script)

        self.configure_distributed_args()
        cwd = Path.cwd()

        # get deepspeed_config
        args_list.append("--deepspeed_config")

        if self.autotuning_run is not None:
            ds_fp = cwd / Path("ds_config.json")
            if self.rank == 0:
                with open(ds_fp, mode="w") as ds_file:
                    json.dump(self.deepspeed_config, ds_file)
            args_list.append(str(ds_fp))
        else:
            encoded_ds_config = base64.urlsafe_b64encode(
                json.dumps(self.deepspeed_config).encode("utf-8")
            ).decode("utf-8")
            args_list.append(encoded_ds_config)

        # get all config values
        args_list.append("--megatron_config")
        neox_args = self.get_parent_class_value_dict(
            *self.__class__.__bases__, only_non_defaults=True
        )
        for key in self._derived_defaults:
            neox_args.pop(key, None)
        # Linux limits a single argument to 128 KiB, and long lists of data paths
        # exceed that unless the config is compressed
        encoded_mega_config = base64.urlsafe_b64encode(
            zlib.compress(json.dumps(neox_args).encode("utf-8"))
        ).decode("utf-8")
        args_list.append(str(encoded_mega_config))
        return args_list

    ############################################################################################################################
    # start of calculated properties

    @property
    def deepspeed_config(self) -> dict:
        """
        returns a dict containing variables within deepspeed config
        """
        config = self.get_parent_class_value_dict_extra_ds(
            NeoXArgsDeepspeedConfig, only_non_defaults=True
        )
        precision = _resolve_precision(self.precision, config)
        if precision == "fp16":
            config["fp16"] = {**FP16_DEFAULTS, **config["fp16"]}
        elif precision == "bfloat16":
            config["bf16"] = {**BF16_DEFAULTS, **config["bf16"]}
        return config

    @property
    def deepspeed_runner(self) -> dict:
        """
        returns variables within deepspeed runner
        """
        return self.get_parent_class_value_dict(NeoXArgsDeepspeedRunner)

    @property
    def megatron_config(self) -> dict:
        """
        returns variables within megatron args
        """
        return self.get_parent_class_value_dict(*NEOX_ARG_CLASSES)

    @property
    def all_config(self) -> dict:
        """
        returns variables of all args
        """
        return self.get_parent_class_value_dict(*BASE_CLASSES)

    def get_parent_class_value_dict(
        self, *parent_classes, only_non_defaults=False
    ) -> dict:
        """
        takes a sequence of parent classes and returns corresponding values (with defaults set)
        """
        # TODO no Nones or non-defaults
        result = dict()
        for parent in parent_classes:
            for key, default_value in parent().defaults():
                if key in ["tokenizer", "tensorboard_writer", "adlr_autoresume_object"]:
                    continue
                if only_non_defaults:
                    value = getattr(self, key)
                    if value == default_value:
                        continue
                result[key] = getattr(self, key)
        return result

    def get_parent_class_value_dict_extra_ds(
        self, *parent_classes, only_non_defaults=False
    ) -> dict:
        """
        Takes a sequence of parent classes and returns corresponding values (with defaults set).
        Also adds in any extra deepspeed arguments that are specified in the configuration file.

        Args:
            parent_classes: sequence of parent classes
            only_non_defaults: if True, only returns values that differ from defaults

        Returns:
            dict of arguments and values

        """
        # TODO no Nones or non-defaults
        result = dict()
        for parent in parent_classes:
            for key, default_value in parent().defaults():
                if key in [
                    "tokenizer",
                    "tensorboard_writer",
                    "adlr_autoresume_object",
                    "deepspeed_extra_args",
                ]:
                    continue
                if only_non_defaults:
                    value = getattr(self, key)
                    if value == default_value:
                        continue
                result[key] = getattr(self, key)

        if self.deepspeed_extra_args is not None:
            extra_ds_args = self.get_extra_deepspeed_args()
            result.update(extra_ds_args)

        return result

    @property
    def params_dtype(self):
        """
        returns the datatype on the basis of configured precision
        """
        if self.precision == "fp16":
            return torch.half
        elif self.precision == "bfloat16":
            return torch.bfloat16
        else:
            return torch.float

    ############################################################################################################################
    # start of logging and output

    def enable_logging(self):
        """
        enable Tee logs based on the configured logdir
        """
        if self.quiet:
            ds_logger.setLevel(logging.WARNING)
        if self.log_dir:
            os.makedirs(self.log_dir, exist_ok=True)
            hostname = gethostname()
            file_prefix = os.path.join(self.log_dir, hostname)
            Tee(file_prefix + "_stdout.txt", err=False)
            Tee(file_prefix + "_stderr.txt", err=True)

    def print(self):
        """Print arguments."""
        if self.rank == 0 or self.rank is None:
            print("-------------------- arguments --------------------", flush=True)
            str_list = []
            for arg in vars(self):
                if arg.startswith("_"):
                    continue
                # add arg + value
                dots = "." * (32 - len(arg))
                value = getattr(self, arg)
                print_str = "  {} {} {}".format(arg, dots, value)

                # add info 'default or updated'
                field_def = self.__dataclass_fields__.get(arg)
                if field_def is not None:
                    default_info = (
                        "default" if value == field_def.default else "updated"
                    )
                else:
                    default_info = ""
                dots = "." * (64 - len(print_str))
                print_str += dots
                str_list.append({"print_str": print_str, "default_info": default_info})

            for arg in sorted(
                sorted(str_list, key=lambda x: x["print_str"].lower()),
                key=lambda x: x["default_info"],
                reverse=True,
            ):
                print(arg["print_str"] + arg["default_info"], flush=True)
            print("---------------- end of arguments ----------------", flush=True)

    ############################################################################################################################
    # start of calculations and derived values

    def configure_distributed_args(self):
        """
        Configures distributed training arguments from local variables set by deepspeed launcher.
        """
        if self.deepspeed_mpi:
            from deepspeed.comm import mpi_discovery

            mpi_discovery()

        if self.deepspeed_slurm:
            os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
            os.environ["RANK"] = os.environ["SLURM_PROCID"]
            os.environ["WORLD_SIZE"] = (
                os.environ["SLURM_NTASKS"]
                if os.environ.get("SLURM_NTASKS") is not None
                else str(
                    int(os.environ["SLURM_NNODES"])
                    * int(os.environ["SLURM_NTASKS_PER_NODE"])
                )
            )

        self.update_value("local_rank", int(os.getenv("LOCAL_RANK", "0")))
        self.update_value("rank", int(os.getenv("RANK", "0")))
        self.update_value("world_size", int(os.getenv("WORLD_SIZE", "1")))

        if self.rank == 0:
            print(
                self.__class__.__name__
                + ".configure_distributed_args() using world size: {} and model-parallel size: {} ".format(
                    self.world_size, self.model_parallel_size
                ),
                flush=True,
            )

    @staticmethod
    def calculate_batch_parameters(
        dp_world_size, train_batch=None, micro_batch=None, grad_acc=None
    ):
        # all values are provided nothing needs to be set
        if train_batch is not None and micro_batch is not None and grad_acc is not None:
            return train_batch, micro_batch, grad_acc

        # gradient_accumulation_steps needs to be set
        elif train_batch is not None and micro_batch is not None:
            grad_acc = train_batch // micro_batch
            grad_acc //= dp_world_size

        # micro_batch_per_gpu needs to be set
        elif train_batch is not None and grad_acc is not None:
            micro_batch = train_batch // dp_world_size
            micro_batch //= grad_acc

        # train_batch_size needs to be set
        elif micro_batch is not None and grad_acc is not None:
            train_batch = micro_batch * grad_acc
            train_batch *= dp_world_size

        # gradient_accumulation_steps and micro_batch_per_gpus is set
        elif train_batch is not None:
            grad_acc = 1
            micro_batch = train_batch // dp_world_size

        # train_batch_size and gradient_accumulation_step is set
        elif micro_batch is not None:
            train_batch = micro_batch * dp_world_size
            grad_acc = 1

        # either none of the three parameters are provided or just gradient_accumulation_step is provided
        else:
            assert (
                False
            ), "Either train_batch_size or train_micro_batch_size_per_gpu needs to be provided"
        return int(train_batch), int(micro_batch), int(grad_acc)

    @staticmethod
    def check_batch_parameters(dp_world_size, train_batch, micro_batch, grad_acc):
        assert (
            train_batch > 0
        ), f"Train batch size: {train_batch} has to be greater than 0"

        assert (
            micro_batch > 0
        ), f"Micro batch size per gpu: {micro_batch} has to be greater than 0"

        assert (
            grad_acc > 0
        ), f"Gradient accumulation steps: {grad_acc} has to be greater than 0"

        assert train_batch == micro_batch * grad_acc * dp_world_size, (
            f"Check batch related parameters. train_batch_size is not equal"
            " to micro_batch_per_gpu * gradient_acc_step * world_size \n"
            f"{train_batch} != {micro_batch} * {grad_acc} * {dp_world_size}"
        )

    def calculate_derived(self):
        """
        Derives additional configuration values necessary for training from the current config
        """

        # number of gpus
        # Get number of GPUs param or hostfile to determine train_batch_size
        global_num_gpus = getattr(self, "global_num_gpus", None)
        if global_num_gpus is None:
            if self.hostfile is not None or os.path.exists(DLTS_HOSTFILE):
                hostfile_path = self.hostfile or DLTS_HOSTFILE
                resources = obtain_resource_pool(
                    hostfile_path, self.include or "", self.exclude or ""
                )
                if self.num_nodes is not None and self.num_nodes > 0:
                    resources = {
                        k: resources[k]
                        for k in list(resources.keys())[: self.num_nodes]
                    }
                global_num_gpus = sum(map(len, resources.values()))
                if self.num_gpus is not None and self.num_gpus > 0:
                    global_num_gpus = self.num_gpus * len(resources)
            else:
                global_num_gpus = torch.cuda.device_count()
            self.update_value("global_num_gpus", global_num_gpus)

        logging.info(
            self.__class__.__name__
            + ".calculate_derived() "
            + f"Total number of GPUs determined to be: {global_num_gpus}"
        )

        # get world size in the model/pipe parallel case, the actual `world size` deepspeed uses is the size of the
        # data-parallel group, or (num_gpus / mp_size) / pp_size
        pp_size = self.pipe_parallel_size
        pp_size = pp_size if pp_size >= 1 else 1
        mp_size = self.model_parallel_size
        mp_size = mp_size if mp_size >= 1 else 1
        self.update_value("model_parallel_size", mp_size)

        # pp_size and mp_size are only used here to compute dp world size and nowhere else.
        dp_world_size = (global_num_gpus / pp_size) / mp_size
        if not (dp_world_size % 1 == 0):
            error_message = (
                f"{ERROR}"
                + self.__class__.__name__
                + ".calculate_derived() "
                + f"(global_num_gpus / pp_size) / mp_size [({global_num_gpus} / {pp_size}) / {mp_size}] must be a whole number"
            )
            logging.error(error_message)
            raise AssertionError(error_message)

            # Automatically derive train_batch_size = train_micro_batch_size_per_gpu*global_num_gpus*gradient_accumulation_steps
        (
            train_batch_size,
            train_micro_batch_size_per_gpu,
            gradient_accumulation_steps,
        ) = self.calculate_batch_parameters(
            dp_world_size=dp_world_size,
            train_batch=self.train_batch_size,
            micro_batch=self.train_micro_batch_size_per_gpu,
            grad_acc=self.gradient_accumulation_steps,
        )
        self.check_batch_parameters(
            dp_world_size=dp_world_size,
            train_batch=train_batch_size,
            micro_batch=train_micro_batch_size_per_gpu,
            grad_acc=gradient_accumulation_steps,
        )
        self.update_values(
            {
                # batch size params
                "train_batch_size": train_batch_size,
                "train_micro_batch_size_per_gpu": train_micro_batch_size_per_gpu,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "batch_size": train_micro_batch_size_per_gpu,
            }
        )

        # Keep one copy of each precision section when serializing to workers.
        # Both NeoX and DeepSpeed must select the same model dtype.
        config = self.get_parent_class_value_dict_extra_ds(
            NeoXArgsDeepspeedConfig, only_non_defaults=True
        )
        self.precision = _resolve_precision(self.precision, config)
        self.fp16 = config.get("fp16")
        self.bf16 = config.get("bf16")
        if self.deepspeed_extra_args is not None:
            self.deepspeed_extra_args = {
                key: value
                for key, value in self.deepspeed_extra_args.items()
                if key not in ("fp16", "bf16", "bfloat16")
            }

        if self.precision == "bfloat16":
            zero_stage = (self.zero_optimization or ZERO_DEFAULTS)["stage"]
            if self.data_types is None:
                fp32_grad_accum = False
            else:
                fp32_grad_accum = self.data_types.get("grad_accum_dtype") == "fp32"
            if (zero_stage > 0) and (pp_size > 0) and not fp32_grad_accum:
                # Remove this code when this issue is resolved
                # https://github.com/microsoft/DeepSpeed/issues/1835
                logging.warn(
                    "Outstanding DeepSpeed issue means that pp>0, zero1, and bf16 will break without fp32 grads"
                )

        # zero optimization
        if self.zero_optimization is None:
            self.zero_optimization = copy.deepcopy(
                ZERO_DEFAULTS
            )  # a dict is overwritten and not updated key by key
        try:
            stage = self.zero_optimization["stage"]
            if stage in (0, 1, 2, 3):
                self.update_values(
                    {
                        "zero_stage": self.zero_optimization.get(
                            "stage", ZERO_DEFAULTS["stage"]
                        ),
                    }
                )
            else:
                assert (
                    self.autotuning is not None
                ), f"Zero Stage must be an integer unless you are doing autotuning, not {stage}"
        except KeyError as ke:
            print(f"Zero Optimization config: {self.zero_optimization}")
            raise ke

        # optimizer and scheduler
        if self.weight_decay_exclude is None and self.weight_decay != 0:
            self.weight_decay_exclude = list(DEFAULT_WEIGHT_DECAY_EXCLUSIONS)
        opt_params = self.optimizer or {
            "type": OPT_DEFAULT,
            "params": OPT_PARAMS_DEFAULTS,
        }
        self.update_values(
            {
                "optimizer_type": opt_params.get("type", OPT_DEFAULT),
                "lr": opt_params["params"].get("lr", OPT_PARAMS_DEFAULTS["lr"]),
            }
        )

        if self.optimizer_type.lower() == "onebitadam":
            assert (
                self.train_iters is not None
            ), "OneBitAdam requires train_iters to be specified"

            # onebitadam needs to instantiated by deepspeed, and so we need to pass deepspeed scheduler args
            # for all other optimizers, the scheduling is handled by megatron
            self.scheduler = {
                "type": "WarmupDecayLR",  # for now this is the only ds scheduler offering decay
                "params": {
                    "warmup_min_lr": 0,
                    "warmup_max_lr": self.lr,
                    "warmup_num_steps": int(self.train_iters * self.warmup),
                    "total_num_steps": self.lr_decay_iters or self.train_iters,
                },
            }

        # Update 'is pipe parallel' flag
        # if we set pipe_parallel_size to 0, GPT2ModelPipe.to_sequential() is called, and we run training with
        # the sequential model without the PipelineModule wrapper to avoid the overhead it incurs
        self.update_value("is_pipe_parallel", self.pipe_parallel_size >= 1)

        # MoE config
        if self.moe_num_experts > 1:
            assert (
                self.zero_optimization["stage"] < 2
            ), "MoE is not compatible with zero stages 2 and 3"

            if self.moe_router_type == "topk":
                logging.warning(
                    self.__class__.__name__
                    + ".calculate_derived() "
                    + "moe_router_type 'topk' does not apply a load balancing loss "
                    "and is only intended for inference/eval. Training with it can "
                    "silently produce a poorly balanced (misconfigured) MoE model. "
                    "Use moe_router_type 'sinkhorn' for training."
                )

        self.update_value(
            "use_bias_in_attn_linear",
            normalize_attention_bias(self.use_bias_in_attn_linear),
        )

        if self.embedding_dropout is None:
            self.update_value("embedding_dropout", self.hidden_dropout)

        # Attention config
        if self.attention_config is None:
            self.update_value("attention_config", [[["global"], self.num_layers]])
        self.update_value(
            "attention_config",
            expand_attention_types(self.attention_config, self.num_layers),
        )
        assert (
            len(self.attention_config) == self.num_layers
        ), "Length of attention config list must equal num_layers"
        removed = set(self.attention_config) & set(REMOVED_ATTENTION_TYPES)
        if removed:
            raise ValueError(
                f"Attention types {sorted(removed)} used DeepSpeed's block-sparse attention, "
                "which has been removed. For sliding window attention, use flash attention "
                "with sliding_window_width."
            )
        for item in self.attention_config:
            assert (
                item in ATTENTION_TYPE_CHOICES
            ), f"Attention type {item} not recognized"
        _validate_norm_block_types(self.norm_placement, self.attention_config)
        if "gmlp" in self.attention_config or "amlp" in self.attention_config:
            assert (
                not self.partition_activations
            ), "GMLP Blocks are not compatible with partition activations"
        if "mamba" in self.attention_config:
            if isinstance(self.zero_stage, int):
                assert self.zero_stage <= 2, "Zero stage 3 not compatible with Mamba"
            assert (
                self.hidden_dropout == 0.0
            ), "Mamba does not yet have dropout implemented"
        if "rwkv" in self.attention_config:
            assert (
                self.model_parallel_size == 1
            ), "RWKV not currently compatible with model parallelism"
            if isinstance(self.zero_stage, int):
                assert self.zero_stage <= 2, "Zero stage 3 not compatible with RWKV"
            assert (
                self.hidden_dropout == 0.0
            ), "RWKV does not yet have dropout implemented"

        if self.te_mha or self.te_fp8_mha:
            assert self.pos_emb in (
                "rotary",
                "learned",
                "sinusoidal",
                "none",
            ), f"te_mha does not support pos_emb {self.pos_emb}"

        if self.inter_document_attention_masking:
            assert (
                self.dataset_impl == "gpt2" and self.train_impl == "normal"
            ), "inter_document_attention_masking requires dataset_impl gpt2 and train_impl normal"
            assert not (self.soft_prompt_tuning or {}).get(
                "enabled", False
            ), "inter_document_attention_masking does not support soft_prompt_tuning"
            assert (
                not self.curriculum_learning
            ), "inter_document_attention_masking does not support curriculum_learning"
            assert (
                not self.sequence_parallel
            ), "inter_document_attention_masking does not support sequence_parallel"
            assert (
                not self.te_fp8_mha
            ), "inter_document_attention_masking does not support te_fp8_mha"
            assert self.pos_emb in (
                "learned",
                "rotary",
                "alibi",
                "none",
            ), f"inter_document_attention_masking does not support pos_emb {self.pos_emb}"
            if self.te_mha:
                assert set(self.attention_config) <= {"global", "flash"}
                assert packaging.version.Version(
                    version("transformer-engine")
                ) >= packaging.version.Version(
                    "1.12.0"
                ), "inter_document_attention_masking requires Transformer Engine >= 1.12.0"
            else:
                assert set(self.attention_config) == {
                    "flash"
                }, "inter_document_attention_masking requires flash attention in every layer"

        # Multi-query or grouped-query attention settings
        if self.num_kv_heads is not None:
            # need KV heads <= query heads, and KV heads dividing query heads evenly
            assert (
                self.num_attention_heads % self.num_kv_heads == 0
            ), "num_kv_heads must evenly divide num_attention_heads and be no greater than it"

            if self.num_kv_heads < self.num_attention_heads:
                assert all(
                    (attn_type == "flash") or (attn_type == "global")
                    for attn_type in self.attention_config
                ), "GQA / MQA currently only compatible with Flash or standard global/sliding window Attention"
                assert (
                    self.num_kv_heads % self.model_parallel_size == 0
                ), "Number of KV heads must be at least model_parallel_size for now!"
        # Flash attention version >=2.3.0 required to combine Flash + Sliding Window Attention
        if "flash" in self.attention_config:
            _flash_version = packaging.version.Version(version("flash-attn"))
            if self.sliding_window_width is not None:
                assert _flash_version >= packaging.version.Version(
                    "2.3.0"
                ), f"Flash-Attention version ({str(_flash_version)}) must be >= 2.3.0 to support sliding window attention."
            if self.pos_emb == "alibi":
                if not _flash_version >= packaging.version.Version("2.4.0.post1"):
                    print(
                        f"Warning: Flash-Attention version ({str(_flash_version)}) must be >= 2.4.0.post1 to support AliBi. Falling back to flash-attn triton backend, but version 2.4.0.post1 or later will be required in future."
                    )

        # Adding equal dataset weights if none are provided
        if self.train_data_paths and (self.train_data_weights is None):
            self.train_data_weights = [1.0] * len(self.train_data_paths)
        elif self.pos_train_data_paths and (self.train_data_weights is None):
            self.train_data_weights = [1.0] * len(self.pos_train_data_paths)
        if self.valid_data_paths and (self.valid_data_weights is None):
            self.valid_data_weights = [1.0] * len(self.valid_data_paths)
        elif self.pos_valid_data_paths and (self.valid_data_weights is None):
            self.valid_data_weights = [1.0] * len(self.pos_valid_data_paths)
        if self.test_data_paths and (self.test_data_weights is None):
            self.test_data_weights = [1.0] * len(self.test_data_paths)
        elif self.pos_test_data_paths and (self.test_data_weights is None):
            self.test_data_weights = [1.0] * len(self.pos_test_data_paths)

        if self.train_label_data_paths:
            err_str = "Must use `train_label_data_paths` with `train_data_paths`, not `data_path`"
            assert self.train_data_paths and not self.data_path, err_str

        # if a sample input file is provided, default text_gen_type type to input-file
        if self.text_gen_type is None:
            if self.sample_input_file:
                self.update_value("text_gen_type", "input-file")
            else:
                self.update_value("text_gen_type", "unconditional")

    ############################################################################################################################
    # start of validation functions

    @classmethod
    def validate_keys(cls):
        """
        test that there are no duplicate arguments
        """
        source_classes = list(cls.__bases__)
        defined_properties = dict()

        for source_class in source_classes:
            source_vars = list(source_class.__dataclass_fields__)
            for item in source_vars:
                if item in defined_properties.keys():
                    logging.error(
                        f"({cls.__name__}) duplicate of item: {item}, in class {source_class.__name__} and {defined_properties[item]}"
                    )
                    return False
                else:
                    defined_properties[item] = source_class.__name__
        return True

    def _validate_parameterization(self):
        name = self.parameterization
        if self.mup_base_hidden_size is None:
            raise ValueError(f"parameterization: {name} requires mup_base_hidden_size")
        if name == "completep" and self.mup_base_num_layers is None:
            raise ValueError("parameterization: completep requires mup_base_num_layers")
        if not 0.5 <= self.completep_alpha <= 1.0:
            raise ValueError("completep_alpha must be between 0.5 and 1")
        for temp in ("mup_attn_temp", "mup_output_temp"):
            if getattr(self, temp) <= 0:
                raise ValueError(f"{temp} must be greater than zero")
        if self.optimizer_type.lower() not in ("adam", "lion"):
            raise ValueError(
                f"parameterization: {name} supports the adam and lion optimizers"
            )
        unsupported_inits = {
            "orthogonal",
            "scaled_orthogonal",
            "xavier_uniform",
            "xavier_normal",
            "fan_in",
        }
        for init in (self.init_method, self.output_layer_init_method):
            if init in unsupported_inits:
                raise ValueError(
                    f"parameterization: {name} does not support {init} init"
                )
        if (
            name == "completep"
            and self.output_layer_init_method == "layer_scaled_normal"
        ):
            raise ValueError("completep does not support layer_scaled_normal init")
        if self.moe_num_experts > 1:
            raise ValueError(f"parameterization: {name} does not support MoE")
        if self.te_mha or self.te_fp8_mha:
            raise ValueError(
                f"parameterization: {name} does not support Transformer Engine attention"
            )
        unsupported_attention = sorted(
            set(self.attention_config) - {"global", "flash"}
        )
        if unsupported_attention:
            raise ValueError(
                f"parameterization: {name} supports global and flash attention only. "
                "Unsupported attention types: " + ", ".join(unsupported_attention)
            )

    def validate_values(self):
        # the current codebase assumes running with deepspeed only
        if not self.deepspeed:
            return False

        for name, valid in (
            ("temperature", self.temperature >= 0),
            ("top_k", self.top_k >= 0),
            ("top_p", 0 <= self.top_p <= 1),
            ("maximum_tokens", self.maximum_tokens >= 0),
        ):
            if not valid:
                raise ValueError(f"{name} is out of range: {getattr(self, name)}")

        if self.attn_softmax_clipping:
            if self.attn_softmax_clipping_zeta < 1.0:
                raise ValueError(
                    "`attn_softmax_clipping_zeta` must be greater than or equal "
                    "to 1.0."
                )
            if self.attn_softmax_clipping_gamma > 0.0:
                raise ValueError(
                    "`attn_softmax_clipping_gamma` must be less than or equal "
                    "to 0.0."
                )
            if self.te_mha or self.te_fp8_mha:
                raise ValueError(
                    "`attn_softmax_clipping` is not supported with "
                    "`te_mha` or `te_fp8_mha`."
                )
            if "flash" in self.attention_config:
                raise ValueError(
                    "`attn_softmax_clipping` is not supported by attention types: flash."
                )

        # learning rate
        if self.lr is None:
            error_message = (
                f"{FAIL} " + self.__class__.__name__ + ".validate_values() lr is None"
            )
            logging.error(error_message)
            raise ValueError(error_message)
            return False

        # required arguments
        required_args = [
            "num_layers",
            "hidden_size",
            "num_attention_heads",
            "max_position_embeddings",
        ]
        for req_arg in required_args:
            if getattr(self, req_arg) is None:
                error_message = (
                    f"{FAIL}"
                    + self.__class__.__name__
                    + ".validate_values() "
                    + req_arg
                    + " is None."
                )
                logging.error(error_message)
                raise ValueError(error_message)
                return False

        if self.parameterization != "sp":
            self._validate_parameterization()

        for name in ("residual_stream_multiplier", "residual_branch_multiplier"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be greater than zero")

        # Checks.
        if self.hidden_size % self.num_attention_heads != 0 and not (
            "mamba" in self.attention_config
        ):
            error_message = (
                f"{FAIL}"
                + self.__class__.__name__
                + ".validate_values() hidden_size must be divisible by num_attention_heads"
            )
            logging.error(error_message)
            raise ValueError(error_message)
            return False

        if self.rotary_proportional:
            if self.pos_emb != "rotary":
                raise ValueError("`rotary_proportional` requires `pos_emb: rotary`.")
            if not 0 < self.rotary_pct < 1:
                raise ValueError("`rotary_proportional` requires 0 < rotary_pct < 1.")
            head_dim = self.hidden_size // self.num_attention_heads
            rotary_dim = int(head_dim * self.rotary_pct)
            if rotary_dim == 0 or rotary_dim % 2:
                raise ValueError(
                    "`rotary_proportional` requires a positive, even rotated width, "
                    f"but int({head_dim} * {self.rotary_pct}) = {rotary_dim}."
                )

        if self.use_bias_in_attn_linear == "qkv" and (self.te_mha or self.te_fp8_mha):
            raise ValueError(
                "`use_bias_in_attn_linear='qkv'` is not supported with `te_mha`/"
                "`te_fp8_mha`: Transformer Engine's MultiheadAttention has a single "
                "`bias` flag for both the Q/K/V and output projections."
            )

        _validate_norm_placement_args(self)
        if self.norm == "rmsnorm" and (
            self.load or 0 in (self.sandwich_norm_depth_init or {}).values()
        ):
            if self.norm_placement == "sandwich_norm_outside_residual":
                logging.warning(
                    "Use positive attention and MLP gains for sandwich_norm_outside_residual. "
                    "A zero gain, including one restored from a checkpoint, can zero the "
                    "residual stream and prevent learning even with rmsnorm_fusion=False."
                )
            elif (
                self.norm_placement == "sandwich_norm_inside_residual"
                and self.rmsnorm_fusion
            ):
                logging.warning(
                    "Set rmsnorm_fusion=False when training with a zero gain. "
                    "Fused RMSNorm can leave that gain frozen."
                )

        _validate_qk_norm_args(
            use_qk_norm=self.use_qk_norm,
            qk_norm=self.qk_norm,
            qk_norm_type=self.qk_norm_type,
            qk_norm_separate=self.qk_norm_separate,
            qk_norm_across_tp=self.qk_norm_across_tp,
            norm=self.norm,
            layernorm_fusion=self.layernorm_fusion,
            rmsnorm_fusion=self.rmsnorm_fusion,
            hidden_size=self.hidden_size,
            num_attention_heads=self.num_attention_heads,
            num_kv_heads=self.num_kv_heads,
            model_parallel_size=self.model_parallel_size,
            te_mha=self.te_mha or self.te_fp8_mha,
        )

        _validate_v_norm_args(
            use_v_norm=self.use_v_norm,
            v_norm=self.v_norm,
            v_norm_type=self.v_norm_type,
            v_norm_across_tp=self.v_norm_across_tp,
            norm=self.norm,
            layernorm_fusion=self.layernorm_fusion,
            rmsnorm_fusion=self.rmsnorm_fusion,
            te_mha=self.te_mha or self.te_fp8_mha,
        )

        _validate_weight_decay_args(
            weight_decay=self.weight_decay,
            weight_decay_exclude=self.weight_decay_exclude,
            no_weight_tying=self.no_weight_tying,
            pos_emb=self.pos_emb,
            moe_num_experts=self.moe_num_experts,
        )

        if self.moe_num_experts > 1 and self.moe_layer_indices is not None:
            indices = self.moe_layer_indices
            # gmlp, amlp, rwkv and mamba layers have no MLP to replace
            valid = (
                len(indices) > 0
                and len(set(indices)) == len(indices)
                and all(
                    type(i) is int
                    and 0 <= i < self.num_layers
                    and self.attention_config[i]
                    not in ("gmlp", "amlp", "rwkv", "mamba")
                    for i in indices
                )
            )
            if not valid:
                raise ValueError(
                    "moe_layer_indices must list distinct transformer layers, from 0 to "
                    f"{self.num_layers - 1}; got {indices}"
                )

        if self.seq_length is not None:
            if not (self.max_position_embeddings >= self.seq_length):
                error_message = (
                    f"{FAIL}"
                    + self.__class__.__name__
                    + ".validate_values() max_position_embeddings must be bigger or equal seq_length"
                )
                logging.error(error_message)
                raise ValueError(error_message)
                return False

        if not (self.min_lr <= self.lr):
            error_message = (
                "{FAIL}"
                + self.__class__.__name__
                + ".validate_values() min_lr must be smaller or equal lr"
            )
            logging.error(error_message)
            raise ValueError(error_message)
            return False

        if (
            self.save is not None
            and self.checkpoint_factor is None
            and self.extra_save_iters is None
        ):
            error_message = (
                f"{FAIL}"
                + self.__class__.__name__
                + ".validate_values() checkpoint_factor or extra_save_iters must be defined if save is defined"
            )
            logging.error(error_message)
            raise ValueError(error_message)
            return False

        # Parameters sharing does not work with torch DDP.
        if (self.num_unique_layers is not None) and (self.num_layers is not None):
            if not (self.num_unique_layers <= self.num_layers):
                error_message = (
                    f"{FAIL}"
                    + self.__class__.__name__
                    + ".validate_values() num-unique-layers must be smaller or equal num_layers"
                )
                logging.error(error_message)
                raise ValueError(error_message)
                return False

            if not (self.num_layers % self.num_unique_layers == 0):
                error_message = (
                    f"{FAIL}"
                    + self.__class__.__name__
                    + ".validate_values() num-layers should be divisible by num-unique-layers"
                )
                logging.error(error_message)
                raise ValueError(error_message)
                return False

        if self.fp16_lm_cross_entropy and self.precision != "fp16":
            error_message = (
                f"{FAIL}"
                + self.__class__.__name__
                + ".validate_values() lm cross entropy in fp16 only support in fp16 mode."
            )
            logging.error(error_message)
            raise ValueError(error_message)
            return False

        if self.fp16_lm_cross_entropy and self.cross_entropy_fusion:
            error_message = (
                f"{FAIL}"
                + self.__class__.__name__
                + ".validate_values() fp16_lm_cross_entropy is not supported with cross_entropy_fusion, which computes in fp32."
            )
            logging.error(error_message)
            raise ValueError(error_message)
            return False

        # assert that if one of train/test/valid_data_path are provided, data_path should not be
        has_separate_path = [
            data_path is not None
            for data_path in [
                self.train_data_paths,
                self.valid_data_paths,
                self.test_data_paths,
            ]
        ]
        if all(has_separate_path):
            assert self.data_path is None, (
                f"{FAIL} Please provide *either* `data_path` or `train/valid/test_data_path` "
                "in args "
            )

        # assert that if one of train/test/valid_data_path are provided, all should be
        assert_error_mess = (
            f"{FAIL} One or more of train/valid/test data_path are not provided:\n\t"
        )
        assert_error_mess += "\n\t".join(
            [
                f"{name} data paths: {data_path},"
                for name, data_path in [
                    ["train", self.train_data_paths],
                    ["valid", self.valid_data_paths],
                    ["test", self.test_data_paths],
                ]
            ]
        )
        assert any(has_separate_path) == all(has_separate_path), assert_error_mess

        # assert that if train / valid / test data path(s) and weights are provided, that the paths and the weights should be equal length
        if self.train_data_paths is not None:
            assert len(self.train_data_paths) == len(self.train_data_weights)
        if self.valid_data_paths is not None:
            assert len(self.valid_data_paths) == len(self.valid_data_weights)
        if self.test_data_paths is not None:
            assert len(self.test_data_paths) == len(self.test_data_weights)

        eval_subset_path_fields = {
            "valid": self.valid_data_paths or self.pos_valid_data_paths,
            "test": self.test_data_paths or self.pos_test_data_paths,
        }
        for split, paths in eval_subset_path_fields.items():
            names = getattr(self, f"{split}_data_names")
            if names is None:
                continue
            if paths is None:
                raise ValueError(
                    f"{split}_data_names requires explicit {split}_data_paths."
                )
            if len(names) != len(paths):
                raise ValueError(
                    f"{split}_data_names length ({len(names)}) must match "
                    f"{split}_data_paths length ({len(paths)})."
                )
            if len(set(names)) != len(names):
                raise ValueError(f"{split}_data_names entries must be unique.")
            if not all(isinstance(name, str) and name for name in names):
                raise ValueError(
                    f"{split}_data_names entries must be non-empty strings."
                )

        if self.eval_loss_logging != "blended":
            if self.data_path is not None:
                raise ValueError(
                    "eval_loss_logging='separate' or 'blended_and_separate' requires "
                    "explicit train/valid/test data path lists; data_path plus split only "
                    "supports blended evaluation."
                )
            if self.valid_data_paths is None and self.pos_valid_data_paths is None:
                raise ValueError(
                    "eval_loss_logging='separate' or 'blended_and_separate' requires "
                    "explicit validation dataset paths."
                )

        if (
            self.activation == "gelu"
            and self.bias_gelu_fusion
            and not self.use_bias_in_mlp
        ):
            raise ValueError(
                "bias_gelu_fusion=True requires use_bias_in_mlp=True for GELU. "
                "Set bias_gelu_fusion=False to use GELU without an MLP bias."
            )

        if self.gegelu_limit is not None:
            if self.activation != "gegelu":
                raise ValueError(
                    "gegelu_limit is only used by activation='gegelu', but "
                    f"activation is {self.activation!r}."
                )
            if self.gegelu_limit <= 0:
                raise ValueError(
                    f"gegelu_limit must be positive, got {self.gegelu_limit}."
                )
        if self.activation == "gegelu" and self.moe_num_experts > 1:
            raise ValueError(
                "activation='gegelu' is not supported with MoE: the expert MLPs "
                "apply the activation without its gating and clamping."
            )

        if self.use_bias_in_output_layer and not self.no_weight_tying:
            raise ValueError(
                "use_bias_in_output_layer=True requires no_weight_tying=True: with "
                "tied embeddings the logits come from the input embedding weights, "
                "which have no bias."
            )

        norms = {self.norm}
        if self.use_qk_norm:
            norms.add(self.qk_norm or self.norm)
        if self.use_v_norm:
            norms.add(self.v_norm or self.norm)
        if not self.use_bias_in_norms and (
            "te_layernorm" in norms or ("layernorm" in norms and self.layernorm_fusion)
        ):
            raise ValueError(
                "use_bias_in_norms=False requires layernorm with layernorm_fusion=False"
            )

        return True

    def validate_types(self):
        """
        At runtime, checks types are actually the type specified.
        """
        for field_name, field_def in self.__dataclass_fields__.items():
            actual_value = getattr(self, field_name)
            if actual_value is None:
                continue  # we allow for some values not to be configured

            if self.autotuning is not None and actual_value == "auto":
                continue

            actual_type = type(actual_value)
            if actual_type != field_def.type:
                # plain types such as bool or int have no __origin__; only typing generics do
                type_origin = getattr(field_def.type, "__origin__", None)
                if (
                    actual_type == int and field_def.type == float
                ):  # floats should be able to be configured as ints
                    continue

                # for typing.Literal (i.e a list of choices) - checks that actual value is in accepted values
                elif type_origin == Literal:
                    accepted_values = field_def.type.__args__
                    if actual_value in accepted_values:
                        continue
                    elif type(actual_value) == str:
                        # case insensitive checking
                        lowercase_accepted_values = [
                            i.lower() for i in accepted_values if isinstance(i, str)
                        ]
                        if actual_value.lower() in lowercase_accepted_values:
                            continue
                    logging.error(
                        f"{FAIL}"
                        + self.__class__.__name__
                        + ".validate_types() "
                        + f"{field_name}: '{actual_value}' Not in accepted values: '{accepted_values}'"
                    )
                    return False
                elif type_origin == Union:
                    accepted_types = field_def.type.__args__
                    if actual_type in accepted_types:
                        continue
                    else:
                        logging.error(
                            f"{FAIL}"
                            + self.__class__.__name__
                            + ".validate_types() "
                            + f"{field_name}: '{actual_type}' not in {accepted_types}"
                        )
                        return False

                logging.error(
                    f"{FAIL}"
                    + self.__class__.__name__
                    + ".validate_types() "
                    + f"{field_name}: '{actual_type}' instead of '{field_def.type}'"
                )
                return False

        # validate deepspeed dicts
        for field_name in ["optimizer", "scheduler"]:
            value = getattr(self, field_name)
            if isinstance(
                value, dict
            ):  # dict is checked above, only fields are checked here
                if "type" in value:
                    if not isinstance(value["type"], str):
                        logging.error(
                            self.__class__.__name__
                            + ".validate_types() "
                            + f"{field_name}: key 'type' must be a string"
                        )
                        return False
                else:
                    logging.error(
                        f"{FAIL}"
                        + self.__class__.__name__
                        + ".validate_types() "
                        + f"{field_name}: must contain key 'type'"
                    )
                    return False
                if "params" in value:
                    if not isinstance(value["params"], dict):
                        logging.error(
                            f"{FAIL}"
                            + self.__class__.__name__
                            + ".validate_types() "
                            + f"{field_name}: key 'params' must be a dict"
                        )
                        return False
                else:
                    logging.error(
                        f"{FAIL}"
                        + self.__class__.__name__
                        + ".validate_types() "
                        + f"{field_name}: must contain key 'params'"
                    )
                    return False

        for field_name in ["fp16", "bf16", "amp", "flops_profiler"]:
            value = getattr(self, field_name)
            if isinstance(value, dict):
                if not "enabled" in value:
                    error_message = (
                        f"{FAIL}"
                        + self.__class__.__name__
                        + ".validate_types() "
                        + f"{field_name}: must contain key 'enabled'"
                    )
                    logging.error(error_message)
                    return False

        return True
