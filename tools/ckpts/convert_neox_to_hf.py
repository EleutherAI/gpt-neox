# Copyright (c) 2023, EleutherAI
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

import os
import sys

import yaml
import argparse
from tqdm import tqdm

import torch
from transformers import (
    MistralConfig,
    LlamaConfig,
    GPTNeoXConfig,
    AutoModelForCausalLM,
    AutoConfig,
    AutoModelForSequenceClassification,
)

from typing import List, Literal

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir)
    )
)
from megatron.neox_arguments.neox_args import normalize_attention_bias
from megatron.tokenizer import build_tokenizer


"""
A script for converting saved NeoX Checkpoints to Huggingface (HF) compatible GPT-NeoX type models.

Note that this script does not support all NeoX features.
Please investigate carefully whether your model is compatible with all architectures supported by the GPTNeoXForCausalLM class in HF.

(e.g. position embeddings such as AliBi may not be supported by Huggingface's GPT-NeoX architecture).

The norm used during training must also match the target HF architecture:
"layernorm" (or "te_layernorm") for --architecture neox, "rmsnorm" (or "te_rmsnorm")
for --architecture llama / mistral, and "layernorm" for --architecture cohere.
"""


# Model definitions: a list of keys, and where they fall in terms of handling them in the presence of TP.
# in format : {model arch: {param type: {param in neox: param in HF}}}
MODEL_KEYS = {
    "neox": {
        "new": {
            "COLUMN_PARALLEL_LINEAR_KEYS": {
                "mlp.linear1.weight": "mlp.dense_h_to_4h.weight",
                "mlp.linear1.bias": "mlp.dense_h_to_4h.bias",
                "attention.query_key_value.weight": "attention.query_key_value.weight",
                "attention.query_key_value.bias": "attention.query_key_value.bias",  # TODO: handle GQA separately?
            },
            "ROW_PARALLEL_LINEAR_KEYS": {
                "attention.dense.weight": "attention.dense.weight",
                "mlp.linear2.weight": "mlp.dense_4h_to_h.weight",
            },
            "ROW_PARALLEL_BIAS_KEYS": {
                "mlp.linear2.bias": "mlp.dense_4h_to_h.bias",
                "attention.dense.bias": "attention.dense.bias",
            },
            "NORM_KEYS": {
                "input_layernorm.weight": "input_layernorm.weight",
                "input_layernorm.bias": "input_layernorm.bias",
                "post_attention_layernorm.weight": "post_attention_layernorm.weight",
                "post_attention_layernorm.bias": "post_attention_layernorm.bias",
            },
            "FINAL_NORM_KEYS": {
                "norm.weight": "weight",
                "norm.bias": "bias",
            },
        },
        "legacy": {
            "COLUMN_PARALLEL_LINEAR_KEYS": {
                "mlp.dense_h_to_4h.weight": "mlp.dense_h_to_4h.weight",
                "mlp.dense_h_to_4h.bias": "mlp.dense_h_to_4h.bias",
                "attention.query_key_value.weight": "attention.query_key_value.weight",
                "attention.query_key_value.bias": "attention.query_key_value.bias",  # TODO: handle GQA separately?
            },
            "ROW_PARALLEL_LINEAR_KEYS": {
                "attention.dense.weight": "attention.dense.weight",
                "mlp.dense_4h_to_h.weight": "mlp.dense_4h_to_h.weight",
            },
            "ROW_PARALLEL_BIAS_KEYS": {
                "mlp.dense_4h_to_h.bias": "mlp.dense_4h_to_h.bias",
                "attention.dense.bias": "attention.dense.bias",
            },
            "NORM_KEYS": {
                "input_layernorm.weight": "input_layernorm.weight",
                "input_layernorm.bias": "input_layernorm.bias",
                "post_attention_layernorm.weight": "post_attention_layernorm.weight",
                "post_attention_layernorm.bias": "post_attention_layernorm.bias",
            },
            "FINAL_NORM_KEYS": {
                "norm.weight": "weight",
                "norm.bias": "bias",
            },
        },
        ## TODO: Specify mapping dynamically based on TE modules enabled.
        "transformer_engine": {
            "COLUMN_PARALLEL_LINEAR_KEYS": {
                "mlp.fc1_weight": "mlp.dense_h_to_4h.weight",
                "mlp.fc1_bias": "mlp.dense_h_to_4h.bias",
                "attention.qkv.weight": "attention.query_key_value.weight",
                "attention.qkv.bias": "attention.query_key_value.bias",
            },
            "ROW_PARALLEL_LINEAR_KEYS": {
                "attention.proj.weight": "attention.dense.weight",
                "mlp.fc2_weight": "mlp.dense_4h_to_h.weight",
            },
            "ROW_PARALLEL_BIAS_KEYS": {
                "mlp.fc2_bias": "mlp.dense_4h_to_h.bias",
                "attention.proj.bias": "attention.dense.bias",
            },
            "NORM_KEYS": {
                "input_layernorm.weight": "input_layernorm.weight",
                "input_layernorm.bias": "input_layernorm.bias",
                "mlp.layer_norm_weight": "post_attention_layernorm.weight",
                "mlp.layer_norm_bias": "post_attention_layernorm.bias",
            },
            "FINAL_NORM_KEYS": {
                "norm.weight": "weight",
                "norm.bias": "bias",
            },
            # These keys are Transformer Engine specific and can be ignored
            "IGNORE_KEYS": [
                "attention.qkv._extra_state",
                "attention.core_attention._extra_state",
                "attention.proj._extra_state",
                "mlp._extra_state",
            ],
        },
    },
    "llama": {
        "new": {
            "COLUMN_PARALLEL_LINEAR_KEYS": {
                "mlp.linear1.weight": ["mlp.up_proj.weight", "mlp.gate_proj.weight"]
            },
            "ROW_PARALLEL_LINEAR_KEYS": {
                "attention.dense.weight": "self_attn.o_proj.weight",
                "mlp.linear2.weight": "mlp.down_proj.weight",
            },
            "ROW_PARALLEL_BIAS_KEYS": {
                "attention.dense.bias": "self_attn.o_proj.bias",
            },
            "NORM_KEYS": {
                "input_layernorm.scale": "input_layernorm.weight",
                "post_attention_layernorm.scale": "post_attention_layernorm.weight",
            },
            "FINAL_NORM_KEYS": {
                "norm.scale": "weight",
            },
            "GQA_QKV_KEYS": {  # because Llama can have Grouped Query Attention and has separate Q, K, and V linear proj params, handle them separately.
                "attention.query_key_value.weight": [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ],
                "attention.query_key_value.bias": [
                    "self_attn.q_proj.bias",
                    "self_attn.k_proj.bias",
                    "self_attn.v_proj.bias",
                ],
            },
        },
        "legacy": {
            "COLUMN_PARALLEL_LINEAR_KEYS": {
                "mlp.w1.weight": "mlp.gate_proj.weight",
                "mlp.w3.weight": "mlp.up_proj.weight",
            },
            "ROW_PARALLEL_LINEAR_KEYS": {
                "attention.dense.weight": "self_attn.o_proj.weight",
                "mlp.w2.weight": "mlp.down_proj.weight",
            },
            "ROW_PARALLEL_BIAS_KEYS": {
                "attention.dense.bias": "self_attn.o_proj.bias",
            },
            "NORM_KEYS": {
                "input_layernorm.scale": "input_layernorm.weight",
                "post_attention_layernorm.scale": "post_attention_layernorm.weight",
            },
            "FINAL_NORM_KEYS": {
                "norm.scale": "weight",
            },
            "GQA_QKV_KEYS": {  # because Llama can have Grouped Query Attention and has separate Q, K, and V linear proj params, handle them separately.
                "attention.query_key_value.weight": [
                    "self_attn.q_proj.weight",
                    "self_attn.k_proj.weight",
                    "self_attn.v_proj.weight",
                ],
                "attention.query_key_value.bias": [
                    "self_attn.q_proj.bias",
                    "self_attn.k_proj.bias",
                    "self_attn.v_proj.bias",
                ],
            },
        },
    },
}

MODEL_KEYS["mistral"] = MODEL_KEYS["llama"]

MODEL_KEYS["cohere"] = {
    "new": {
        "COLUMN_PARALLEL_LINEAR_KEYS": {
            "mlp.linear1.weight": ["mlp.up_proj.weight", "mlp.gate_proj.weight"]
        },
        "ROW_PARALLEL_LINEAR_KEYS": {
            "attention.dense.weight": "self_attn.o_proj.weight",
            "mlp.linear2.weight": "mlp.down_proj.weight",
        },
        "ROW_PARALLEL_BIAS_KEYS": {
            "attention.dense.bias": "self_attn.o_proj.bias",
        },
        # One LayerNorm feeds attention and the MLP (gpt_j_tied)
        "NORM_KEYS": {
            "input_layernorm.weight": "input_layernorm.weight",
        },
        "FINAL_NORM_KEYS": {
            "norm.weight": "weight",
        },
        "GQA_QKV_KEYS": MODEL_KEYS["llama"]["new"]["GQA_QKV_KEYS"],
        # [heads, head_dim] per TP rank (qk_norm_weight_per_head)
        "QK_NORM_KEYS": {
            "attention.q_layernorm.weight": "self_attn.q_norm.weight",
            "attention.k_layernorm.weight": "self_attn.k_norm.weight",
        },
    },
}


ATTENTION_BIAS_KEYS = {
    "attention.query_key_value.bias",
    "attention.dense.bias",
    "attention.qkv.bias",
    "attention.proj.bias",
}


def rotary_interleaved_order(head_dim):
    """Indices that reorder a head's dims from NeoX's RoPE layout to HF Cohere's.

    NeoX rotates dim i with dim i + head_dim / 2, while HF Cohere rotates interleaved
    pairs of dims (0, 1), (2, 3), ..., so NeoX dims i and i + head_dim / 2 become
    dims 2i and 2i + 1.
    """
    return torch.arange(head_dim).view(2, head_dim // 2).t().reshape(-1)


def to_hf_rotary_order(weight, head_dim):
    """Reorders each head's entries of a [heads * head_dim, ...] Q or K projection."""
    order = rotary_interleaved_order(head_dim)
    return weight.unflatten(0, (-1, head_dim))[:, order].flatten(0, 1)


def check_cohere_export(neox_config):
    """Raise unless the NeoX model computes what HF's CohereForCausalLM does."""
    # key: (NeoX default, value Cohere needs)
    required = {
        "norm": ("layernorm", "layernorm"),
        "use-bias-in-norms": (True, False),
        "gpt-j-residual": (False, True),
        "gpt-j-tied": (False, True),
        "activation": ("gelu", "swiglu"),
        "use-bias-in-mlp": (True, False),
        "pos-emb": ("learned", "rotary"),
        "rotary-pct": (1.0, 1.0),
    }
    for key, (default, value) in required.items():
        if get_key(neox_config, key, default) != value:
            raise ValueError(
                f"ERROR: --architecture cohere requires {key.replace('-', '_')}: {value!r},"
                f" but the provided config has {get_key(neox_config, key, default)!r}."
            )
    if get_key(neox_config, "use-qk-norm", False) and not (
        (get_key(neox_config, "qk-norm") or get_key(neox_config, "norm", "layernorm"))
        == "layernorm"
        and get_key(neox_config, "qk-norm-type", "per_head") == "per_head"
        and get_key(neox_config, "qk-norm-weight-per-head", False)
    ):
        raise ValueError(
            "ERROR: HF Cohere's QK norm is a LayerNorm over each head's dims with a weight"
            " per head. Export with use_qk_norm requires qk_norm 'layernorm', qk_norm_type"
            " 'per_head' and qk_norm_weight_per_head."
        )


def load_partitions(
    input_checkpoint_path: str, mp_partitions: int, layer_idx: int, sequential: bool
) -> List[torch.Tensor]:
    """Returns a list containing all states from a model (across MP partitions)"""

    if sequential:
        filename_format = f"mp_rank_{{i:02}}_model_states.pt"
    else:
        filename_format = f"layer_{layer_idx:02}-model_{{i:02}}-model_states.pt"

    loaded_tp_ranks = [
        torch.load(
            os.path.join(
                input_checkpoint_path,
                filename_format.format(i=i),
            ),
            map_location=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            weights_only=False,
        )
        for i in range(mp_partitions)
    ]

    return loaded_tp_ranks


def get_state(
    state_dicts: List[torch.Tensor], key: str, layer_idx: int, sequential: bool
) -> torch.Tensor:
    """Helper that returns a list containing a given weight's state from each MP partition, for a given layer in the model."""

    if sequential:
        # use the correct key into the sequential dict for given weight/provided key
        key = f"sequential.{layer_idx}.{key}"

        return [state_dict["module"][key] for state_dict in state_dicts]
    else:
        # For the PipelineModule case, we don't need any key / module prefix. just grab this weight value.
        # layer_idx is also ignored because we've loaded only this layer's weights, ahead of time.
        key = key

        return [state_dict[key] for state_dict in state_dicts]


def get_key(loaded_config, key, default=None):
    """
    Search for a given key in a NeoX yaml. normalizes underscores -> hyphens
    """
    key = key.replace("_", "-")
    try:
        return loaded_config[key]
    except KeyError:
        key = key.replace("-", "_")
        try:
            return loaded_config[key]
        except KeyError:
            return default


def create_config(neox_config, architecture="neox", is_rm=False, pad_token_id=-1):
    """take in a loaded yaml from NeoX and assign relevant values to HF config.
    Returns: GPTNeoXConfig() object
    """

    if get_key(neox_config, "rotary_proportional", False):
        raise NotImplementedError(
            "Hugging Face export does not support rotary_proportional. "
            "The converter would discard the full-head frequency spacing."
        )

    bias_mode = normalize_attention_bias(
        get_key(neox_config, "use_bias_in_attn_linear", "all")
    )
    for name in ("residual_stream_multiplier", "residual_branch_multiplier"):
        value = get_key(neox_config, name, 1.0)
        if value != 1.0:
            raise NotImplementedError(
                f"The '{architecture}' Hugging Face export requires {name}=1.0."
            )
    if architecture == "mistral" and bias_mode != "none":
        raise NotImplementedError(
            f"use_bias_in_attn_linear={bias_mode!r} cannot be exported to Mistral: "
            "its Hugging Face attention projections have no biases."
        )
    if bias_mode == "qkv":
        raise NotImplementedError(
            "use_bias_in_attn_linear='qkv' is not supported by the "
            f"'{architecture}' export: its HF model class uses the same bias "
            "setting for the Q/K/V and attention output projections."
        )
    if get_key(neox_config, "use_v_norm", False):
        raise NotImplementedError(
            f"use_v_norm=True is not supported by the '{architecture}' export: "
            "its HF model class does not normalize the attention values, so the "
            "exported model would not match the NeoX model."
        )
    if get_key(neox_config, "use_bias_in_output_layer", False) and not is_rm:
        raise NotImplementedError(
            "use_bias_in_output_layer=True is not supported by the "
            f"'{architecture}' export: its HF LM head has no bias, so the "
            "final_linear bias would be dropped."
        )
    activation = get_key(neox_config, "activation", "gelu")
    if architecture in ("llama", "mistral") and activation == "squared_relu":
        raise NotImplementedError(
            f"activation='squared_relu' cannot be exported to {architecture}: its "
            "Hugging Face MLP is gated. Export with --architecture neox instead."
        )

    def gated_ffn_size(neox_config):
        # The width of the gated MLP that NeoX builds (see ParallelMLP)
        ffn_dim = get_key(neox_config, "intermediate-size") or int(
            (get_key(neox_config, "expansion-factor") or 4)
            * get_key(neox_config, "hidden-size")
        )
        multiple_of = get_key(neox_config, "mlp-multiple-of", 1)
        ffn_dim = int(ffn_dim * 2 / 3) // 2
        return multiple_of * ((ffn_dim + multiple_of - 1) // multiple_of)

    class TokenizerArgs:
        # kinda hacky.
        # this is to get something with the same interface as is used in build_tokenizer()
        # without diving into loading a neox_args object or using argparse etc.
        def __init__(self, neox_config):
            self.make_vocab_size_divisible_by = get_key(
                neox_config, "make-vocab-size-divisible-by", default=128
            )
            self.model_parallel_size = get_key(neox_config, "model-parallel-size")
            self.vocab_file = get_key(neox_config, "vocab-file")
            self.merge_file = get_key(neox_config, "merge-file")
            self.tokenizer_type = get_key(
                neox_config, "tokenizer-type", default="GPT2BPETokenizer"
            )
            self.tokenizer_eod_token = get_key(neox_config, "tokenizer-eod-token")

            self.rank = 0

    args = TokenizerArgs(neox_config)
    tokenizer = build_tokenizer(args)
    try:  # GPT2TokenizerFast raises NotImplementedError
        pad_token = tokenizer.pad
    except:
        pad_token = (
            1  # pad defaulting to 1. follows convention from GPT-NeoX-20b tokenizer
        )

    # TODO: change the default value here based on discussion regarding `gpt_j_tied` config parameter's default
    use_tied_lns = get_key(neox_config, "gpt-j-tied", False)

    if use_tied_lns and architecture != "cohere":
        raise NotImplementedError(
            """ERROR: Huggingface Transformers does not yet support a single shared layernorm
                per transformer block for GPT-NeoX models trained  w/ GPT-J parallel residuals.
                See https://github.com/EleutherAI/gpt-neox/pull/481 for further details."""
        )

    # set all config values.

    # shared config parameters.
    args = {
        "vocab_size": args.padded_vocab_size,
        "hidden_size": get_key(neox_config, "hidden-size"),
        "num_hidden_layers": get_key(neox_config, "num-layers"),
        "num_attention_heads": get_key(neox_config, "num-attention-heads"),
        "max_position_embeddings": get_key(neox_config, "max-position-embeddings"),
        "initializer_range": get_key(neox_config, "init-method-std", 0.02),
        "tie_word_embeddings": (not get_key(neox_config, "no-weight-tying", False)),
        "use_cache": True,
    }
    if architecture == "mistral" or architecture == "llama":
        args.update(
            {
                "intermediate_size": gated_ffn_size(neox_config),
                "num_key_value_heads": get_key(
                    neox_config,
                    "num-kv-heads",
                    get_key(neox_config, "num-attention-heads"),
                ),
                "hidden_act": get_key(
                    neox_config, "activation", default="silu"
                ).replace("swiglu", "silu"),
                "rms_norm_eps": get_key(neox_config, "rms-norm-epsilon", 1.0e-6),
                "bos_token_id": tokenizer.eod,
                "eos_token_id": tokenizer.eod,
                "rope_theta": get_key(neox_config, "rotary-emb-base", 10000.0),
                "rope_scaling": get_key(neox_config, "rope-scaling"),
            }
        )

        if architecture == "mistral":
            # mistral-specific options
            # HF's sliding_window counts the current token, and NeoX's width does not
            width = get_key(neox_config, "sliding-window-width")
            args.update({"sliding_window": width + 1 if width is not None else None})
            hf_config = MistralConfig(**args)
        elif architecture == "llama":
            hf_config = LlamaConfig(attention_bias=bias_mode == "all", **args)
    elif architecture == "cohere":
        # Cohere needs transformers >= 4.40, newer than requirements.txt pins
        from transformers import CohereConfig

        args.update(
            {
                "intermediate_size": gated_ffn_size(neox_config),
                "num_key_value_heads": get_key(
                    neox_config,
                    "num-kv-heads",
                    get_key(neox_config, "num-attention-heads"),
                ),
                "hidden_act": "silu",
                "layer_norm_eps": get_key(neox_config, "layernorm-epsilon", 1e-5),
                "rope_theta": get_key(neox_config, "rotary-emb-base", 10000.0),
                "logit_scale": get_key(neox_config, "output-logit-scale", 1.0),
                "use_qk_norm": get_key(neox_config, "use-qk-norm", False),
                "eos_token_id": tokenizer.eod,
            }
        )
        hf_config = CohereConfig(attention_bias=bias_mode == "all", **args)
    else:
        # GPT-NeoX HF model class-specific options
        args.update(
            {
                "rotary_pct": get_key(neox_config, "rotary-pct", default=1.0),
                "rotary_emb_base": get_key(
                    neox_config, "rotary-emb-base", default=10000.0
                ),
                "use_parallel_residual": get_key(neox_config, "gpt-j-residual", False),
                "layer_norm_eps": get_key(neox_config, "layernorm-epsilon", 1e-5),
                "intermediate_size": get_key(
                    neox_config,
                    "intermediate-size",
                    4 * get_key(neox_config, "hidden-size"),
                ),
            }
        )
        if activation == "squared_relu":
            args["hidden_act"] = "relu2"
        hf_config = GPTNeoXConfig(attention_bias=bias_mode == "all", **args)
    if is_rm:
        hf_config.num_labels = 1
        hf_config.pad_token_id = pad_token_id

    return hf_config


def reshard_and_split_qkv(
    param_mapping: dict,  # a dictionary mapping the QKV weight keys in GPT-NeoX -> a list of keys representing the Q, K, and V weight keys the HF model will use
    hf_config: AutoConfig,  # a HF model config for the model
    loaded_tp_ranks: List[torch.Tensor],
    layer_idx: int,
    sequential: bool,
):
    """
    A helper function which performs reshaping and sharding to make the QKV projection from NeoX compatible with HF Llama models,
    even when grouped-query attention is required.
    """
    for key, hf_keys in param_mapping.items():
        assert (
            isinstance(hf_keys, list) and len(hf_keys) == 3
        ), "Must map QKV to precisely 3 resulting weight matrices."

    state_dict = {}
    for key, hf_keys in param_mapping.items():
        # We first merge the QKV proj. across TP ranks
        tp_sharded_qkv = torch.stack(
            get_state(loaded_tp_ranks, key, layer_idx, sequential), dim=0
        )
        # We should now have shape [TP_SIZE, (hidden_size + 2 * kv_hidden_size) / TP_SIZE, hidden_size].
        # At this point, for each TP rank, q, k, and v are concatenated

        # Next, we split tp_harded_qkv into q, k, v along dim 1
        hidden_size_per_attention_head = (
            hf_config.hidden_size // hf_config.num_attention_heads
        )
        kv_hidden_size = int(
            hidden_size_per_attention_head * hf_config.num_key_value_heads
        )
        tensor_parallel_size = len(loaded_tp_ranks)

        if hf_config.num_key_value_heads == hf_config.num_attention_heads:
            # Without GQA, NeoX interleaves Q, K and V per attention head
            qkv = tp_sharded_qkv.reshape(
                -1, 3, hidden_size_per_attention_head, *tp_sharded_qkv.shape[2:]
            )
            q, k, v = (t.flatten(0, 1) for t in qkv.unbind(1))
        else:
            q, k, v = (
                t.flatten(0, 1)
                for t in torch.split(
                    tp_sharded_qkv,
                    [
                        hf_config.hidden_size // tensor_parallel_size,
                        kv_hidden_size // tensor_parallel_size,
                        kv_hidden_size // tensor_parallel_size,
                    ],
                    dim=1,
                )
            )

        for hf_key, proj in zip(hf_keys, [q, k, v]):
            state_dict[hf_key] = proj.clone()
    return state_dict


def get_mlp_naming_convention(loaded_tp_ranks, layer_idx, sequential):
    """Determine whether the checkpoint uses the legacy, new, or Transformer Engine naming convention."""
    if sequential:
        key_list = (
            loaded_tp_ranks[0]["module"].keys()
            if "module" in loaded_tp_ranks[0]
            else loaded_tp_ranks[0].keys()
        )
    else:
        key_list = loaded_tp_ranks[0].keys()

    if any(["mlp.fc1_weight" in key for key in key_list]):
        return "transformer_engine"
    elif any(["mlp.linear1.weight" in key for key in key_list]):
        return "new"
    elif any(
        "mlp.dense_h_to_4h.weight" in key or "mlp.w1.weight" in key for key in key_list
    ):
        return "legacy"
    else:
        raise ValueError("Unable to determine MLP naming convention in checkpoint")


def convert(
    input_checkpoint_path,
    loaded_config,
    output_checkpoint_path,
    sequential: bool = True,
    precision: Literal["auto", "fp16", "bf16", "fp32"] = "auto",
    architecture: Literal["neox", "llama", "mistral", "cohere"] = "neox",
    is_rm: bool = False,
    pad_token_id: int = -1,
):
    """convert a NeoX checkpoint to a HF model format.
    should perform model-parallel merging correctly
    but only supports features allowed by HF GPT-NeoX implementation (e.g. rotary embeddings)
    """

    ARCH = MODEL_KEYS[architecture]

    # Each target HF architecture hardcodes one norm type (GPTNeoXForCausalLM uses LayerNorm,
    # Llama/Mistral use RMSNorm), and the NORM_KEYS mappings above assume the matching NeoX
    # parameter names ("weight"/"bias" for layernorm vs. "scale" for rmsnorm). Fail fast with
    # an actionable error instead of a mid-conversion KeyError on a norm parameter.
    # See https://github.com/EleutherAI/gpt-neox/issues/1323 for further details.
    norm_type = get_key(loaded_config, "norm", "layernorm")
    if architecture == "neox" and norm_type not in ("layernorm", "te_layernorm"):
        raise ValueError(
            f"ERROR: Provided config uses norm '{norm_type}', but Huggingface's GPT-NeoX architecture"
            " only supports 'layernorm' / 'te_layernorm'. Models trained with other norms cannot be"
            " exported as GPTNeoXForCausalLM. For llama-style models (rmsnorm + gated silu MLP),"
            " try '--architecture llama' instead."
        )
    elif architecture in ("llama", "mistral") and norm_type not in (
        "rmsnorm",
        "te_rmsnorm",
    ):
        raise ValueError(
            f"ERROR: Provided config uses norm '{norm_type}', but conversion to the Huggingface"
            f" {architecture} architecture requires 'rmsnorm' / 'te_rmsnorm', the only norm"
            " supported by these Huggingface model classes."
        )
    elif architecture == "cohere":
        check_cohere_export(loaded_config)

    if get_key(loaded_config, "activation", "gelu") == "gegelu":
        raise NotImplementedError(
            "activation='gegelu' (Phi-3-small's MLP activation) cannot be exported:"
            " none of the supported Huggingface architectures (neox, llama, mistral)"
            " implement it."
        )

    hf_config = create_config(
        loaded_config, architecture=architecture, is_rm=is_rm, pad_token_id=pad_token_id
    )

    if not is_rm:
        hf_model = AutoModelForCausalLM.from_config(hf_config)
    else:
        hf_model = AutoModelForSequenceClassification.from_config(hf_config)

    if architecture == "neox":
        hf_transformer = hf_model.gpt_neox
    else:
        hf_transformer = hf_model.model

    if precision == "auto":
        fp16 = get_key(loaded_config, "fp16") or {}
        bf16 = get_key(loaded_config, "bf16") or {}
        neox_precision = get_key(loaded_config, "precision")
        if fp16.get("enabled"):
            neox_precision = "fp16"
        elif bf16.get("enabled"):
            neox_precision = "bfloat16"
        precision = {"fp16": "fp16", "bfloat16": "bf16"}.get(neox_precision, "fp32")
    name_to_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float,
    }
    print(f"Saving model into {precision} precision...")
    hf_model.to(dtype=name_to_dtype[precision])

    mp_partitions = get_key(loaded_config, "model-parallel-size")
    gpt_j_residual = get_key(loaded_config, "gpt-j-residual", False)

    # Sequential saves all model states from an MP rank in one file.
    # so we only load the MP ranks only once and index into them with get_state().
    # for the pipeline-parallel case (pipeline-parallel-size >= 1),
    # we must load the correct layer's states at each step.
    # (this does mean that less memory is required for PP conversion.)
    loaded_tp_ranks = load_partitions(
        input_checkpoint_path, mp_partitions, layer_idx=0, sequential=sequential
    )

    ### Embedding layer ###
    # Embedding is layer idx 0
    if architecture == "neox":
        embed_in = hf_transformer.embed_in
    else:
        embed_in = hf_transformer.embed_tokens
    embed_in.load_state_dict(  # TODO: embed_in is not always model's name for embedding
        {
            "weight": torch.cat(
                get_state(
                    loaded_tp_ranks,
                    "word_embeddings.weight",
                    layer_idx=0,
                    sequential=sequential,
                ),
                dim=0,
            )
        }
    )
    assert (
        hf_config.vocab_size == embed_in.weight.shape[0]
    ), f"ERROR: calculated vocab size {hf_config.vocab_size} != embed param size {embed_in.shape[0]}"
    ### End Embedding Layer ###

    if not sequential:
        # load the first transformer block (layer idx 2, after the embed layer and a dummy
        # _pre_transformer_block) to detect the naming convention; reused for layer_i == 0 below
        loaded_tp_ranks = load_partitions(
            input_checkpoint_path,
            mp_partitions,
            layer_idx=2,
            sequential=sequential,
        )
    mlp_naming = get_mlp_naming_convention(loaded_tp_ranks, 0, sequential)
    print(f"Detected MLP naming convention: {mlp_naming}")
    ARCH = ARCH[mlp_naming]
    if not getattr(hf_config, "attention_bias", False):
        ARCH = {
            group: (
                {k: v for k, v in keys.items() if k not in ATTENTION_BIAS_KEYS}
                if isinstance(keys, dict)
                else keys
            )
            for group, keys in ARCH.items()
        }

    for layer_i in tqdm(range(get_key(loaded_config, "num-layers"))):

        # get layer from hf model
        hf_layer = hf_transformer.layers[layer_i]  # TODO: model module names

        if not sequential and layer_i > 0:
            # in the non-sequential case, must load from each layer individually.
            # use layer index + 2 bc of embed layer and a dummy _pre_transformer_block, which are "layers 0 and 1"
            loaded_tp_ranks = load_partitions(
                input_checkpoint_path,
                mp_partitions,
                layer_idx=layer_i + 2,
                sequential=sequential,
            )

        # Skip keys that should be ignored
        if "IGNORE_KEYS" in ARCH:
            # Just for logging purposes, check if the ignore keys exist
            for key in ARCH["IGNORE_KEYS"]:
                try:
                    _ = get_state(
                        loaded_tp_ranks,
                        key,
                        layer_idx=layer_i + 2,
                        sequential=sequential,
                    )
                except Exception:
                    pass

        # + 2 bc of embed layer and a dummy _pre_transformer_block
        state_dict = {}
        for key, hf_key in ARCH["ROW_PARALLEL_LINEAR_KEYS"].items():
            state_dict[hf_key] = torch.cat(
                get_state(
                    loaded_tp_ranks, key, layer_idx=layer_i + 2, sequential=sequential
                ),
                dim=1,
            )

        # average layernorm stats over mp ranks
        for key, hf_key in ARCH["NORM_KEYS"].items():
            state_dict[hf_key] = sum(
                get_state(
                    loaded_tp_ranks, key, layer_idx=layer_i + 2, sequential=sequential
                )
            ) / len(loaded_tp_ranks)

        # LinearWithTPMerge
        for key, hf_key in ARCH["COLUMN_PARALLEL_LINEAR_KEYS"].items():
            if type(hf_key) == list:
                # Llama magic - split the weight into two parts for the gate and up proj
                states = [
                    torch.chunk(state, chunks=2, dim=0)
                    for state in get_state(
                        loaded_tp_ranks,
                        key,
                        layer_idx=layer_i + 2,
                        sequential=sequential,
                    )
                ]
                # Set up proj...
                state_dict[hf_key[0]] = torch.cat([state[0] for state in states], dim=0)
                # Set gate proj...
                state_dict[hf_key[1]] = torch.cat([state[1] for state in states], dim=0)
            else:
                state_dict[hf_key] = torch.cat(
                    get_state(
                        loaded_tp_ranks,
                        key,
                        layer_idx=layer_i + 2,
                        sequential=sequential,
                    ),
                    dim=0,
                )

        # With gpt_j_residual, each TP rank adds its row-parallel bias before the
        # reduce, so the ranks' biases sum. Otherwise every rank holds the full bias.
        for key, hf_key in ARCH["ROW_PARALLEL_BIAS_KEYS"].items():
            biases = get_state(
                loaded_tp_ranks, key, layer_idx=layer_i + 2, sequential=sequential
            )
            state_dict[hf_key] = sum(biases) if gpt_j_residual else biases[0]

        # Just take one
        if "attention.bias" in hf_layer.state_dict():
            state_dict["attention.bias"] = hf_layer.state_dict()["attention.bias"]
        if "attention.masked_bias" in hf_layer.state_dict():
            state_dict["attention.masked_bias"] = hf_layer.state_dict()[
                "attention.masked_bias"
            ]

        # some architectures, like Mistral and Llama, have the following which must be handled specially:
        # - Q, K, V projections are performed separately, so we must split apart GPT-NeoX library's single QKV proj
        # - Support for Grouped-Query Attention, meaning the Q and the K, V projections may not be the same size
        if "GQA_QKV_KEYS" in ARCH:
            state_dict.update(
                reshard_and_split_qkv(
                    param_mapping=ARCH["GQA_QKV_KEYS"],
                    hf_config=hf_config,
                    loaded_tp_ranks=loaded_tp_ranks,
                    layer_idx=layer_i + 2,
                    sequential=sequential,
                )
            )
        if architecture == "cohere":
            head_dim = hf_config.hidden_size // hf_config.num_attention_heads
            for proj in ("q_proj", "k_proj"):
                for param in ("weight", "bias"):
                    key = f"self_attn.{proj}.{param}"
                    if key in state_dict:
                        state_dict[key] = to_hf_rotary_order(state_dict[key], head_dim)
            if hf_config.use_qk_norm:
                for key, hf_key in ARCH["QK_NORM_KEYS"].items():
                    # Each rank holds its own heads' rows; reorder each head's
                    # dims like q_proj and k_proj.
                    weight = torch.cat(
                        get_state(
                            loaded_tp_ranks,
                            key,
                            layer_idx=layer_i + 2,
                            sequential=sequential,
                        ),
                        dim=0,
                    )
                    state_dict[hf_key] = weight[:, rotary_interleaved_order(head_dim)]
        # load state_dict into layer
        hf_layer.load_state_dict(state_dict)

    if not sequential:
        loaded_tp_ranks = load_partitions(
            input_checkpoint_path,
            mp_partitions,
            get_key(loaded_config, "num-layers") + 3,
            sequential=sequential,
        )
    # Load final layer norm
    norm_state_dict = {}
    for key, hf_key in ARCH["FINAL_NORM_KEYS"].items():
        norm_state_dict[hf_key] = sum(
            get_state(
                loaded_tp_ranks,
                key,
                layer_idx=get_key(loaded_config, "num-layers") + 3,
                sequential=sequential,
            )
        ) / len(loaded_tp_ranks)

    if architecture == "neox":
        final_layer_norm = hf_transformer.final_layer_norm
    else:
        final_layer_norm = hf_transformer.norm

    final_layer_norm.load_state_dict(norm_state_dict)

    # Load output embedding
    if not sequential:
        if get_key(loaded_config, "no-weight-tying", False):
            # if we have trained input + output embedding layers without tied weights
            loaded_tp_ranks = load_partitions(
                input_checkpoint_path,
                mp_partitions,
                get_key(loaded_config, "num-layers") + 4,
                sequential=sequential,
            )
        else:
            # in this case, output embedding layer and input embedding layer are tied.
            # load + save the input embed weights into the output embedding layer's place.
            loaded_tp_ranks = load_partitions(
                input_checkpoint_path,
                mp_partitions,
                layer_idx=0,
                sequential=sequential,
            )
    # output embedding / LM head
    if not is_rm:
        if architecture == "neox":  # name of lm head / final linear proj varies
            lm_head = hf_model.embed_out
        else:
            lm_head = hf_model.lm_head
    else:
        lm_head = hf_model.score

    if get_key(loaded_config, "no-weight-tying", False):
        # save the (untied) final linear into LM head for HF
        lm_head.load_state_dict(
            {
                "weight": torch.cat(
                    get_state(
                        loaded_tp_ranks,
                        "final_linear.weight" if not is_rm else "rm_linear.weight",
                        layer_idx=get_key(loaded_config, "num-layers") + 4,
                        sequential=sequential,
                    ),
                    dim=0 if not is_rm else 1,
                ),
            }
        )
    else:
        # don't need to worry about rm here since you can't really tie them...

        # embedding layers are tied. transpose input layer and save
        lm_head.load_state_dict(
            {
                "weight": torch.cat(
                    get_state(
                        loaded_tp_ranks,
                        "word_embeddings.weight",
                        layer_idx=0,
                        sequential=sequential,
                    ),
                    dim=0,
                ),
            }
        )

    del loaded_tp_ranks

    return hf_model


def main(input_args=None, overwrite_values=None):
    from huggingface_hub import create_repo, HfApi

    parser = argparse.ArgumentParser(
        description="Merge MP partitions and convert to HF Model."
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        help="Path to NeoX checkpoint, e.g. /path/to/model/global_step143000",
    )
    parser.add_argument(
        "--config_file",
        type=str,
        help="Path to config file for the input NeoX checkpoint.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        help="Output dir, where to save the HF Model, tokenizer, and configs",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="auto",
        help="What precision to save the model into. Defaults to auto, which auto-detects which 16-bit dtype to save into, or falls back to fp32.",
    )
    parser.add_argument(
        "--no_save_tokenizer",
        action="store_true",
        help="Whether to skip saving the tokenizer alongside a model.",
    )
    parser.add_argument(
        "--vocab-is-hf-tokenizer",
        action="store_true",
        help="Whether the vocab file is in a Huggingface tokenizer path.",
    )
    parser.add_argument(
        "--pad-token-id",
        type=int,
        default=-1,
        help="Pad token id to set in tokenizer. Required for RM style models.",
    )
    parser.add_argument(
        "--architecture",
        type=str,
        default="neox",
        help="What HF model class type to export into.",
    )
    args = parser.parse_args(input_args)

    # validate arguments
    assert args.precision in [
        "auto",
        "fp16",
        "bf16",
        "fp32",
    ], f"expected --precision to be one of 'auto', 'fp16', 'bf16', 'fp32' but got '{args.precision}' !"
    assert args.architecture in [
        "neox",
        "llama",
        "mistral",
        "cohere",
    ], f"expected --architecture to be one of 'neox', 'mistral', 'llama', 'cohere', but got '{args.architecture}' !"

    with open(args.config_file) as f:
        loaded_config = yaml.full_load(f)
        if overwrite_values:
            loaded_config.update(overwrite_values)

    # Determine the checkpoint format of the model.
    # DeepSpeed saves models wrapped in a PipelineModule differently from those not.
    # PipelineModule models are saved as per-layer state dicts per TP shard,
    # while Sequential model state dicts are saved all together in one mp_rank_xx_model_states.pt
    # file per tensor/model parallel shard.
    pipeline_world_size = get_key(loaded_config, "pipe-parallel-size", 1)
    is_rm = get_key(loaded_config, "train_impl", "normal") == "rm"
    if is_rm and args.pad_token_id == -1:
        raise ValueError("RM models require a pad token id to be set.")
    if pipeline_world_size == 0:
        sequential = True
        print(
            f"Detected 'pipe-parallel-size' of {pipeline_world_size}, assuming model is saved as Sequential..."
        )
    else:
        sequential = False
        print(
            f"Detected 'pipe-parallel-size' of {pipeline_world_size}, assuming model is saved as PipelineModule..."
        )

    # convert the model to HF.
    hf_model = convert(
        args.input_dir,
        loaded_config,
        args.output_dir,
        sequential=sequential,
        architecture=args.architecture,
        is_rm=is_rm,
        pad_token_id=args.pad_token_id,
        precision=args.precision,
    )

    # Save to disk.
    hf_model.save_pretrained(args.output_dir)

    if not args.no_save_tokenizer:
        # save tokenizer to directory as well, for easy loading of model as a HF model.
        tokenizer_type = get_key(
            loaded_config, "tokenizer-type", default="GPT2BPETokenizer"
        )
        if args.vocab_is_hf_tokenizer:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                os.path.dirname(get_key(loaded_config, "vocab-file"))
            )
            if args.pad_token_id != -1:
                tokenizer.pad_token_id = args.pad_token_id
            print("loaded tokenizer: ", tokenizer)
            tokenizer.save_pretrained(args.output_dir)
            print("tokenizer saved!")
        elif tokenizer_type == "HFTokenizer":  # TODO: handle sentencepiece tokenizers?
            print(f"saving tokenizer from file {get_key(loaded_config, 'vocab-file')}")
            print(
                "Warning: please check that your model config and tokenizer end with the correct special tokens (EOS, BOS)."
            )
            from transformers import PreTrainedTokenizerFast

            tokenizer = PreTrainedTokenizerFast(
                tokenizer_file=get_key(loaded_config, "vocab-file")
            )
            if args.pad_token_id != -1:
                tokenizer.pad_token_id = args.pad_token_id
            print("loaded tokenizer: ", tokenizer)
            tokenizer.save_pretrained(args.output_dir)
            print("tokenizer saved!")


if __name__ == "__main__":

    # before running script:
    # `pip install --upgrade transformers`
    # `huggingface-cli login`
    #
    main()
