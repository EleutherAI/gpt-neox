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

"""LlamaForCausalLM <-> NeoX.

This is the reference spec. To add an HF class, copy this file and change
what differs; the README's "Adding an architecture" walks through it.

Specs are standalone on purpose: each file says everything about its HF
class, even where that repeats another file. Only two things are shared:
NeoX's own weight layout (_layout.py) and a few config helpers (_common.py).
"""

from transformers import LlamaConfig

from ..config import NeoXConfig, require
from ..spec import ArchSpec, Head, ParamMap, register, zeros
from . import _layout as layout
from ._common import (
    GATED_ACTIVATIONS,
    gated_mlp_neox_args,
    head_dim_neox_args,
    invert,
    require_gated_mlp,
    rope_scaling_from_hf,
)


@register
class LlamaSpec(ArchSpec):
    # Which HF class this spec converts.
    name = "llama"  # the --architecture name
    hf_model_type = "llama"  # config.json's model_type
    hf_config_class = LlamaConfig
    causal_lm_class = "LlamaForCausalLM"
    seq_cls_class = (
        "LlamaForSequenceClassification"  # for reward models; None if absent
    )

    # NeoX side: the guarded NeoX args this spec reads. Any other guarded arg
    # left away from its default stops the export (see config.py).
    handled_args = frozenset(
        {
            "norm",
            "use_bias_in_norms",  # RMSNorm has no bias either way
            "pos_emb",
            "rotary_pct",
            "rotary_emb_base",
            "rope_scaling",
            "activation",
            "use_bias_in_attn_linear",
            "use_bias_in_mlp",
        }
    )

    # HF side: every LlamaConfig field, as mapped (read on import, written on
    # export) or inert. Tests fail if a field is missing (see hf_fields.py).
    hf_mapped_fields = ArchSpec.COMMON_HF_MAPPED | {
        "intermediate_size",
        "num_key_value_heads",
        "head_dim",
        "hidden_act",
        "rms_norm_eps",
        "rope_theta",
        "rope_scaling",
        "attention_bias",
        "mlp_bias",
    }
    hf_inert_fields = {
        "use_cache": "a generation switch",
        "pretraining_tp": "splits the same matmuls into slices; same result",
    }

    def validate(self, cfg: NeoXConfig) -> None:
        """Reject NeoX settings among handled_args that LlamaForCausalLM can't hold."""
        target = self.causal_lm_class
        require(cfg, "norm", ["rmsnorm", "te_rmsnorm"], target)
        require(cfg, "pos_emb", ["rotary"], target)
        require(cfg, "rotary_pct", [1.0], target)
        require(cfg, "activation", list(GATED_ACTIVATIONS), target)
        # attention_bias turns on q, k, v and o_proj biases together, so NeoX's
        # "qkv" exports with a zero o_proj bias (see param_map).
        require(cfg, "use_bias_in_attn_linear", ["all", "none", "qkv"], target)
        require_gated_mlp(cfg, target)

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        """Export: NeoX config -> LlamaConfig. Sets every field in hf_mapped_fields."""
        hf_config = LlamaConfig(
            **self.common_hf_config_args(cfg, vocab_size),
            intermediate_size=cfg.mlp_sizes(gated=True)[1],
            num_key_value_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            hidden_act=GATED_ACTIVATIONS[cfg.get("activation")],
            rms_norm_eps=cfg.get("rms_norm_epsilon"),
            rope_theta=cfg.get("rotary_emb_base"),
            rope_scaling=cfg.get("rope_scaling"),
            attention_bias=cfg.attention_bias != "none",
            mlp_bias=bool(cfg.get("use_bias_in_mlp")),
        )
        if head == Head.SEQ_CLS:
            hf_config.num_labels = 1
        return hf_config

    def from_hf_config(self, hf_config) -> dict:
        """Import: LlamaConfig -> NeoX args. Reads every field in hf_mapped_fields
        (vocab_size is checked against the embedding instead), and raises for
        values NeoX can't represent."""
        return {
            **self.common_neox_args(hf_config),
            **gated_mlp_neox_args(hf_config.intermediate_size),
            **head_dim_neox_args(hf_config),
            "num_kv_heads": hf_config.num_key_value_heads,
            "activation": invert(GATED_ACTIVATIONS, hf_config.hidden_act, "hidden_act"),
            "norm": "rmsnorm",
            "rms_norm_epsilon": hf_config.rms_norm_eps,
            "use_bias_in_norms": False,
            "pos_emb": "rotary",
            "rotary_pct": 1.0,
            "rotary_emb_base": hf_config.rope_theta,
            "rope_scaling": rope_scaling_from_hf(hf_config.rope_scaling),
            "use_bias_in_attn_linear": "all" if hf_config.attention_bias else "none",
            "use_bias_in_mlp": bool(hf_config.mlp_bias),
        }

    def param_map(self, cfg: NeoXConfig, head: Head) -> ParamMap:
        """Every weight, NeoX name <-> HF name. Layer keys are relative to hf_layer_prefix."""
        layer = [
            layout.rmsnorm("input_layernorm", "input_layernorm.weight"),
            layout.rmsnorm(
                "post_attention_layernorm", "post_attention_layernorm.weight"
            ),
            layout.qkv(
                cfg,
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
            ),
            layout.attention_out("self_attn.o_proj.weight"),
            *layout.gated_mlp(
                cfg,
                up="mlp.up_proj.weight",
                gate="mlp.gate_proj.weight",
                down="mlp.down_proj.weight",
            ),
        ]
        if cfg.attention_bias != "none":
            layer.append(
                layout.qkv(
                    cfg,
                    "self_attn.q_proj.bias",
                    "self_attn.k_proj.bias",
                    "self_attn.v_proj.bias",
                )
            )
            if cfg.attention_bias == "all":
                layer.append(layout.attention_out_bias("self_attn.o_proj.bias"))
            else:  # "qkv": HF has an o_proj bias too, so export it as zeros
                layer.append(
                    zeros(
                        "self_attn.o_proj.bias",
                        [cfg.hidden_size],
                        "use_bias_in_attn_linear is 'qkv'",
                    )
                )
        if cfg.get("use_bias_in_mlp"):
            layer += layout.gated_mlp_bias(
                cfg,
                up="mlp.up_proj.bias",
                gate="mlp.gate_proj.bias",
                down="mlp.down_proj.bias",
            )
        return ParamMap(
            hf_layer_prefix="model.layers.{i}.",
            embedding=[layout.embedding("model.embed_tokens.weight")],
            layer=layer,
            final_norm=[layout.rmsnorm("norm", "model.norm.weight")],
            head=layout.lm_head(cfg, head, "lm_head.weight"),
        )
