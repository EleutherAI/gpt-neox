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

"""Base spec for HF dense decoders with separate q/k/v/o projections and a gated MLP.

That's the layout of LlamaForCausalLM and of the many HF classes built like it
(Mistral, Qwen2, Qwen3, OLMo, ...). They differ in a few switches: which norm,
which biases exist, QK-norm, sliding windows, and which config fields the
class has. A spec for such a class subclasses DenseDecoderSpec directly and
sets those switches. It doesn't inherit from another model's spec, so a
change to one class can't leak into another.

Everything is additive: a switch turns a field, a NeoX arg and parameters on.
Nothing is deleted after the fact, so a spec can't pass its HF config class
a field that class doesn't have.
"""

from typing import Any, Dict, FrozenSet, List, Optional

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import (
    ArchSpec,
    Head,
    InterleavedQKV,
    Param,
    ParamMap,
    column,
    replicated,
    row,
    row_bias,
    zeros,
)
from ._common import invert, rope_scaling_from_hf

# NeoX gated activation -> HF hidden_act (HF applies it to gate_proj)
GATED_ACTIVATIONS = {"swiglu": "silu", "geglu": "gelu", "reglu": "relu"}

# NeoX norm args each HF norm corresponds to
RMSNORM = ("rmsnorm", "te_rmsnorm")
NON_PARAMETRIC_LAYERNORM = ("non_parametric_layernorm",)


class DenseDecoderSpec(ArchSpec):
    # --- switches describing the HF class; subclasses set these ---

    # The NeoX norm args the HF class's norm matches. RMSNORM norms have a
    # weight and an rms_norm_eps field; NON_PARAMETRIC_LAYERNORM norms have
    # neither, and their eps is fixed at norm_eps.
    norm = RMSNORM
    norm_eps: Optional[float] = None
    # Attention biases:
    #   "flag": config.attention_bias turns on q, k, v and o biases together
    #   "qkv":  q, k and v always have biases, o_proj never does
    #   "none": no biases
    attention_bias = "flag"
    # MLP biases: "flag" (config.mlp_bias, on gate/up/down) or "none"
    mlp_bias = "flag"
    # Per-head QK RMSNorm with q_norm / k_norm weights (Qwen3)
    qk_norm = False
    # config.sliding_window windows every layer (Mistral)
    sliding_window = False
    # Whether the config class has head_dim and rope_scaling fields
    has_head_dim = True
    has_rope_scaling = True
    # Class fields this base doesn't know, beyond the switches above
    extra_hf_mapped: FrozenSet[str] = frozenset()

    hf_inert_fields = {"use_cache": "a generation switch"}

    # --- what the switches imply ---

    @property
    def handled_args(self) -> FrozenSet[str]:
        args = {
            "norm",
            "use_bias_in_norms",  # these norms have no bias either way
            "pos_emb",
            "rotary_pct",
            "rotary_emb_base",
            "activation",
            "use_bias_in_attn_linear",
            "use_bias_in_mlp",
        }
        if self.has_rope_scaling:
            args.add("rope_scaling")
        if self.qk_norm:
            args.add("use_qk_norm")
        if self.sliding_window:
            args.add("sliding_window_width")
        return frozenset(args)

    @property
    def hf_mapped_fields(self) -> FrozenSet[str]:
        fields = set(self.COMMON_HF_MAPPED) | {
            "intermediate_size",
            "hidden_act",
            "num_key_value_heads",
            "rope_theta",
        }
        fields |= {"rms_norm_eps"} if self.norm == RMSNORM else set()
        fields |= {"head_dim"} if self.has_head_dim else set()
        fields |= {"rope_scaling"} if self.has_rope_scaling else set()
        fields |= {"attention_bias"} if self.attention_bias == "flag" else set()
        fields |= {"mlp_bias"} if self.mlp_bias == "flag" else set()
        fields |= {"sliding_window"} if self.sliding_window else set()
        return frozenset(fields | self.extra_hf_mapped)

    def allowed_attention_bias(self) -> List[str]:
        # "qkv" maps onto "flag" with a zero o_proj bias, and "none" onto
        # "qkv" with zero q/k/v biases
        return {
            "flag": ["all", "none", "qkv"],
            "qkv": ["qkv", "none"],
            "none": ["none"],
        }[self.attention_bias]

    # --- NeoX config checks ---

    def validate(self, cfg: NeoXConfig) -> None:
        target = self.causal_lm_class
        require(cfg, "norm", list(self.norm), target)
        if self.norm == NON_PARAMETRIC_LAYERNORM:
            require(cfg, "layernorm_epsilon", [self.norm_eps], target)
        require(cfg, "pos_emb", ["rotary"], target)
        require(cfg, "rotary_pct", [1.0], target)
        require(cfg, "activation", list(GATED_ACTIVATIONS), target)
        require(cfg, "use_bias_in_attn_linear", self.allowed_attention_bias(), target)
        if cfg.decoupled_head_dim and not self.has_head_dim:
            raise UnsupportedConfigError(
                f"head_dim={cfg.head_dim} with {cfg.num_heads} heads doesn't match "
                f"hidden_size={cfg.hidden_size}, and {self.hf_config_class.__name__} "
                "has no head_dim field: it always uses hidden_size / heads."
            )
        if self.mlp_bias == "none":
            require(cfg, "use_bias_in_mlp", [False], target)
        if self.qk_norm:
            require(cfg, "use_qk_norm", [True], target)
            require(cfg, "qk_norm_type", ["per_head"], target)
            qk_norm = cfg.get("qk_norm") or cfg.get("norm")
            if qk_norm not in RMSNORM:
                raise UnsupportedConfigError(
                    f"{target}'s QK-norm is an RMSNorm with weights; qk_norm={qk_norm!r} isn't."
                )
        linear1_out, linear2_in = cfg.mlp_sizes(gated=True)
        if linear1_out != 2 * linear2_in:
            raise UnsupportedConfigError(
                f"This config builds a gated MLP of mismatched widths "
                f"({linear1_out} vs 2 x {linear2_in})."
            )

    # --- config mapping ---

    def to_hf_config(self, cfg: NeoXConfig, vocab_size: int, head: Head):
        args = {
            **self.common_hf_config_args(cfg, vocab_size),
            "intermediate_size": cfg.mlp_sizes(gated=True)[1],
            "num_key_value_heads": cfg.num_kv_heads,
            "hidden_act": GATED_ACTIVATIONS[cfg.get("activation")],
            "rope_theta": cfg.get("rotary_emb_base"),
        }
        if self.norm == RMSNORM:
            args["rms_norm_eps"] = cfg.get("rms_norm_epsilon")
        if self.has_head_dim:
            args["head_dim"] = cfg.head_dim
        if self.has_rope_scaling:
            args["rope_scaling"] = self.hf_rope_scaling(cfg)
        if self.attention_bias == "flag":
            args["attention_bias"] = cfg.attention_bias != "none"
        if self.mlp_bias == "flag":
            args["mlp_bias"] = bool(cfg.get("use_bias_in_mlp"))
        if self.sliding_window:
            # HF's window counts the current token; NeoX's width doesn't.
            width = cfg.get("sliding_window_width")
            args["sliding_window"] = width + 1 if width is not None else None
        args.update(self.extra_hf_config_args(cfg))
        hf_config = self.hf_config_class(**args)
        if head == Head.SEQ_CLS:
            hf_config.num_labels = 1
        return hf_config

    def from_hf_config(self, hf_config) -> Dict[str, Any]:
        self.check_hf_values(hf_config)
        args = {
            **self.common_neox_args(hf_config),
            # NeoX shrinks a gated MLP's intermediate_size by 2/3; 3x gives back F exactly.
            "intermediate_size": 3 * hf_config.intermediate_size,
            "mlp_multiple_of": 1,
            "num_kv_heads": hf_config.num_key_value_heads,
            "norm": self.norm[0],
            "use_bias_in_norms": False,
            "pos_emb": "rotary",
            "rotary_pct": 1.0,
            "rotary_emb_base": hf_config.rope_theta,
            "activation": invert(GATED_ACTIVATIONS, hf_config.hidden_act, "hidden_act"),
        }
        if self.has_head_dim and hf_config.head_dim is not None:
            # Only written when it decouples the query width from hidden_size,
            # so other configs don't depend on the head_dim arg (#1436).
            if (
                hf_config.head_dim * hf_config.num_attention_heads
                != hf_config.hidden_size
            ):
                args["head_dim"] = hf_config.head_dim
        if self.norm == RMSNORM:
            args["rms_norm_epsilon"] = hf_config.rms_norm_eps
        else:
            args["layernorm_epsilon"] = self.norm_eps
        if self.has_rope_scaling:
            args["rope_scaling"] = rope_scaling_from_hf(hf_config.rope_scaling)
        if self.attention_bias == "flag":
            args["use_bias_in_attn_linear"] = (
                "all" if hf_config.attention_bias else "none"
            )
        else:
            args["use_bias_in_attn_linear"] = self.attention_bias
        if self.mlp_bias == "flag":
            args["use_bias_in_mlp"] = bool(hf_config.mlp_bias)
        else:
            args["use_bias_in_mlp"] = False
        if self.qk_norm:
            # HF keeps separate Q and K weights; NeoX's shared norm would tie them
            args.update(
                use_qk_norm=True,
                qk_norm="rmsnorm",
                qk_norm_type="per_head",
                qk_norm_separate=True,
            )
        if self.sliding_window:
            window = hf_config.sliding_window
            args["sliding_window_width"] = window - 1 if window is not None else None
        args.update(self.extra_neox_args(hf_config))
        return args

    def hf_rope_scaling(self, cfg: NeoXConfig):
        """NeoX rope_scaling in the format the HF config class expects."""
        return cfg.get("rope_scaling")

    # Hooks for class fields the switches don't cover (list them in extra_hf_mapped)

    def extra_hf_config_args(self, cfg: NeoXConfig) -> Dict[str, Any]:
        return {}

    def extra_neox_args(self, hf_config) -> Dict[str, Any]:
        return {}

    def check_hf_values(self, hf_config) -> None:
        """Raise for HF config values NeoX can't represent."""

    # --- parameters ---

    def param_map(self, cfg: NeoXConfig, head: Head) -> ParamMap:
        ffn = cfg.mlp_sizes(gated=True)[1]
        layer = [
            self.qkv_param(cfg, "weight"),
            row("attention.dense.weight", "self_attn.o_proj.weight"),
            # NeoX's linear1 holds [up; gate] on each rank.
            column(
                "mlp.linear1.weight",
                ("mlp.up_proj.weight", "mlp.gate_proj.weight"),
                parts=(ffn, ffn),
            ),
            row("mlp.linear2.weight", "mlp.down_proj.weight"),
            *self.attention_bias_params(cfg),
            *self.mlp_bias_params(cfg),
        ]
        final_norm = []
        if self.norm == RMSNORM:
            layer += [
                replicated("input_layernorm.scale", "input_layernorm.weight"),
                replicated(
                    "post_attention_layernorm.scale", "post_attention_layernorm.weight"
                ),
            ]
            final_norm = [replicated("norm.scale", "model.norm.weight")]
        if self.qk_norm:
            # With qk_norm_separate false NeoX stores one shared norm under both
            # names, so this mapping holds either way.
            layer += [
                replicated("attention.q_layernorm.scale", "self_attn.q_norm.weight"),
                replicated("attention.k_layernorm.scale", "self_attn.k_norm.weight"),
            ]
        return ParamMap(
            hf_layer_prefix="model.layers.{i}.",
            embedding=[column("word_embeddings.weight", "model.embed_tokens.weight")],
            layer=layer,
            final_norm=final_norm,
            head=self.head_params(cfg, head),
        )

    @staticmethod
    def qkv_param(cfg: NeoXConfig, suffix: str) -> Param:
        hf = tuple(f"self_attn.{p}_proj.{suffix}" for p in "qkv")
        neox = f"attention.query_key_value.{suffix}"
        if cfg.uses_gqa:  # each rank holds [Q_r; K_r; V_r]
            kv = cfg.num_kv_heads * cfg.head_dim
            return column(neox, hf, parts=(cfg.query_size, kv, kv))
        return column(neox, hf, codec=InterleavedQKV(cfg.head_dim))

    def attention_bias_params(self, cfg: NeoXConfig) -> List[Param]:
        bias = cfg.attention_bias
        if bias == "none":
            if self.attention_bias != "qkv":
                return []
            # the class always has q/k/v biases: export them as zeros
            kv = cfg.num_kv_heads * cfg.head_dim
            reason = "use_bias_in_attn_linear is 'none'"
            return [
                zeros("self_attn.q_proj.bias", [cfg.query_size], reason),
                zeros("self_attn.k_proj.bias", [kv], reason),
                zeros("self_attn.v_proj.bias", [kv], reason),
            ]
        params = [self.qkv_param(cfg, "bias")]
        if bias == "all":
            params.append(row_bias("attention.dense.bias", "self_attn.o_proj.bias"))
        elif self.attention_bias == "flag":
            # "qkv" in a class whose flag also adds an o_proj bias: keep it at zero
            params.append(
                zeros(
                    "self_attn.o_proj.bias",
                    [cfg.hidden_size],
                    "use_bias_in_attn_linear is 'qkv'",
                )
            )
        return params

    def mlp_bias_params(self, cfg: NeoXConfig) -> List[Param]:
        if not cfg.get("use_bias_in_mlp"):
            return []
        ffn = cfg.mlp_sizes(gated=True)[1]
        return [
            column(
                "mlp.linear1.bias",
                ("mlp.up_proj.bias", "mlp.gate_proj.bias"),
                parts=(ffn, ffn),
            ),
            row_bias("mlp.linear2.bias", "mlp.down_proj.bias"),
        ]

    @staticmethod
    def head_params(cfg: NeoXConfig, head: Head) -> List[Param]:
        if head == Head.SEQ_CLS:
            return [row("rm_linear.weight", "score.weight")]
        if cfg.get("no_weight_tying"):
            return [column("final_linear.weight", "lm_head.weight")]
        return []
