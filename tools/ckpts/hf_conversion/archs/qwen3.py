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

"""Qwen3ForCausalLM <-> NeoX: Llama's layout plus per-head QK RMSNorm.

Qwen3 normalizes each query and key head over head_dim before RoPE, with one
weight vector for Q and one for K shared by all heads. That is NeoX's
use_qk_norm with qk_norm_type "per_head" and an RMSNorm.

Qwen3 sizes whose head_dim * num_attention_heads != hidden_size (0.6B, 4B,
32B) need an explicit head_dim, which NeoX doesn't have yet, so they're
rejected on import.
"""

from transformers import Qwen3Config

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import register, replicated
from .llama import LlamaSpec


@register
class Qwen3Spec(LlamaSpec):
    name = "qwen3"
    hf_model_type = "qwen3"
    hf_config_class = Qwen3Config
    causal_lm_class = "Qwen3ForCausalLM"
    seq_cls_class = "Qwen3ForSequenceClassification"
    handled_args = LlamaSpec.handled_args | {"use_qk_norm"}

    def validate(self, cfg: NeoXConfig) -> None:
        super().validate(cfg)
        target = self.causal_lm_class
        require(cfg, "use_qk_norm", [True], target)
        require(cfg, "qk_norm_type", ["per_head"], target)
        qk_norm = cfg.get("qk_norm") or cfg.get("norm")
        if qk_norm not in ("rmsnorm", "te_rmsnorm"):
            raise UnsupportedConfigError(
                f"Qwen3's QK-norm is an RMSNorm with weights; qk_norm={qk_norm!r} isn't."
            )
        # Qwen3Config's attention_bias covers q, k, v and o_proj, like Llama's;
        # it has no MLP bias.
        require(cfg, "use_bias_in_mlp", [False], target)

    def hf_config_args(self, cfg, vocab_size):
        args = super().hf_config_args(cfg, vocab_size)
        del args["mlp_bias"]
        args.update(use_sliding_window=False, sliding_window=None)
        return args

    def from_hf_config(self, hf_config):
        if getattr(hf_config, "use_sliding_window", False):
            raise UnsupportedConfigError(
                "use_sliding_window=True: Qwen3 windows only the layers from "
                "max_window_layers on, which NeoX's sliding_window_width can't express."
            )
        args = super().from_hf_config(hf_config)
        args.update(
            use_qk_norm=True,
            qk_norm="rmsnorm",
            qk_norm_type="per_head",
            # HF keeps separate Q and K weights; NeoX's shared norm would tie them
            qk_norm_separate=True,
        )
        return args

    def extra_layer_params(self, cfg: NeoXConfig):
        # With qk_norm_separate false NeoX stores one shared norm under both
        # names, so this mapping holds either way.
        return [
            replicated("attention.q_layernorm.scale", "self_attn.q_norm.weight"),
            replicated("attention.k_layernorm.scale", "self_attn.k_norm.weight"),
        ]
