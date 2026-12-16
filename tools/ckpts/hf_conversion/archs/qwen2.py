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

"""Qwen2ForCausalLM <-> NeoX: Llama's layout with Q/K/V biases and no o_proj bias.

This is the HF class of Qwen1.5, Qwen2 and Qwen2.5. Qwen1's architecture is the
same (configs/qwen1), so Qwen1-shaped NeoX models export to it too; Qwen1's
own HF checkpoints use remote code and aren't importable here.
"""

from transformers import Qwen2Config

from ..config import NeoXConfig, UnsupportedConfigError, require
from ..spec import register, zeros
from .llama import LlamaSpec


@register
class Qwen2Spec(LlamaSpec):
    name = "qwen2"
    hf_model_type = "qwen2"
    hf_config_class = Qwen2Config
    causal_lm_class = "Qwen2ForCausalLM"
    seq_cls_class = "Qwen2ForSequenceClassification"

    def validate(self, cfg: NeoXConfig) -> None:
        super().validate(cfg)
        target = self.causal_lm_class
        # Qwen2 always has q/k/v biases and never an o_proj or MLP bias.
        require(cfg, "use_bias_in_attn_linear", ["qkv", "none"], target)
        require(cfg, "use_bias_in_mlp", [False], target)

    def hf_config_args(self, cfg, vocab_size):
        args = super().hf_config_args(cfg, vocab_size)
        for key in ("attention_bias", "mlp_bias", "head_dim"):
            del args[key]
        # NeoX applies no sliding window here (the guard rejects sliding_window_width).
        args.update(use_sliding_window=False, sliding_window=None)
        return args

    def from_hf_config(self, hf_config):
        if getattr(hf_config, "use_sliding_window", False):
            raise UnsupportedConfigError(
                "use_sliding_window=True: Qwen2 windows only the layers from "
                "max_window_layers on, which NeoX's sliding_window_width can't express."
            )
        args = super().from_hf_config(hf_config)
        args.update(use_bias_in_attn_linear="qkv", use_bias_in_mlp=False)
        return args

    def attention_bias_params(self, cfg: NeoXConfig):
        if cfg.attention_bias == "qkv":
            return [self.qkv_param(cfg, "bias")]
        # "none": Qwen2 has the biases anyway, so they're exported as zeros
        kv = cfg.num_kv_heads * cfg.head_dim
        reason = "use_bias_in_attn_linear is 'none'"
        return [
            zeros("self_attn.q_proj.bias", [cfg.hidden_size], reason),
            zeros("self_attn.k_proj.bias", [kv], reason),
            zeros("self_attn.v_proj.bias", [kv], reason),
        ]
