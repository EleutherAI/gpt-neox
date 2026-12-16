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

"""MistralForCausalLM <-> NeoX: Llama's layout with a sliding window and no biases."""

from transformers import MistralConfig

from ..config import NeoXConfig, require
from ..spec import register
from .llama import LlamaSpec


@register
class MistralSpec(LlamaSpec):
    name = "mistral"
    hf_model_type = "mistral"
    hf_config_class = MistralConfig
    causal_lm_class = "MistralForCausalLM"
    seq_cls_class = "MistralForSequenceClassification"
    handled_args = LlamaSpec.handled_args | {"sliding_window_width"}

    def validate(self, cfg: NeoXConfig) -> None:
        super().validate(cfg)
        # MistralConfig has no attention_bias or mlp_bias. (use_bias_in_attn_linear
        # accepts booleans too; require() normalizes them.)
        require(cfg, "use_bias_in_attn_linear", ["none"], self.causal_lm_class)
        require(cfg, "use_bias_in_mlp", [False], self.causal_lm_class)

    def hf_config_args(self, cfg, vocab_size):
        args = super().hf_config_args(cfg, vocab_size)
        del args["attention_bias"], args["mlp_bias"]
        # HF's window counts the current token; NeoX's width doesn't.
        width = cfg.get("sliding_window_width")
        args["sliding_window"] = width + 1 if width is not None else None
        return args

    def from_hf_config(self, hf_config):
        args = super().from_hf_config(hf_config)
        window = hf_config.sliding_window
        args["sliding_window_width"] = window - 1 if window is not None else None
        return args
