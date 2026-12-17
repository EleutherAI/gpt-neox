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

"""MistralForCausalLM <-> NeoX: a dense decoder with an every-layer sliding window and no biases."""

from transformers import MistralConfig

from ..spec import register
from ._dense_decoder import DenseDecoderSpec


@register
class MistralSpec(DenseDecoderSpec):
    name = "mistral"
    hf_model_type = "mistral"
    hf_config_class = MistralConfig
    causal_lm_class = "MistralForCausalLM"
    seq_cls_class = "MistralForSequenceClassification"
    attention_bias = "none"
    mlp_bias = "none"
    sliding_window = True
    has_rope_scaling = (
        False  # MistralConfig has no rope_scaling field in transformers 4.51
    )
