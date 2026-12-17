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

"""Qwen2ForCausalLM <-> NeoX: a dense decoder with q/k/v biases and no o_proj bias.

This is the HF class of Qwen1.5, Qwen2 and Qwen2.5. Qwen1's architecture is the
same (configs/qwen1), so Qwen1-shaped NeoX models export to it too; Qwen1's
own HF checkpoints use remote code and aren't importable here.
"""

from transformers import Qwen2Config

from ..spec import register
from ._common import QwenSlidingWindowOff
from ._dense_decoder import DenseDecoderSpec


@register
class Qwen2Spec(QwenSlidingWindowOff, DenseDecoderSpec):
    name = "qwen2"
    hf_model_type = "qwen2"
    hf_config_class = Qwen2Config
    causal_lm_class = "Qwen2ForCausalLM"
    seq_cls_class = "Qwen2ForSequenceClassification"
    attention_bias = "qkv"
    mlp_bias = "none"
    has_head_dim = False  # Qwen2Config has no head_dim field in transformers 4.51
