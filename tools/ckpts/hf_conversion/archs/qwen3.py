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

"""Qwen3ForCausalLM <-> NeoX: a dense decoder with per-head QK RMSNorm.

Qwen3 normalizes each query and key head over head_dim before RoPE, with one
weight vector for Q and one for K shared by all heads. That is NeoX's
use_qk_norm with qk_norm_type "per_head" and an RMSNorm.

Qwen3 sizes whose head_dim * num_attention_heads != hidden_size (0.6B, 4B,
32B) import with an explicit head_dim in the NeoX config, which needs
EleutherAI/gpt-neox#1436 to train or run. Other sizes don't set head_dim.
"""

from transformers import Qwen3Config

from ..spec import register
from ._common import QwenSlidingWindowOff
from ._dense_decoder import DenseDecoderSpec


@register
class Qwen3Spec(QwenSlidingWindowOff, DenseDecoderSpec):
    name = "qwen3"
    hf_model_type = "qwen3"
    hf_config_class = Qwen3Config
    causal_lm_class = "Qwen3ForCausalLM"
    seq_cls_class = "Qwen3ForSequenceClassification"
    mlp_bias = "none"  # attention_bias is a flag, as in Llama
    qk_norm = True
