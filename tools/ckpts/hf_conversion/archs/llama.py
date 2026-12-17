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

"""LlamaForCausalLM <-> NeoX: the reference dense decoder (see _dense_decoder.py)."""

from transformers import LlamaConfig

from ..spec import register
from ._dense_decoder import DenseDecoderSpec


@register
class LlamaSpec(DenseDecoderSpec):
    name = "llama"
    hf_model_type = "llama"
    hf_config_class = LlamaConfig
    causal_lm_class = "LlamaForCausalLM"
    seq_cls_class = "LlamaForSequenceClassification"
    # Defaults: RMSNorm, attention_bias and mlp_bias flags, head_dim, rope_scaling
    hf_inert_fields = {
        "use_cache": "a generation switch",
        "pretraining_tp": "splits the same matmuls into slices; same result",
    }
