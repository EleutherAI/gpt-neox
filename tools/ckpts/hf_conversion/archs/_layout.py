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

"""NeoX parameter names and tensor-parallel layouts for common layers."""

from typing import List

from ..config import NeoXConfig
from ..weights import (
    Head,
    InterleavedQKV,
    Param,
    column,
    replicated,
    row,
    row_bias,
    zeros,
)


def embedding(hf_key: str) -> Param:
    """Split the token embedding along its vocabulary dimension."""
    return column("word_embeddings.weight", hf_key)


def lm_head(
    cfg: NeoXConfig, head: Head, hf_key: str, score_key: str = "score.weight"
) -> List[Param]:
    """Map the reward head or untied LM head. A tied LM head uses the embedding."""
    if head == Head.SEQ_CLS:
        return [row("rm_linear.weight", score_key)]
    if cfg.get("no_weight_tying"):
        return [column("final_linear.weight", hf_key)]
    return []


def qkv(cfg: NeoXConfig, q: str, k: str, v: str) -> Param:
    """Map fused QKV to three HF projections. GQA packs a slice of each projection
    on every rank. Multi-head attention interleaves Q, K and V per head.
    """
    suffix = q.rsplit(".", 1)[1]
    neox = f"attention.query_key_value.{suffix}"
    if cfg.uses_gqa:
        kv = cfg.num_kv_heads * cfg.head_dim
        return column(neox, (q, k, v), parts=(cfg.query_size, kv, kv))
    return column(neox, (q, k, v), codec=InterleavedQKV(cfg.head_dim))


def qkv_bias_zeros(cfg: NeoXConfig, q: str, k: str, v: str, reason: str) -> List[Param]:
    """Zero q, k and v biases, for an HF class that always has them when NeoX has none."""
    kv = cfg.num_kv_heads * cfg.head_dim
    return [
        zeros(q, [cfg.query_size], reason),
        zeros(k, [kv], reason),
        zeros(v, [kv], reason),
    ]


def rmsnorm(neox_module: str, hf_key: str) -> Param:
    """NeoX stores the RMSNorm weight under `scale`."""
    return replicated(f"{neox_module}.scale", hf_key)


def layernorm(cfg: NeoXConfig, neox: str, hf: str) -> List[Param]:
    """Map a LayerNorm to an HF module that always has a bias."""
    weight = replicated(f"{neox}.weight", f"{hf}.weight")
    if cfg.get("use_bias_in_norms"):
        bias = replicated(f"{neox}.bias", f"{hf}.bias")
    else:
        bias = zeros(f"{hf}.bias", [cfg.hidden_size], "use_bias_in_norms is false")
    return [weight, bias]


def plain_mlp_bias(cfg: NeoXConfig, up: str, down: str) -> List[Param]:
    """Map both biases of an ungated HF MLP, supplying zeros when NeoX omits them."""
    if cfg.get("use_bias_in_mlp"):
        return [column("mlp.linear1.bias", up), row_bias("mlp.linear2.bias", down)]
    width = cfg.mlp_sizes(gated=False)[0]
    return [
        zeros(up, [width], "use_bias_in_mlp is false"),
        zeros(down, [cfg.hidden_size], "use_bias_in_mlp is false"),
    ]
