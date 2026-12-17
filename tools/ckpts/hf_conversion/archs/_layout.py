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

"""NeoX's own weight layout, as Params a spec can list in its param_map.

Whatever HF class a spec targets, NeoX stores attention and MLP weights the
same way. These helpers hold that knowledge (how Q, K and V are packed per
tensor-parallel rank, the order of the gated MLP's halves, what NeoX calls
each weight) so it exists in one place. They take the HF key names as
arguments, and the spec decides which helpers to use.
"""

from typing import List

from ..config import NeoXConfig
from ..spec import (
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
    """The token embedding (vocab-parallel, so split by rows)."""
    return column("word_embeddings.weight", hf_key)


def lm_head(
    cfg: NeoXConfig, head: Head, hf_key: str, score_key: str = "score.weight"
) -> List[Param]:
    """The output layer: NeoX's untied final_linear, or a reward model's rm_linear.

    Empty when the output layer is tied to the embedding (HF re-ties it on load).
    """
    if head == Head.SEQ_CLS:
        return [row("rm_linear.weight", score_key)]
    if cfg.get("no_weight_tying"):
        return [column("final_linear.weight", hf_key)]
    return []


def qkv(cfg: NeoXConfig, q: str, k: str, v: str) -> Param:
    """NeoX's attention.query_key_value as HF's separate q, k and v projections.

    Pass the weights' keys (".weight") or the biases' (".bias"). With GQA each
    rank holds [Q_r; K_r; V_r]; without it NeoX interleaves Q, K and V per head.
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


def attention_out(hf_key: str) -> Param:
    """The attention output projection (row-parallel)."""
    return row("attention.dense.weight", hf_key)


def attention_out_bias(hf_key: str) -> Param:
    return row_bias("attention.dense.bias", hf_key)


def gated_mlp(cfg: NeoXConfig, up: str, gate: str, down: str) -> List[Param]:
    """A gated MLP's weights: NeoX's linear1 holds [up; gate] on each rank, linear2 is down."""
    width = cfg.mlp_sizes(gated=True)[1]
    return [
        column("mlp.linear1.weight", (up, gate), parts=(width, width)),
        row("mlp.linear2.weight", down),
    ]


def gated_mlp_bias(cfg: NeoXConfig, up: str, gate: str, down: str) -> List[Param]:
    width = cfg.mlp_sizes(gated=True)[1]
    return [
        column("mlp.linear1.bias", (up, gate), parts=(width, width)),
        row_bias("mlp.linear2.bias", down),
    ]


def rmsnorm(neox_module: str, hf_key: str) -> Param:
    """An RMSNorm weight; NeoX's RMSNorm calls it `scale`."""
    return replicated(f"{neox_module}.scale", hf_key)
