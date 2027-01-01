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

import pytest
import torch

from megatron import mpu
from megatron.model.norms import get_norm
from megatron.model.word_embeddings import Embedding
from megatron.neox_arguments import NeoXArgs


@pytest.mark.cpu
@pytest.mark.parametrize("norm_name", ["non_parametric_rmsnorm", "layernorm"])
def test_embedding_norm_matches_norm_and_skips_sp_sync(monkeypatch, norm_name):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)

    def build(embedding_norm, use_embedding_norm=True):
        args = NeoXArgs(
            global_num_gpus=1,
            model_parallel_size=1,
            train_micro_batch_size_per_gpu=1,
            use_cpu_initialization=True,
            num_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            seq_length=6,
            max_position_embeddings=6,
            padded_vocab_size=32,
            pos_emb="rotary",
            embedding_dropout=0.0,
            embedding_norm=embedding_norm,
            rms_norm_epsilon=1e-6,
            layernorm_epsilon=1e-6,
            tokenizer_type="CharLevelTokenizer",
        )
        init = torch.nn.init.xavier_uniform_
        return args, Embedding(
            args,
            args.hidden_size,
            args.padded_vocab_size,
            args.max_position_embeddings,
            args.embedding_dropout,
            init,
            use_embedding_norm=use_embedding_norm,
        )

    args, normed = build(norm_name)
    _, plain = build(None)
    _, output_stage = build(norm_name, use_embedding_norm=False)
    assert output_stage.embedding_norm is None

    with torch.no_grad():
        plain.word_embeddings.weight.copy_(normed.word_embeddings.weight)
    norm_cls, eps = get_norm(args, norm_name)
    assert eps == 1e-6
    ref_norm = norm_cls(args.hidden_size, eps=eps)
    for param in normed.embedding_norm.parameters():
        assert getattr(param, "skip_sequence_parallel_grad_sync", False) is True
    input_ids = torch.arange(6).unsqueeze(0)
    position_ids = torch.arange(6).unsqueeze(0)
    expected = ref_norm(plain(input_ids, position_ids))
    torch.testing.assert_close(normed(input_ids, position_ids), expected)
