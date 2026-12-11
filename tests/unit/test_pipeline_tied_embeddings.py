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

import multiprocessing
import os
import socket
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import pytest


def _round_trip(rank, port, checkpoint_dir):
    """Save one pipeline stage of a tied-embedding model, reload it into a freshly
    initialized model, and return the tied module's parameters and every
    parameter whose value did not survive the round trip."""
    import deepspeed
    import torch
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine import (
        TorchCheckpointEngine,
    )
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron import mpu
    from megatron.model import GPT2ModelPipe
    from megatron.neox_arguments import NeoXArgs
    from tests.common import BASE_CONFIG

    # The test runs on the CPU, so hide GPUs: rank 1 would otherwise ask for cuda:1.
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE="2",
    )
    deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(num_pp=2, num_mp=1, num_dp=1)
    mpu.initialize_model_parallel(1, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)

    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=2,
        pipe_parallel_size=2,
        no_weight_tying=False,
        pos_emb="learned",
        seq_length=16,
        max_position_embeddings=16,
        use_cpu_initialization=True,
        precision="fp32",
        checkpoint_activations=False,
        partition_activations=False,
        tokenizer_type="CharLevelTokenizer",
        attention_config=[[["global"], "all"]],
    )
    args = NeoXArgs.from_dict(config)
    args.build_tokenizer()

    def build(seed):
        torch.manual_seed(seed)
        model = GPT2ModelPipe(neox_args=args, topology=topology)
        # the pipeline engine sets this from the DeepSpeed config
        model.checkpoint_parallel_write_pipeline = False
        return model

    engine = TorchCheckpointEngine()
    model = build(seed=0)
    # Stands in for training: an optimizer step, or weight decay alone, moves
    # every parameter the stage registers.
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    saved = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.save_state_dict(checkpoint_dir, engine)
    torch.distributed.barrier()

    reloaded = build(seed=1)
    reloaded.load_state_dir(checkpoint_dir, engine)
    mismatched = sorted(
        n for n, p in reloaded.named_parameters() if not torch.equal(p, saved[n])
    )
    tied = sorted(n for n, _ in reloaded.tied_modules.embed.named_parameters())
    return tied, mismatched


@pytest.mark.cpu
def test_tied_embeddings_survive_pipeline_checkpoint_round_trip(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(2, mp_context=context) as pool:
        futures = [
            pool.submit(_round_trip, rank, port, str(tmp_path)) for rank in range(2)
        ]
        (input_tied, input_mismatched), (output_tied, output_mismatched) = [
            f.result() for f in futures
        ]

    assert input_mismatched == []
    assert output_mismatched == []
    # The input stage embeds positions; the output stage only needs the token
    # table for its logits.
    assert "position_embeddings.weight" in input_tied
    assert output_tied == ["word_embeddings.weight"]
