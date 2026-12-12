# Copyright (c) 2025, EleutherAI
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

from pathlib import Path

import pytest

from megatron.neox_arguments import NeoXArgs


@pytest.mark.cpu
@pytest.mark.parametrize("slurm", [False, True])
def test_torchrun_config_and_worker_ranks(tmp_path, monkeypatch, slurm):
    config = tmp_path / "launcher.yml"
    config.write_text(
        "launcher: torchrun\nglobal_num_gpus: 4\n"
        f"deepspeed_slurm: {str(slurm).lower()}\n"
    )
    root = Path(__file__).resolve().parents[2]
    args = NeoXArgs.consume_deepy_args(
        [str(root / "train.py"), str(root / "configs/19M.yml"), str(config)]
    )
    command = args.get_deepspeed_main_args()
    assert command[command.index("--launcher") + 1] == "torchrun"
    assert command.index("--launcher") < command.index(args.user_script)

    if slurm:
        monkeypatch.setenv("SLURM_LOCALID", "0")
        monkeypatch.setenv("SLURM_PROCID", "1")
        monkeypatch.setenv("SLURM_NTASKS", "2")
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setenv("WORLD_SIZE", "4")

    worker = NeoXArgs.consume_neox_args(
        input_args=command[command.index(args.user_script) + 1 :]
    )
    worker.configure_distributed_args()
    assert (worker.local_rank, worker.rank, worker.world_size) == (1, 3, 4)
