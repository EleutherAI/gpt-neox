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

"""xIELU (`activation: xielu`), the activation with learnable per-layer scalars used by Apertus."""

import os
import runpy
import socket
import sys
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
import yaml

from megatron import mpu
from megatron.model.activations import XIELU
from megatron.model.transformer import ParallelMLP
from megatron.model.utils import get_params_for_weight_decay_optimization
from megatron.neox_arguments import NeoXArgs

try:
    from transformers.activations import XIELUActivation
except ImportError:  # transformers before 4.56
    XIELUActivation = None

pytestmark = pytest.mark.cpu


class ReferenceXIELU(torch.nn.Module):
    """The Python path of Hugging Face's XIELUActivation, whose beta and eps are
    buffers in the model's dtype."""

    def __init__(self, alpha_p, alpha_n, beta=0.5, eps=-1e-6):
        super().__init__()
        self.alpha_p = torch.nn.Parameter(alpha_p.detach().clone())
        self.alpha_n = torch.nn.Parameter(alpha_n.detach().clone())
        self.beta = torch.tensor(beta, dtype=alpha_p.dtype)
        self.eps = torch.tensor(eps, dtype=alpha_p.dtype)

    def forward(self, x):
        alpha_p = F.softplus(self.alpha_p)
        alpha_n = self.beta + F.softplus(self.alpha_n)
        return torch.where(
            x > 0,
            alpha_p * x * x + self.beta * x,
            (torch.expm1(torch.min(x, self.eps)) - x) * alpha_n + self.beta * x,
        )


def _forward_and_grads(module, dtype):
    x = torch.randn(6, 5, 32, generator=torch.Generator().manual_seed(0)) * 3
    x = x.to(dtype)
    eps = torch.tensor(-1e-6, dtype=dtype)
    # zero, the kink at eps (where torch.min splits the gradient), tiny values on
    # either side, and a value whose unused branch overflows in fp16
    x[0, 0, :6] = torch.stack(
        [
            torch.tensor(0.0, dtype=dtype),
            eps,
            eps / 2,
            eps * 2,
            torch.tensor(1e-7, dtype=dtype),
            torch.tensor(-300.0, dtype=dtype),
        ]
    )
    x.requires_grad_(True)
    y = module(x)
    grad_output = torch.randn(y.shape, generator=torch.Generator().manual_seed(1))
    y.backward(grad_output.to(dtype))
    return y, x.grad, module.alpha_p.grad, module.alpha_n.grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_xielu_matches_hugging_face(dtype):
    ours = XIELU(alpha_p_init=1.3, alpha_n_init=0.9, beta=0.5, eps=-1e-6, dtype=dtype)
    # one scalar each, stored before the softplus, initialized to the given values
    assert ours.alpha_p.shape == ours.alpha_n.shape == (1,)
    assert ours.alpha_p.dtype == ours.alpha_n.dtype == dtype
    tolerance = dict(rtol=torch.finfo(dtype).eps, atol=0)
    torch.testing.assert_close(
        F.softplus(ours.alpha_p.double()), torch.tensor([1.3]).double(), **tolerance
    )
    torch.testing.assert_close(
        0.5 + F.softplus(ours.alpha_n.double()),
        torch.tensor([0.9]).double(),
        **tolerance
    )

    references = [ReferenceXIELU(ours.alpha_p, ours.alpha_n)]
    if XIELUActivation is not None:
        hf = XIELUActivation(alpha_p_init=1.3, alpha_n_init=0.9, beta=0.5, dtype=dtype)
        with torch.no_grad():
            hf.alpha_p.copy_(ours.alpha_p)
            hf.alpha_n.copy_(ours.alpha_n)
        references.append(hf)

    # the output and the gradients of x, alpha_p and alpha_n, bit for bit
    actual = _forward_and_grads(ours, dtype)
    for reference in references:
        for a, e in zip(actual, _forward_and_grads(reference, dtype)):
            assert a.dtype == e.dtype
            torch.testing.assert_close(a, e, rtol=0, atol=0)


def _neox_args(**overrides):
    args = dict(
        global_num_gpus=1,
        train_micro_batch_size_per_gpu=1,
        use_cpu_initialization=True,
        num_layers=1,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        max_position_embeddings=4,
        activation="xielu",
        xielu_alpha_p_init=1.1,
        xielu_alpha_n_init=0.7,
        xielu_beta=0.4,
        xielu_eps=-1e-5,
    )
    args.update(overrides)
    return NeoXArgs(**args)


def test_invalid_xielu_settings_are_rejected():
    for overrides, message in [
        (dict(xielu_alpha_p_init=0.0), "`xielu_alpha_p_init` must be positive"),
        (dict(xielu_alpha_n_init=0.4), "must be greater than `xielu_beta`"),
        (dict(moe_num_experts=2), "only supported in dense MLPs"),
        (dict(te_layernorm_mlp=True), "te_layernorm_mlp"),
    ]:
        with pytest.raises(ValueError, match=message):
            _neox_args(**overrides)
    # the checks only apply to xielu
    _neox_args(activation="gelu", xielu_alpha_p_init=0.0, moe_num_experts=2)
    # and the module checks its own arguments
    for kwargs, message in [
        (dict(alpha_p_init=0.0), "alpha_p_init > 0"),
        (dict(alpha_n_init=0.5, beta=0.5), "alpha_n_init > beta"),
    ]:
        with pytest.raises(ValueError, match=message):
            XIELU(**kwargs)


def _make_mlp(monkeypatch, **overrides):
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    monkeypatch.setattr(mpu.initialize, "_MPU_RANK", 0)
    args = _neox_args(**overrides)
    mlp = ParallelMLP(
        args,
        init_method=torch.nn.init.xavier_uniform_,
        output_layer_init_method=torch.nn.init.xavier_uniform_,
        multiple_of=args.mlp_multiple_of,
    )
    return mlp, args


def test_each_mlp_owns_its_xielu_parameters(monkeypatch):
    first, _ = _make_mlp(monkeypatch)
    second, _ = _make_mlp(monkeypatch)
    xielu = first.activation_func
    assert isinstance(xielu, XIELU) and not first.is_gated
    assert xielu.alpha_p is not second.activation_func.alpha_p
    assert {"activation_func.alpha_p", "activation_func.alpha_n"} <= set(
        first.state_dict()
    )
    # the xielu_* arguments reach the module
    assert (xielu.beta, xielu.eps) == (0.4, -1e-5)
    torch.testing.assert_close(F.softplus(xielu.alpha_p), torch.tensor([1.1]))
    torch.testing.assert_close(0.4 + F.softplus(xielu.alpha_n), torch.tensor([0.7]))

    # up_proj -> xIELU -> down_proj, at the full width
    x = torch.randn(4, 2, 8)
    output, _ = first(x)
    up, up_bias = first.linear1(x)
    reference = ReferenceXIELU(xielu.alpha_p, xielu.alpha_n, beta=0.4, eps=-1e-5)
    torch.testing.assert_close(output, first.linear2(reference(up + up_bias))[0])

    # exempt from weight decay by default, through the `activations` group
    for exclude, decayed in [
        (None, False),
        (["norms", "biases"], True),
        (["non_matrix"], False),
    ]:
        mlp, args = _make_mlp(monkeypatch, weight_decay_exclude=exclude)
        decay, no_decay = get_params_for_weight_decay_optimization(mlp, args)
        group = (decay if decayed else no_decay)["params"]
        for scalar in (mlp.activation_func.alpha_p, mlp.activation_func.alpha_n):
            assert any(p is scalar for p in group), exclude


# A whole model on CPU, in processes of its own: TP=2 against TP=1.

NUM_LAYERS = 2
SEQ_LENGTH = 8


def _model_config(model_parallel_size, save=None):
    from tests.common import BASE_CONFIG

    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=model_parallel_size,
        model_parallel_size=model_parallel_size,
        pipe_parallel_size=0,
        num_layers=NUM_LAYERS,
        hidden_size=16,
        intermediate_size=64,
        num_attention_heads=4,
        seq_length=SEQ_LENGTH,
        max_position_embeddings=SEQ_LENGTH,
        train_micro_batch_size_per_gpu=2,
        use_cpu_initialization=True,
        precision="fp32",
        checkpoint_activations=False,
        partition_activations=False,
        tokenizer_type="CharLevelTokenizer",
        activation="xielu",
        distributed_backend="gloo",
        optimizer={"type": "sgd", "params": {"lr": 0.5}},
        lr_decay_style="constant",
        warmup=0.0,
        deepspeed_extra_args={},
        save=save,
        load=save,
        no_save_rng=True,
        no_load_rng=True,
    )
    return config


def _engine(model_parallel_size, save=None):
    """A NeoX model in a DeepSpeed engine, set up like megatron.training does, on CPU."""
    import deepspeed
    from deepspeed.runtime.activation_checkpointing import checkpointing
    from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
    from megatron.training import (
        get_learning_rate_scheduler,
        get_model,
        get_optimizer,
    )

    torch.set_num_threads(1)
    deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
    topology = PipeModelDataParallelTopology(
        num_pp=1, num_mp=model_parallel_size, num_dp=1
    )
    mpu.initialize_model_parallel(model_parallel_size, topology=topology)
    checkpointing.mpu = mpu
    mpu.model_parallel_cuda_manual_seed(1234)
    args = NeoXArgs.from_dict(_model_config(model_parallel_size, save))
    args.build_tokenizer()
    args.rank = torch.distributed.get_rank()
    torch.manual_seed(0)
    model = get_model(args, use_cache=False)
    optimizer, _ = get_optimizer(model, args)
    lr_scheduler = get_learning_rate_scheduler(optimizer, args)
    engine, optimizer, _, lr_scheduler = deepspeed.initialize(
        model=model,
        optimizer=optimizer,
        args=args,
        lr_scheduler=lr_scheduler,
        dist_init_required=False,
        mpu=mpu,
    )
    return engine, optimizer, lr_scheduler, args


def _scalars(module):
    return [(m.alpha_p, m.alpha_n) for m in module.modules() if isinstance(m, XIELU)]


def _train_step(engine):
    """Forward, backward and an optimizer step with gradient clipping. Returns the
    loss, the full logits, the xIELU gradients and the norm of this rank's
    gradients, all from before the step."""
    tokens = torch.randint(
        0, 256, (2, SEQ_LENGTH + 1), generator=torch.Generator().manual_seed(2)
    )
    position_ids = torch.arange(SEQ_LENGTH).expand(2, -1)
    attention_mask = torch.ones(1, 1, SEQ_LENGTH, SEQ_LENGTH).tril() < 0.5
    logits = engine.module((tokens[:, :-1], position_ids, attention_mask))
    loss = mpu.vocab_parallel_cross_entropy(
        logits.float().contiguous(), tokens[:, 1:]
    ).mean()
    engine.backward(loss)
    grads = [(p.grad.clone(), n.grad.clone()) for p, n in _scalars(engine.module)]
    grad_norm = torch.stack([p.grad.norm() for p in engine.module.parameters()])
    engine.step()
    full_logits = mpu.gather_from_model_parallel_region(logits).detach()
    return loss.detach(), full_logits, grads, grad_norm.norm()


def _shard(full, parameter):
    if not getattr(parameter, "model_parallel", False):
        return full
    chunks = full.chunk(mpu.get_model_parallel_world_size(), parameter.partition_dim)
    return chunks[mpu.get_model_parallel_rank()]


def _set_env(rank, world_size, port):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
    )


def _finish():
    # leave together, so no rank exits while another still talks to it
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


def _reference_worker(rank, world_size, port, path, save):
    _set_env(rank, world_size, port)
    engine, _, _, args = _engine(model_parallel_size=1)
    # different in every layer, so that mixing up layers shows
    with torch.no_grad():
        for i, (alpha_p, alpha_n) in enumerate(_scalars(engine.module)):
            alpha_p.fill_(0.3 + 0.2 * i)
            alpha_n.fill_(-0.4 + 0.3 * i)
    initial = {k: v.clone() for k, v in engine.module.state_dict().items()}
    loss, logits, grads, grad_norm = _train_step(engine)
    # so that the step clips, and the TP=2 step only matches if the replicated
    # scalars count once in the norm of the gradients
    assert grad_norm > args.gradient_clipping
    final = {k: v.clone() for k, v in engine.module.state_dict().items()}
    torch.save(
        dict(initial=initial, loss=loss, logits=logits, grads=grads, final=final), path
    )
    _finish()


def _tp_worker(rank, world_size, port, path, save):
    from megatron.checkpointing import load_checkpoint, save_checkpoint

    _set_env(rank, world_size, port)
    reference = torch.load(path)
    engine, optimizer, lr_scheduler, args = _engine(world_size, save)
    with torch.no_grad():
        for name, parameter in engine.module.named_parameters():
            parameter.copy_(_shard(reference["initial"][name], parameter))
    loss, logits, grads, _ = _train_step(engine)

    torch.testing.assert_close(loss, reference["loss"])
    torch.testing.assert_close(logits, reference["logits"])
    # every rank has the full gradient of the scalars, not just its shard's part
    assert len(grads) == NUM_LAYERS
    for actual, expected in zip(grads, reference["grads"]):
        for a, e in zip(actual, expected):
            assert e.abs().item() > 1e-4
            torch.testing.assert_close(a, e)
    # and after the clipped optimizer step every parameter matches TP=1
    for name, parameter in engine.module.named_parameters():
        expected = _shard(reference["final"][name], parameter)
        torch.testing.assert_close(parameter.detach(), expected, msg=name)

    # a checkpoint keeps each layer's scalars
    saved = [(p.clone(), n.clone()) for p, n in _scalars(engine.module)]
    save_checkpoint(args, 1, engine, optimizer, lr_scheduler)
    with torch.no_grad():
        for parameter in engine.module.parameters():
            parameter.zero_()
    assert load_checkpoint(args, engine, optimizer, lr_scheduler) == 1
    for actual, expected in zip(_scalars(engine.module), saved):
        for a, e in zip(actual, expected):
            torch.testing.assert_close(a.detach(), e, rtol=0, atol=0)
    _finish()


def _spawn(worker, world_size, *args):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    mp.spawn(worker, args=(world_size, port, *args), nprocs=world_size)


def test_model_parallel_2_matches_1_and_checkpoints_keep_the_scalars(tmp_path):
    reference, save = str(tmp_path / "reference.pt"), str(tmp_path / "checkpoints")
    _spawn(_reference_worker, 1, reference, None)
    _spawn(_tp_worker, 2, reference, save)


def test_checkpoint_checks_fixed_xielu_settings(monkeypatch):
    from megatron.checkpointing import load_checkpoint, save_ds_checkpoint

    model = Mock()
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: None)
    monkeypatch.setattr(mpu, "get_data_parallel_rank", lambda: 0)

    def save(activation):
        args = _neox_args(activation=activation, no_save_rng=True)
        save_ds_checkpoint(1, model, args)
        state = model.save_checkpoint.call_args.kwargs["client_state"]
        model.load_checkpoint.return_value = ("global_step1", state)
        return state["args"]

    def resume(**overrides):
        args = _neox_args(no_load_rng=True, **overrides)
        return load_checkpoint(args, model, None, None)

    saved = save("xielu")
    assert resume(xielu_alpha_p_init=1.5, xielu_alpha_n_init=1.2) == 1
    for name, changed in [("xielu_beta", 0.5), ("xielu_eps", -1e-6)]:
        with pytest.raises(AssertionError, match=name):
            resume(**{name: changed})

        with monkeypatch.context() as patch:
            patch.delitem(saved, name)
            with pytest.raises(ValueError, match=f"missing required argument {name}"):
                resume()

    save("gelu")
    assert resume(activation="gelu", xielu_beta=0.5, xielu_eps=-1e-6) == 1


def test_hugging_face_conversion_is_refused(tmp_path, monkeypatch):
    from tools.ckpts import convert_hf_llama_to_neox, convert_neox_to_hf

    config = _model_config(model_parallel_size=1)
    with pytest.raises(NotImplementedError, match="cannot be exported"):
        convert_neox_to_hf.convert(
            str(tmp_path / "checkpoint"), config, str(tmp_path / "hf")
        )
    with pytest.raises(NotImplementedError, match="cannot be imported"):
        convert_hf_llama_to_neox.convert_model(
            {}, SimpleNamespace(hidden_act="xielu"), 1
        )
    # the GPT-NeoX importer refuses a NeoX config with xielu before building anything
    config_path = tmp_path / "xielu.yml"
    config_path.write_text(yaml.safe_dump(config))
    script = os.path.join("tools", "ckpts", "convert_hf_to_sequential.py")
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [script, "--config", str(config_path), "--output-dir", str(tmp_path / "out")],
    )
    with pytest.raises(NotImplementedError, match="cannot be imported"):
        runpy.run_path(script, run_name="__main__")
