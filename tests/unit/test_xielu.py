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
import socket
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F

from megatron import mpu
from megatron.model import activations
from megatron.model.activations import XIELU, fused_xielu, get_activation, xielu
from megatron.model.transformer import ParallelMLP
from megatron.model.utils import get_params_for_weight_decay_optimization
from megatron.neox_arguments import NeoXArgs

try:
    from transformers.activations import XIELUActivation
except ImportError:  # transformers before 4.56
    XIELUActivation = None

pytestmark = pytest.mark.cpu

requires_hf_xielu = pytest.mark.skipif(
    XIELUActivation is None,
    reason="this version of transformers has no XIELUActivation (added in 4.56)",
)

DTYPES = [torch.float32, torch.float64, torch.bfloat16, torch.float16]


def hf_xielu(x, alpha_p, alpha_n, beta, eps):
    """The Python path of Hugging Face's XIELUActivation, whose beta and eps are
    buffers in the model's dtype."""
    beta = torch.tensor(beta, dtype=x.dtype)
    eps = torch.tensor(eps, dtype=x.dtype)
    alpha_p = F.softplus(alpha_p)
    alpha_n = beta + F.softplus(alpha_n)
    return torch.where(
        x > 0,
        alpha_p * x * x + beta * x,
        (torch.expm1(torch.min(x, eps)) - x) * alpha_n + beta * x,
    )


def _inputs(dtype):
    x = torch.randn(6, 5, 32, generator=torch.Generator().manual_seed(0)) * 3
    x = x.to(dtype)
    eps = torch.tensor(-1e-6, dtype=dtype)
    # zero, the kink at eps (where torch.min splits the gradient), tiny values on
    # either side, and a large negative value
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
    return x


def _forward_and_grads(fn, x, alpha_p, alpha_n):
    x = x.clone().requires_grad_(True)
    alpha_p = alpha_p.detach().clone().requires_grad_(True)
    alpha_n = alpha_n.detach().clone().requires_grad_(True)
    y = fn(x, alpha_p, alpha_n)
    grad_output = torch.randn(y.shape, generator=torch.Generator().manual_seed(1))
    y.backward(grad_output.to(y.dtype))
    return y, x.grad, alpha_p.grad, alpha_n.grad


def _assert_equal(actual, expected):
    for a, e in zip(actual, expected):
        assert a.dtype == e.dtype
        torch.testing.assert_close(a, e, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_xielu_matches_hugging_face_math_exactly(dtype):
    module = XIELU(alpha_p_init=1.3, alpha_n_init=0.9, beta=0.5, eps=-1e-6, dtype=dtype)
    x = _inputs(dtype).requires_grad_(True)
    y = module(x)
    grad_output = torch.randn(y.shape, generator=torch.Generator().manual_seed(1))
    y.backward(grad_output.to(dtype))

    expected = _forward_and_grads(
        lambda x, p, n: hf_xielu(x, p, n, 0.5, -1e-6),
        _inputs(dtype),
        module.alpha_p,
        module.alpha_n,
    )
    _assert_equal((y, x.grad, module.alpha_p.grad, module.alpha_n.grad), expected)


@requires_hf_xielu
@pytest.mark.parametrize("dtype", DTYPES)
def test_xielu_matches_hugging_face_module_exactly(dtype):
    hf = XIELUActivation(alpha_p_init=1.3, alpha_n_init=0.9, beta=0.5, dtype=dtype)
    ours = XIELU(alpha_p_init=1.3, alpha_n_init=0.9, beta=0.5, dtype=dtype)
    # HF computes the inverse softplus in `dtype`, we compute it in float64
    torch.testing.assert_close(ours.alpha_p, hf.alpha_p, rtol=1e-2, atol=1e-6)
    torch.testing.assert_close(ours.alpha_n, hf.alpha_n, rtol=1e-2, atol=1e-6)
    with torch.no_grad():
        ours.alpha_p.copy_(hf.alpha_p)
        ours.alpha_n.copy_(hf.alpha_n)

    results = []
    for module in (ours, hf):
        x = _inputs(dtype).requires_grad_(True)
        y = module(x)
        grad_output = torch.randn(y.shape, generator=torch.Generator().manual_seed(1))
        y.backward(grad_output.to(dtype))
        results.append((y, x.grad, module.alpha_p.grad, module.alpha_n.grad))
    _assert_equal(*results)


@pytest.mark.parametrize(
    ("alpha_p_init", "alpha_n_init", "beta"), [(0.8, 0.8, 0.5), (2.5, 0.6, 0.25)]
)
def test_xielu_initial_values(alpha_p_init, alpha_n_init, beta):
    module = XIELU(alpha_p_init=alpha_p_init, alpha_n_init=alpha_n_init, beta=beta)
    for parameter in (module.alpha_p, module.alpha_n):
        assert parameter.shape == (1,)
        assert parameter.dtype == torch.float32
    torch.testing.assert_close(F.softplus(module.alpha_p), torch.tensor([alpha_p_init]))
    torch.testing.assert_close(
        beta + F.softplus(module.alpha_n), torch.tensor([alpha_n_init])
    )
    assert XIELU(dtype=torch.bfloat16).alpha_p.dtype == torch.bfloat16


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (dict(alpha_p_init=0.0), "alpha_p_init > 0"),
        (dict(alpha_n_init=0.5, beta=0.5), "alpha_n_init > beta"),
    ],
)
def test_xielu_rejects_initial_values_without_inverse_softplus(kwargs, message):
    with pytest.raises(ValueError, match=message):
        XIELU(**kwargs)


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


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (dict(xielu_alpha_p_init=0.0), "`xielu_alpha_p_init` must be positive"),
        (
            dict(xielu_alpha_n_init=0.4),
            "`xielu_alpha_n_init` must be greater than `xielu_beta`",
        ),
        (dict(moe_num_experts=2), "only supported in dense MLPs"),
        (dict(te_layernorm_mlp=True), "te_layernorm_mlp"),
    ],
)
def test_xielu_arguments_are_validated(overrides, message):
    with pytest.raises(ValueError, match=message):
        _neox_args(**overrides)


def test_xielu_argument_checks_only_apply_to_xielu():
    _neox_args(activation="gelu", xielu_alpha_p_init=0.0, moe_num_experts=2)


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


def test_each_mlp_owns_an_ungated_xielu(monkeypatch):
    first, args = _make_mlp(monkeypatch)
    second, _ = _make_mlp(monkeypatch)
    assert isinstance(first.activation_func, XIELU)
    assert not first.is_gated
    assert first.activation_func.alpha_p is not second.activation_func.alpha_p
    assert {"activation_func.alpha_p", "activation_func.alpha_n"} <= set(
        first.state_dict()
    )
    assert (first.activation_func.beta, first.activation_func.eps) == (0.4, -1e-5)
    torch.testing.assert_close(
        F.softplus(first.activation_func.alpha_p), torch.tensor([1.1])
    )
    torch.testing.assert_close(
        0.4 + F.softplus(first.activation_func.alpha_n), torch.tensor([0.7])
    )

    # up_proj -> xIELU -> down_proj, at the full width
    assert first.linear1.weight.shape == (16, 8)
    with torch.no_grad():
        first.activation_func.alpha_p.fill_(0.3)
        first.activation_func.alpha_n.fill_(-0.2)
    x = torch.randn(4, 2, 8)
    output, _ = first(x)
    up, up_bias = first.linear1(x)
    expected, _ = first.linear2(
        hf_xielu(
            up + up_bias,
            first.activation_func.alpha_p,
            first.activation_func.alpha_n,
            0.4,
            -1e-5,
        )
    )
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize(
    ("exclude", "decayed"),
    [
        (None, False),  # the default, ["norms", "biases", "activations"]
        (["norms", "biases"], True),
        (["activations"], False),
        (["non_matrix"], False),
        ([], True),
    ],
)
def test_xielu_weight_decay(monkeypatch, exclude, decayed):
    mlp, args = _make_mlp(monkeypatch, weight_decay_exclude=exclude)
    decay, no_decay = get_params_for_weight_decay_optimization(mlp, args)
    group = decay if decayed else no_decay
    scalars = [mlp.activation_func.alpha_p, mlp.activation_func.alpha_n]
    assert all(any(p is s for p in group["params"]) for s in scalars)


def test_xielu_all_reduces_both_gradients_in_one_collective(monkeypatch):
    calls = []

    class FakeCopyToModelParallelRegion(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor):
            calls.append(tensor.shape)
            return tensor

        @staticmethod
        def backward(ctx, grad):
            # what an all-reduce over two ranks holding the same grads gives
            return 2 * grad

    monkeypatch.setattr(
        mpu, "copy_to_model_parallel_region", FakeCopyToModelParallelRegion.apply
    )
    module = XIELU(all_reduce_grads=True)
    reference = XIELU()
    x = _inputs(torch.float32)
    module(x).sum().backward()
    reference(x).sum().backward()
    assert calls == [(2,)]
    torch.testing.assert_close(module.alpha_p.grad, 2 * reference.alpha_p.grad)
    torch.testing.assert_close(module.alpha_n.grad, 2 * reference.alpha_n.grad)


def test_get_activation_all_reduces_only_under_tensor_parallelism(monkeypatch):
    args = _neox_args()
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 1)
    assert not get_activation(args)[0].all_reduce_grads
    monkeypatch.setattr(mpu.initialize, "_MPU_WORLD_SIZE", 2)
    assert get_activation(args)[0].all_reduce_grads


# The fused CUDA kernel (`xielu_fusion`), from https://github.com/nickjbrowning/XIELU.


class FakeKernel:
    """Stands in for torch.classes.xielu.XIELU on CPU: records what it is given and
    computes with the PyTorch implementation."""

    def __init__(self):
        self.calls = []

    def forward(self, x, alpha_p, alpha_n, beta, eps, with_vector_loads):
        self.calls.append(
            dict(
                shape=tuple(x.shape),
                contiguous=x.is_contiguous(),
                aligned=x.data_ptr() % 16 == 0,
                dtypes={x.dtype, alpha_p.dtype, alpha_n.dtype},
                alpha_shapes={tuple(alpha_p.shape), tuple(alpha_n.shape)},
                beta=beta,
                eps=eps,
                with_vector_loads=with_vector_loads,
            )
        )
        return xielu(x, alpha_p, alpha_n, beta, eps)


@pytest.fixture
def fake_kernel(monkeypatch):
    kernel = FakeKernel()
    monkeypatch.setattr(activations, "_xielu_kernel", kernel)
    return kernel


def test_xielu_fusion_requires_xielu():
    with pytest.raises(ValueError, match="`xielu_fusion: true` requires"):
        _neox_args(activation="gelu", xielu_fusion=True)


def test_missing_kernel_fails_when_the_model_is_built(monkeypatch):
    monkeypatch.setattr(activations, "_xielu_kernel", None)
    monkeypatch.setitem(sys.modules, "xielu", None)  # makes the import fail
    monkeypatch.setitem(sys.modules, "xielu.ops", None)
    with pytest.raises(ImportError, match="requirements-xielu.txt"):
        _make_mlp(monkeypatch, xielu_fusion=True)


def test_xielu_fusion_builds_mlps_that_use_the_kernel(monkeypatch, fake_kernel):
    mlp, _ = _make_mlp(monkeypatch, xielu_fusion=True)
    assert mlp.activation_func.fused
    assert not _make_mlp(monkeypatch)[0].activation_func.fused
    # the kernel only runs on CUDA, so a CPU input takes the PyTorch path
    mlp(torch.randn(4, 2, 8))
    assert fake_kernel.calls == []


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_xielu_hands_the_kernel_what_it_needs(fake_kernel, dtype):
    # 4-D and not contiguous, with float32 parameters
    x = _inputs(dtype).reshape(3, 2, 5, 32).transpose(1, 2).requires_grad_(True)
    module = XIELU(alpha_p_init=1.3, alpha_n_init=0.9)
    output = fused_xielu(x, module.alpha_p, module.alpha_n, 0.5, -1e-6)

    (call,) = fake_kernel.calls
    assert call == dict(
        shape=(30, 1, 32),
        contiguous=True,
        aligned=True,
        dtypes={dtype},
        alpha_shapes={(1,)},
        beta=0.5,
        eps=-1e-6,
        with_vector_loads=True,
    )
    assert output.shape == x.shape
    grad_output = torch.randn(x.shape, generator=torch.Generator().manual_seed(1))
    output.backward(grad_output.to(dtype))

    expected = _forward_and_grads(
        lambda x, p, n: hf_xielu(x, p.to(dtype), n.to(dtype), 0.5, -1e-6),
        x.detach(),
        module.alpha_p,
        module.alpha_n,
    )
    _assert_equal((output, x.grad), expected[:2])
    # summed over a different memory layout, so only equal to within rounding
    torch.testing.assert_close(module.alpha_p.grad, expected[2])
    torch.testing.assert_close(module.alpha_n.grad, expected[3])


def test_fused_xielu_realigns_inputs_for_vector_loads(fake_kernel):
    storage = torch.randn(1 + 4 * 32)
    x = storage[1:].view(4, 1, 32)  # contiguous, but 4 bytes past an aligned address
    assert x.data_ptr() % 16
    parameter = torch.zeros(1)
    fused_xielu(x, parameter, parameter, 0.5, -1e-6)
    assert fake_kernel.calls[0]["aligned"]


def test_fused_xielu_rejects_inputs_the_kernel_cannot_take(fake_kernel, monkeypatch):
    parameter = torch.zeros(1)
    with pytest.raises(ValueError, match="multiple of 8, but it is 12"):
        fused_xielu(torch.randn(2, 3, 12), parameter, parameter, 0.5, -1e-6)
    monkeypatch.setattr(activations, "XIELU_KERNEL_MAX_ELEMENTS", 63)
    with pytest.raises(ValueError, match="32-bit"):
        fused_xielu(torch.randn(2, 4, 8), parameter, parameter, 0.5, -1e-6)
    assert fake_kernel.calls == []


def _real_kernel_available():
    if not torch.cuda.is_available():
        return False
    try:
        activations.xielu_kernel()
    except ImportError:
        return False
    return True


@pytest.mark.skipif(
    not _real_kernel_available(),
    reason="needs a GPU and the xIELU kernel from requirements/requirements-xielu.txt",
)
@pytest.mark.parametrize(
    ("dtype", "tolerance"),
    [(torch.float32, 1e-4), (torch.bfloat16, 3e-2), (torch.float16, 1e-2)],
)
def test_kernel_matches_pytorch_on_gpu(dtype, tolerance):
    torch.manual_seed(0)
    x = torch.randn(16, 4, 256, device="cuda") * 3
    # the kernel's gradient differs between eps and 0, where it ignores the min
    x = torch.where(x.abs() < 1e-3, torch.full_like(x, 0.5), x).to(dtype)
    grad_output = (torch.randn(x.shape, device="cuda") * 0.01).to(dtype)
    results = []
    for fused in (True, False):
        module = XIELU(alpha_p_init=1.3, alpha_n_init=0.9, dtype=dtype, fused=fused)
        module.cuda()
        x_in = x.clone().requires_grad_(True)
        y = module(x_in)
        y.backward(grad_output)
        results.append((y, x_in.grad, module.alpha_p.grad, module.alpha_n.grad))
    for actual, expected in zip(*results):
        assert actual.dtype == expected.dtype
        torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


# A whole model on CPU, in processes of their own: TP=2 against TP=1, and checkpoints.

NUM_LAYERS = 2
SEQ_LENGTH = 8


def _model_config(model_parallel_size, pipe_parallel_size=0, save=None):
    from tests.common import BASE_CONFIG

    config = deepcopy(BASE_CONFIG)
    config.update(
        global_num_gpus=model_parallel_size,
        model_parallel_size=model_parallel_size,
        pipe_parallel_size=pipe_parallel_size,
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


def _batch():
    tokens = torch.randint(
        0, 256, (2, SEQ_LENGTH + 1), generator=torch.Generator().manual_seed(2)
    )
    position_ids = torch.arange(SEQ_LENGTH).expand(2, -1)
    attention_mask = torch.ones(1, 1, SEQ_LENGTH, SEQ_LENGTH).tril() < 0.5
    return (tokens[:, :-1], position_ids, attention_mask), tokens[:, 1:]


def _engine(model_parallel_size, pipe_parallel_size=0, save=None):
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
    if not mpu.model_parallel_is_initialized():
        topology = PipeModelDataParallelTopology(
            num_pp=1, num_mp=model_parallel_size, num_dp=1
        )
        mpu.initialize_model_parallel(model_parallel_size, topology=topology)
        checkpointing.mpu = mpu
        mpu.model_parallel_cuda_manual_seed(1234)
    args = NeoXArgs.from_dict(
        _model_config(model_parallel_size, pipe_parallel_size, save)
    )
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
        mpu=mpu if not args.is_pipe_parallel else None,
    )
    return engine, optimizer, lr_scheduler, args


def _xielu_modules(module):
    return [m for m in module.modules() if isinstance(m, XIELU)]


def _set_distinct_scalars(module):
    with torch.no_grad():
        for i, xielu in enumerate(_xielu_modules(module)):
            xielu.alpha_p.fill_(0.3 + 0.2 * i)
            xielu.alpha_n.fill_(-0.4 + 0.3 * i)


def _train_step(engine):
    """Forward, backward and an optimizer step with gradient clipping. Returns the
    loss, the full logits, the xIELU gradients and the norm of this rank's
    gradients, all from before the step."""
    inputs, labels = _batch()
    logits = engine.module(inputs)
    loss = mpu.vocab_parallel_cross_entropy(logits.float().contiguous(), labels)
    loss = loss.mean()
    engine.backward(loss)
    grads = [
        (xielu.alpha_p.grad.clone(), xielu.alpha_n.grad.clone())
        for xielu in _xielu_modules(engine.module)
    ]
    grad_norm = torch.stack([p.grad.norm() for p in engine.module.parameters()])
    engine.step()
    full_logits = mpu.gather_from_model_parallel_region(logits).detach()
    return loss.detach(), full_logits, grads, grad_norm.norm()


def _shard(full, parameter):
    if not getattr(parameter, "model_parallel", False):
        return full
    rank, world_size = (
        mpu.get_model_parallel_rank(),
        mpu.get_model_parallel_world_size(),
    )
    return full.chunk(world_size, dim=parameter.partition_dim)[rank]


def _assert_matches_sharded(module, full_state):
    for name, parameter in module.named_parameters():
        torch.testing.assert_close(
            parameter.detach(), _shard(full_state[name], parameter), msg=name
        )


def _finish():
    # leave together, so no rank exits while another still talks to it
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


def _set_env(rank, world_size, port):
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world_size),
    )


def _tp_reference_worker(rank, world_size, port, path):
    _set_env(rank, world_size, port)
    engine, _, _, args = _engine(model_parallel_size=1)
    _set_distinct_scalars(engine.module)
    initial = {k: v.clone() for k, v in engine.module.state_dict().items()}
    loss, logits, grads, grad_norm = _train_step(engine)
    # so that the step clips, and the TP=2 step only matches if the replicated
    # scalars count once in the norm of the gradients
    assert grad_norm > args.gradient_clipping
    torch.save(
        dict(
            initial=initial,
            loss=loss,
            logits=logits,
            grads=grads,
            final={k: v.clone() for k, v in engine.module.state_dict().items()},
        ),
        path,
    )
    _finish()


def _tp_worker(rank, world_size, port, path):
    _set_env(rank, world_size, port)
    reference = torch.load(path)
    engine, _, _, _ = _engine(model_parallel_size=world_size)
    with torch.no_grad():
        for name, parameter in engine.module.named_parameters():
            parameter.copy_(_shard(reference["initial"][name], parameter))
    loss, logits, grads, _ = _train_step(engine)

    torch.testing.assert_close(loss, reference["loss"])
    torch.testing.assert_close(logits, reference["logits"])
    # every rank has the full gradient of the scalars, not just its shard's part
    assert len(grads) == NUM_LAYERS
    for (alpha_p, alpha_n), (expected_p, expected_n) in zip(grads, reference["grads"]):
        assert expected_p.abs().item() > 1e-4 and expected_n.abs().item() > 1e-4
        torch.testing.assert_close(alpha_p, expected_p)
        torch.testing.assert_close(alpha_n, expected_n)
    # and after the clipped optimizer step every parameter matches TP=1
    _assert_matches_sharded(engine.module, reference["final"])
    _finish()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _spawn(worker, world_size, *args):
    mp.spawn(worker, args=(world_size, _free_port(), *args), nprocs=world_size)


def test_model_parallel_2_matches_1_in_outputs_and_xielu_grads(tmp_path):
    reference = tmp_path / "reference.pt"
    _spawn(_tp_reference_worker, 1, str(reference))
    _spawn(_tp_worker, 2, str(reference))


def _checkpoint_worker(rank, world_size, port, pipe_parallel_size, save):
    from megatron.checkpointing import load_checkpoint, save_checkpoint

    _set_env(rank, world_size, port)
    engine, optimizer, lr_scheduler, args = _engine(
        world_size, pipe_parallel_size, save
    )
    _set_distinct_scalars(engine.module)
    saved = [
        (xielu.alpha_p.clone(), xielu.alpha_n.clone())
        for xielu in _xielu_modules(engine.module)
    ]
    assert len(saved) == NUM_LAYERS
    save_checkpoint(args, 5, engine, optimizer, lr_scheduler)

    with torch.no_grad():
        for parameter in engine.module.parameters():
            parameter.zero_()
    assert load_checkpoint(args, engine, optimizer, lr_scheduler) == 5
    for xielu, (alpha_p, alpha_n) in zip(_xielu_modules(engine.module), saved):
        torch.testing.assert_close(xielu.alpha_p, alpha_p, rtol=0, atol=0)
        torch.testing.assert_close(xielu.alpha_n, alpha_n, rtol=0, atol=0)

    if pipe_parallel_size == 0:
        # for the HF export tests below
        inputs, _ = _batch()
        with torch.no_grad():
            logits = mpu.gather_from_model_parallel_region(engine.module(inputs))
        if rank == 0:
            torch.save(logits, os.path.join(save, "logits.pt"))
    _finish()


@pytest.mark.parametrize("pipe_parallel_size", [0, 1])
def test_checkpoints_save_and_reload_xielu_scalars(tmp_path, pipe_parallel_size):
    save = str(tmp_path / "checkpoints")
    _spawn(_checkpoint_worker, 2, pipe_parallel_size, save)

    # where the HF converters look for them
    names = ["mlp.activation_func.alpha_p", "mlp.activation_func.alpha_n"]
    checkpoint = os.path.join(save, "global_step5")
    if pipe_parallel_size == 0:
        state = torch.load(
            os.path.join(checkpoint, "mp_rank_01_model_states.pt"), weights_only=False
        )["module"]
        keys = [
            f"sequential.{i + 2}.{name}" for i in range(NUM_LAYERS) for name in names
        ]
    else:
        # the second transformer layer; layer 0 is the embedding
        state = torch.load(
            os.path.join(checkpoint, "layer_03-model_01-model_states.pt")
        )
        keys = names
    assert set(keys) <= set(state), sorted(state)


def _xielu_hf_export(tmp_path):
    from tools.ckpts import convert_neox_to_hf

    save = str(tmp_path / "checkpoints")
    _spawn(_checkpoint_worker, 2, 0, save)
    config = _model_config(model_parallel_size=2, save=save)
    hf_model = convert_neox_to_hf.convert(
        os.path.join(save, "global_step5"),
        config,
        str(tmp_path / "hf"),
        sequential=True,
        precision="fp32",
    )
    return hf_model, save


@requires_hf_xielu
def test_export_to_hugging_face_maps_xielu_scalars_and_matches_logits(tmp_path):
    from transformers import GPTNeoXForCausalLM

    hf_model, save = _xielu_hf_export(tmp_path)
    assert hf_model.config.hidden_act == "xielu"
    neox_state = torch.load(
        os.path.join(save, "global_step5", "mp_rank_00_model_states.pt"),
        weights_only=False,
    )["module"]
    hf_state = hf_model.state_dict()
    for i in range(NUM_LAYERS):
        for name in ("alpha_p", "alpha_n"):
            torch.testing.assert_close(
                hf_state[f"gpt_neox.layers.{i}.mlp.act.{name}"],
                neox_state[f"sequential.{i + 2}.mlp.activation_func.{name}"],
                rtol=0,
                atol=0,
            )
        assert hf_state[f"gpt_neox.layers.{i}.mlp.act.beta"].item() == 0.5
        torch.testing.assert_close(
            hf_state[f"gpt_neox.layers.{i}.mlp.act.eps"], torch.tensor(-1e-6)
        )

    hf_model.save_pretrained(tmp_path / "hf")
    loaded, info = GPTNeoXForCausalLM.from_pretrained(
        tmp_path / "hf", output_loading_info=True, torch_dtype=torch.float32
    )
    assert not any(info.values()), info

    inputs, _ = _batch()
    with torch.no_grad():
        hf_logits = hf_model(input_ids=inputs[0]).logits
    neox_logits = torch.load(os.path.join(save, "logits.pt"))
    torch.testing.assert_close(hf_logits, neox_logits, rtol=1e-4, atol=1e-5)


@requires_hf_xielu
def test_import_from_hugging_face_maps_xielu_scalars(tmp_path):
    from tools.ckpts.convert_hf_to_sequential import (
        check_xielu,
        convert_hf_to_sequential,
        shard_sequential_mp,
    )

    hf_model, save = _xielu_hf_export(tmp_path)
    neox_state = torch.load(
        os.path.join(save, "global_step5", "mp_rank_00_model_states.pt"),
        weights_only=False,
    )["module"]

    sequential = {}
    convert_hf_to_sequential(hf_model, sequential)
    xielu_keys = sorted(k for k in sequential if ".mlp.activation_func." in k)
    assert xielu_keys == sorted(k for k in neox_state if ".mlp.activation_func." in k)
    assert not any(k.endswith((".beta", ".eps")) for k in sequential)
    for key in xielu_keys:
        torch.testing.assert_close(sequential[key], neox_state[key], rtol=0, atol=0)
    # replicated on every TP rank, not split
    ranks = shard_sequential_mp(2, {k: sequential[k] for k in xielu_keys})
    for key in xielu_keys:
        assert torch.equal(ranks[0][key], sequential[key])
        assert torch.equal(ranks[1][key], sequential[key])

    check_xielu(
        hf_model, SimpleNamespace(activation="xielu", xielu_beta=0.5, xielu_eps=-1e-6)
    )
    with pytest.raises(ValueError, match="xielu_beta=0.25"):
        check_xielu(
            hf_model,
            SimpleNamespace(activation="xielu", xielu_beta=0.25, xielu_eps=-1e-6),
        )
    with pytest.raises(ValueError, match="activation: gelu"):
        check_xielu(hf_model, SimpleNamespace(activation="gelu"))


@pytest.mark.parametrize("architecture", ["llama", "mistral"])
def test_export_of_xielu_to_gated_hf_architectures_is_refused(architecture):
    from tools.ckpts import convert_neox_to_hf

    config = _model_config(model_parallel_size=1)
    config.update(norm="rmsnorm", use_bias_in_attn_linear="none")
    with pytest.raises(NotImplementedError, match="not gated"):
        convert_neox_to_hf.create_config(config, architecture=architecture)


def test_export_of_xielu_needs_a_transformers_with_xielu(monkeypatch):
    from transformers.activations import ACT2CLS
    from tools.ckpts import convert_neox_to_hf

    monkeypatch.delitem(ACT2CLS, "xielu", raising=False)
    with pytest.raises(ImportError, match="4.56 or later"):
        convert_neox_to_hf.create_config(_model_config(model_parallel_size=1))
