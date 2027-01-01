# Copyright (c) 2026, EleutherAI
# Licensed under the Apache License, Version 2.0 (the "License").
# See the LICENSE file for details.

import pytest
import torch

from megatron.model.norms import RMSNorm


@pytest.mark.cpu
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("p", [-1.0, 0.0, 0.01, 0.25, 0.5, 1.0])
def test_rms_norm_preserves_full_input_and_dtype(dtype, bias, p):
    norm = RMSNorm(4, p=p, eps=1e-6, bias=bias).to(dtype)
    with torch.no_grad():
        norm.scale.copy_(torch.tensor([0.5, 1.0, 1.5, 2.0]))
        if bias:
            norm.offset.copy_(torch.tensor([0.25, -0.5, 0.75, -1.0]))
    x = torch.tensor(
        [[[-2.0, 3.0, 8.0, -9.0], [1.0, -4.0, 6.0, 7.0]]],
        dtype=dtype,
        requires_grad=True,
    )

    result = norm(x)
    assert result.shape == x.shape
    assert result.dtype == dtype

    reference_x = x.detach().clone().requires_grad_()
    reference_scale = norm.scale.detach().clone().requires_grad_()
    values = reference_x.float()
    count = int(values.shape[-1] * p) if 0.0 < p < 1.0 else 0
    sample = values[..., :count] if count else values
    expected = values * (sample.square().mean(-1, keepdim=True) + norm.eps).rsqrt()
    expected = reference_scale * expected
    if bias:
        reference_offset = norm.offset.detach().clone().requires_grad_()
        expected = expected + reference_offset
    expected = expected.to(dtype)
    torch.testing.assert_close(result, expected)

    result.float().square().sum().backward()
    expected.float().square().sum().backward()
    torch.testing.assert_close(x.grad, reference_x.grad)
    torch.testing.assert_close(norm.scale.grad, reference_scale.grad)
    if bias:
        torch.testing.assert_close(norm.offset.grad, reference_offset.grad)
