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

from types import SimpleNamespace

import pytest


def _fp8_neox_args(te_fp8_format):
    return SimpleNamespace(
        te_fp8_format=te_fp8_format,
        te_fp8_wgrad=False,
        te_fp8_margin=1,
        te_fp8_amax_compute_algo="most_recent",
        te_fp8_amax_history_len=4,
        te_fp8_mha=True,
    )


@pytest.mark.parametrize("te_fp8_format", ["hybrid", "e4m3"])
def test_te_delayed_scaling_fp8_context(monkeypatch, te_fp8_format):
    pytest.importorskip("transformer_engine")
    from megatron.model import transformer_engine as neox_te

    tp_group = object()
    monkeypatch.setattr(neox_te, "get_tensor_model_parallel_group", lambda: tp_group)
    autocast_calls = []
    monkeypatch.setattr(
        neox_te.te.pytorch,
        "fp8_autocast",
        lambda **kwargs: autocast_calls.append(kwargs) or "fp8-context",
    )
    neox_args = _fp8_neox_args(te_fp8_format)

    recipe = neox_te.TEDelayedScaling(neox_args=neox_args)

    # This is the call that raised AttributeError for tp_group (#1591).
    assert recipe.get_context() == "fp8-context"
    assert len(autocast_calls) == 1
    assert autocast_calls[0]["enabled"] is True
    assert autocast_calls[0]["fp8_recipe"] is recipe
    assert autocast_calls[0]["fp8_group"] is tp_group

    # The wrapper's own attributes survive the parent recipe constructor...
    assert recipe.neox_args is neox_args
    assert recipe.tp_group is tp_group
    # ...and so do the recipe fields it passed to that constructor.
    Format = neox_te.te.common.recipe.Format
    assert recipe.fp8_format == getattr(Format, te_fp8_format.upper())
    assert recipe.margin == 1
    assert recipe.amax_history_len == 4
    assert recipe.amax_compute_algo == "most_recent"
    assert tuple(recipe.override_linear_precision) == (False, False, True)
    assert recipe.fp8_mha
