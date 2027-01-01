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
        lambda **kwargs: autocast_calls.append(kwargs),
    )
    neox_args = SimpleNamespace(
        te_fp8_format=te_fp8_format,
        te_fp8_wgrad=False,
        te_fp8_margin=1,
        te_fp8_amax_compute_algo="most_recent",
        te_fp8_amax_history_len=4,
        te_fp8_mha=True,
    )

    recipe = neox_te.TEDelayedScaling(neox_args=neox_args)
    recipe.get_context()

    # In TE 1.x the recipe constructor replaced the instance __dict__, so
    # get_context() raised AttributeError for tp_group.
    assert autocast_calls == [dict(enabled=True, fp8_recipe=recipe, fp8_group=tp_group)]
    Format = neox_te.te.common.recipe.Format
    assert recipe.fp8_format == getattr(Format, te_fp8_format.upper())
    assert recipe.amax_history_len == 4
