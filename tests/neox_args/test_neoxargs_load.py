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

"""
load all confings in neox/configs in order to perform validations implemented in NeoXArgs
"""
import pytest
import yaml
from ..common import get_configs_with_path


def run_neox_args_load_test(yaml_files):
    from megatron.neox_arguments import NeoXArgs

    yaml_list = get_configs_with_path(yaml_files)
    args_loaded = NeoXArgs.from_ymls(yaml_list)
    assert isinstance(args_loaded, NeoXArgs)

    # initialize an empty config dictionary to be filled by yamls
    config = dict()

    # iterate of all to be loaded yaml files
    for conf_file_name in yaml_list:

        # load file
        with open(conf_file_name) as conf_file:
            conf = yaml.load(conf_file, Loader=yaml.FullLoader)

        # check for key duplicates and load values
        for conf_key, conf_value in conf.items():
            if conf_key in config:
                raise ValueError(
                    f"Conf file {conf_file_name} has the following duplicate keys with previously loaded file: {conf_key}"
                )

            conf_key_converted = conf_key.replace(
                "-", "_"
            )  # TODO remove replace and update configuration files?
            config[conf_key_converted] = conf_value

    # validate that neox args has the same value as specified in the config (if specified in the config)
    for k, v in config.items():
        neox_args_value = getattr(args_loaded, k)
        assert v == neox_args_value, (
            "loaded neox args value "
            + str(k)
            + " == "
            + str(neox_args_value)
            + " different from config file "
            + str(v)
        )


@pytest.mark.cpu
def test_gpt_j_z_loss_config(tmp_path):
    from megatron.neox_arguments import NeoXArgs

    configs = get_configs_with_path(
        ["125M.yml", "local_setup.yml", "cpu_mock_config.yml"]
    )
    default = NeoXArgs.from_ymls(configs, overwrite_values={"log_dir": None})
    assert default.gpt_j_z_loss is False

    override = tmp_path / "gpt_j_z_loss.yml"
    override.write_text("gpt_j_z_loss: true\nz_loss: 0.0001\n")
    args = NeoXArgs.from_ymls(
        configs + [str(override)], overwrite_values={"log_dir": None}
    )
    assert args.gpt_j_z_loss is True
    assert args.z_loss == 1e-4


@pytest.mark.cpu
def test_gradient_clipping_is_passed_to_deepspeed():
    """An explicitly configured value must not be dropped as a NeoX default."""
    from megatron.neox_arguments import NeoXArgs

    args_loaded = NeoXArgs.from_ymls(
        get_configs_with_path(["125M.yml", "local_setup.yml", "cpu_mock_config.yml"])
    )

    assert args_loaded.gradient_clipping == 1.0
    assert args_loaded.deepspeed_config["gradient_clipping"] == 1.0


@pytest.mark.cpu
@pytest.mark.parametrize(
    "name,value",
    [
        ("maximum_tokens", -1),
        ("temperature", -0.1),
        ("temperature", float("nan")),
        ("top_k", -1),
        ("top_p", 1.01),
    ],
)
def test_config_rejects_invalid_sampling_before_model_setup(name, value):
    from megatron.neox_arguments import NeoXArgs

    with pytest.raises(ValueError, match=name):
        NeoXArgs.from_ymls(
            get_configs_with_path(
                ["125M.yml", "local_setup.yml", "cpu_mock_config.yml"]
            ),
            overwrite_values={"log_dir": None, name: value},
        )


def load_with_rotary_save_freqs_buffer(tmp_path, yaml_value):
    from megatron.neox_arguments import NeoXArgs

    override = tmp_path / "rotary_save_freqs_buffer.yml"
    override.write_text(f"rotary_save_freqs_buffer: {yaml_value}\n")
    return NeoXArgs.from_ymls(
        get_configs_with_path(["125M.yml", "local_setup.yml", "cpu_mock_config.yml"])
        + [str(override)],
        overwrite_values={"log_dir": None},
    )


@pytest.mark.cpu
@pytest.mark.parametrize("yaml_value,expected", [("false", False), ("true", True)])
def test_yaml_bool_loads_for_bool_field(tmp_path, yaml_value, expected):
    args = load_with_rotary_save_freqs_buffer(tmp_path, yaml_value)
    assert args.rotary_save_freqs_buffer is expected


@pytest.mark.cpu
@pytest.mark.parametrize("yaml_value", ['"false"', "1"])
def test_non_bool_for_bool_field_reports_field_and_type(tmp_path, caplog, yaml_value):
    """Regression test for #1592: this used to raise an AttributeError."""
    with pytest.raises(ValueError, match="types cannot be validated"):
        load_with_rotary_save_freqs_buffer(tmp_path, yaml_value)

    assert "rotary_save_freqs_buffer" in caplog.text
    assert "instead of '<class 'bool'>'" in caplog.text


@pytest.mark.cpu
def test_clip_grad_with_gradient_clipping_raises():
    from megatron.neox_arguments import NeoXArgs

    with pytest.raises(ValueError, match="sets both 'clip_grad: 0.5'"):
        NeoXArgs.from_ymls(
            get_configs_with_path(
                ["125M.yml", "local_setup.yml", "cpu_mock_config.yml"]
            ),
            overwrite_values={"clip_grad": 0.5},
        )


MOE_CONFIGS = ["125M-dmoe.yml", "local_setup.yml", "cpu_mock_config.yml"]


@pytest.mark.cpu
@pytest.mark.parametrize(
    "moe_layer_indices, expected", [(None, [0, 2, 4, 6, 8, 10]), ([1, 5], [1, 5])]
)
def test_moe_layer_indices_override_expert_interval(moe_layer_indices, expected):
    from megatron.model.transformer import is_moe_layer
    from megatron.neox_arguments import NeoXArgs

    args_loaded = NeoXArgs.from_ymls(
        get_configs_with_path(MOE_CONFIGS),
        overwrite_values={
            "moe_expert_interval": 2,
            "moe_layer_indices": moe_layer_indices,
        },
    )

    layers = range(args_loaded.num_layers)
    assert [i for i in layers if is_moe_layer(args_loaded, i)] == expected


@pytest.mark.cpu
@pytest.mark.parametrize(
    "overwrite_values",
    [
        {"moe_layer_indices": []},
        {"moe_layer_indices": [12]},
        {"moe_layer_indices": [1, 1]},
        {
            "moe_layer_indices": [11],
            "attention_config": [[["global"], 11], [["rwkv"], 1]],
        },
    ],
)
def test_invalid_moe_layer_indices_raise(overwrite_values):
    from megatron.neox_arguments import NeoXArgs

    with pytest.raises(ValueError, match="moe_layer_indices must list distinct"):
        NeoXArgs.from_ymls(
            get_configs_with_path(MOE_CONFIGS), overwrite_values=overwrite_values
        )


@pytest.mark.cpu
def test_strip_deprecated_config_keys(monkeypatch):
    from megatron.neox_arguments import NeoXArgs, arguments

    strip = NeoXArgs._strip_deprecated_config_keys
    assert strip({"clip_grad": 0.5}) == {"gradient_clipping": 0.5}

    monkeypatch.setitem(arguments.DEPRECATED_ARGS, "removed_option", None)
    with pytest.raises(ValueError, match="'removed_option' has been removed"):
        strip({"removed_option": 1})
    with pytest.raises(ValueError, match="'sparse_attention' has been removed"):
        strip({"sparse_attention": {"block": 32}})
    with pytest.raises(ValueError, match="'short_seq_prob' has been removed"):
        strip({"short_seq_prob": 0.1})


@pytest.mark.cpu
def test_gradient_clipping_default_matches_deepspeed():
    from deepspeed.runtime.constants import GRADIENT_CLIPPING_DEFAULT
    from megatron.neox_arguments.deepspeed_args import NeoXArgsDeepspeedConfig

    assert NeoXArgsDeepspeedConfig().gradient_clipping == GRADIENT_CLIPPING_DEFAULT


@pytest.mark.cpu
def test_neoxargs_load_arguments_125M_local_setup():
    """
    verify 125M.yml can be loaded without raising validation errors
    """
    run_neox_args_load_test(["125M.yml", "local_setup.yml", "cpu_mock_config.yml"])


@pytest.mark.cpu
def test_neoxargs_load_arguments_125M_local_setup_text_generation():
    """
    verify 125M.yml can be loaded together with text generation without raising validation errors
    """
    run_neox_args_load_test(
        ["125M.yml", "local_setup.yml", "text_generation.yml", "cpu_mock_config.yml"]
    )


@pytest.mark.cpu
def test_neoxargs_load_arguments_350M_local_setup():
    """
    verify 350M.yml can be loaded without raising validation errors
    """
    run_neox_args_load_test(["350M.yml", "local_setup.yml", "cpu_mock_config.yml"])


@pytest.mark.cpu
def test_neoxargs_load_arguments_760M_local_setup():
    """
    verify 760M.yml can be loaded without raising validation errors
    """
    run_neox_args_load_test(["760M.yml", "local_setup.yml", "cpu_mock_config.yml"])


@pytest.mark.cpu
def test_neoxargs_load_arguments_2_7B_local_setup():
    """
    verify 2-7B.yml can be loaded without raising validation errors
    """
    run_neox_args_load_test(["2-7B.yml", "local_setup.yml", "cpu_mock_config.yml"])


@pytest.mark.cpu
def test_neoxargs_load_arguments_6_7B_local_setup():
    """
    verify 6-7B.yml can be loaded without raising validation errors
    """
    run_neox_args_load_test(["6-7B.yml", "local_setup.yml", "cpu_mock_config.yml"])


@pytest.mark.cpu
def test_neoxargs_load_arguments_13B_local_setup():
    """
    verify 13B.yml can be loaded without raising validation errors
    """
    run_neox_args_load_test(["13B.yml", "local_setup.yml", "cpu_mock_config.yml"])


@pytest.mark.cpu
def test_neoxargs_load_arguments_1_3B_local_setup():
    """
    verify 1-3B.yml can be loaded without raising validation errors
    """
    run_neox_args_load_test(["1-3B.yml", "local_setup.yml", "cpu_mock_config.yml"])


@pytest.mark.cpu
def test_neoxargs_load_arguments_175B_local_setup():
    """
    verify 13B.yml can be loaded without raising validation errors
    """
    run_neox_args_load_test(["175B.yml", "local_setup.yml", "cpu_mock_config.yml"])


@pytest.mark.cpu
def test_neoxargs_fail_instantiate_without_required_params():
    """
    verify assertion error if required arguments are not provided
    """

    try:
        run_neox_args_load_test(["local_setup.yml"])
        assert False
    except Exception as e:
        assert True


@pytest.mark.cpu
def test_neoxargs_fail_instantiate_without_any_params():
    """
    verify assertion error if required arguments are not provided
    """
    from megatron.neox_arguments import NeoXArgs

    try:
        args_loaded = NeoXArgs()
        assert False
    except Exception as e:
        assert True
