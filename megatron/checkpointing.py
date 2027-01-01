# Copyright (c) 2025, EleutherAI
# This file is based on code by the authors denoted below and has been modified from its original version.
#
# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

"""Input/output checkpointing."""

import json
import math
import os
import re
import shutil
import time
import random
import numpy as np

try:
    import boto3
except ModuleNotFoundError:
    print(
        "For s3 checkpointing, please install boto3 either using requirements/requirements-s3.txt or https://github.com/boto/boto3"
    )
try:
    import hf_transfer
except ModuleNotFoundError:
    print(
        "For s3 checkpointing, please install hf_transfer either using requirements/requirements-s3.txt or https://github.com/huggingface/hf_transfer"
    )
import torch
from glob import glob

from megatron import mpu
from megatron import print_rank_0
from megatron.model.norms import get_norm
from megatron.utils import natural_sort
from megatron.text_generation_utils import get_batch, forward_model
from pathlib import Path
from pprint import pformat


def _attention_norm_settings(neox_args):
    settings = {}
    for name in ("qk_norm", "v_norm"):
        if not getattr(neox_args, f"use_{name}"):
            settings[name] = None
            continue
        norm = getattr(neox_args, name) or neox_args.norm
        _, epsilon = get_norm(neox_args, norm)
        settings[name] = {
            "norm": norm,
            "epsilon": epsilon,
            "type": getattr(neox_args, f"{name}_type"),
            "across_tp": getattr(neox_args, f"{name}_across_tp"),
        }
        if name == "qk_norm" and norm not in (
            "non_parametric_layernorm",
            "non_parametric_rmsnorm",
        ):
            settings[name]["separate"] = neox_args.qk_norm_separate
    return settings


def check_checkpoint_args(neox_args, checkpoint_args):
    """Ensure fixed arguments for a model are the same for the input
    arguments and the one retrieved from checkpoint."""

    assert isinstance(checkpoint_args, dict), "args stored in checkpoint is a dict"
    for checkpoint_arg_name, checkpoint_arg_value in checkpoint_args.items():
        args_value = getattr(neox_args, checkpoint_arg_name)
        error_message = "{} value from checkpoint ({}) is not equal to the currently set argument value ({}).".format(
            checkpoint_arg_name, checkpoint_arg_value, args_value
        )
        assert checkpoint_arg_value == args_value, error_message


def do_forward_pass(neox_args, model, inference=False):

    # set to eval mode
    model_was_in_train = model.training
    model.eval()

    # get context tokens
    # always forward full batch size
    context_tokens_tensor = (
        torch.arange(neox_args.seq_length + 1)
        .repeat((neox_args.train_micro_batch_size_per_gpu, 1))
        .cuda()
    )

    # forward
    if inference:
        tokens, attention_mask, position_ids = get_batch(
            neox_args, context_tokens_tensor[:, : neox_args.seq_length]
        )
        model_inputs = (
            tokens,
            position_ids,
            attention_mask,
            torch.Tensor(),
        )
        logits, _ = forward_model(neox_args, model, model_inputs)
    elif neox_args.is_pipe_parallel:
        data_iterator = iter([{"text": context_tokens_tensor}])
        _, logits = model.eval_batch(data_iter=data_iterator, return_logits=True)
    else:
        tokens, attention_mask, position_ids = get_batch(
            neox_args, context_tokens_tensor[:, : neox_args.seq_length]
        )
        logits = model((tokens, position_ids, attention_mask))

    # reset to train mode, if model was in training before
    if model_was_in_train:
        model.train()

    if logits is not None:
        logits = logits.detach().cpu()[
            0
        ]  # just return first batch item (they are all equal)

    return logits


def check_forward_pass(neox_args, model, checkpoint_logits, inference):
    # do forward pass with loaded checkpoint
    logits = do_forward_pass(neox_args=neox_args, model=model, inference=inference)

    # check
    if (
        logits is not None and checkpoint_logits is not None
    ):  # this could be the case for non-final pipeline stages
        if not (logits == checkpoint_logits).all().item():
            if mpu.get_data_parallel_rank() == 0:
                print(
                    " > WARNING: validate_checkpoint_forward() forward after load of checkpoint does not yield exactly same result"
                )
            assert (
                torch.isclose(logits, checkpoint_logits).all().item()
            ), "validate_checkpoint_forward() forward after load of checkpoint does not yield a close result"


def ensure_directory_exists(filename):
    """Build filename's path if it does not already exists."""
    dirname = os.path.dirname(filename)
    if not os.path.exists(dirname):
        os.makedirs(dirname)


def get_checkpoint_name(checkpoints_path, iteration, release=False, mp_rank=None):
    """A unified checkpoint name."""
    if release:
        directory = "release"
    else:
        directory = "iter_{:07d}".format(iteration)
    return os.path.join(
        checkpoints_path,
        directory,
        "mp_rank_{:02d}".format(
            mpu.get_model_parallel_rank() if mp_rank is None else mp_rank
        ),
        "model_optim_rng.pt",
    )


def get_checkpoint_tag(iteration: int) -> str:
    return f"global_step{iteration}"


def _same_checkpoint_dir(path_a, path_b) -> bool:
    return (
        path_a is not None
        and path_b is not None
        and os.path.realpath(path_a) == os.path.realpath(path_b)
    )


def _parse_checkpoint_tag_iteration(checkpoint_path):
    """Parse an integer iteration from a ``global_step<N>`` checkpoint path."""
    if not checkpoint_path:
        return None
    match = re.fullmatch(
        r"global_step(\d+)", os.path.basename(os.path.normpath(checkpoint_path))
    )
    return int(match.group(1)) if match else None


def _validate_zero3_module_only_tag(checkpoint_dir, tag):
    """Guard against DeeperSpeed ignoring ``tag`` on ZeRO-3 module-only loads."""
    latest_path = Path(checkpoint_dir) / "latest"
    latest_tag = (
        latest_path.read_text(encoding="utf-8", errors="replace").strip()
        if latest_path.is_file()
        else None
    )
    if latest_tag != tag:
        raise ValueError(
            f"Cannot load ZeRO-3 module-only tag {tag!r} from {checkpoint_dir}: "
            f"'latest' is {latest_tag!r}. Load from a directory whose 'latest' matches {tag!r}."
        )


def delete_old_checkpoints(save_dir, n_to_keep, protected_tags=None):
    if torch.distributed.get_rank() == 0:
        ckpt_dir_regex = r"global_step[\d]*"
        protected = set(protected_tags) if protected_tags else set()
        if save_dir.endswith("/"):
            save_dir = save_dir.strip("/")
        all_ckpts = natural_sort(
            [
                i
                for i in glob(f"{save_dir}/*")
                if os.path.isdir(i)
                and re.search(ckpt_dir_regex, i)
                and os.path.basename(i) not in protected
            ]
        )
        n_to_delete = len(all_ckpts) - n_to_keep
        if n_to_delete > 0:
            to_delete = all_ckpts[:n_to_delete]
            print(f"WARNING: Deleting old checkpoints: \n\t{', '.join(to_delete)}")
            for ckpt in to_delete:
                try:
                    shutil.rmtree(ckpt)
                except FileNotFoundError:
                    pass


def needs_reference_model(neox_args) -> bool:
    """Return True when training requires a live frozen reference model."""
    return (
        (neox_args.train_impl == "dpo" and neox_args.precompute_model_name is None and not neox_args.dpo_reference_free)
        or (neox_args.train_impl == "kto" and neox_args.precompute_model_name is None)
        or (neox_args.train_impl == "reinforce" and neox_args.kl_div_beta > 0.0)
    )


def _extract_checkpoint_iteration(state_dict, fallback_iteration=None):
    """Extract saved iteration (or ``total_iters``) from checkpoint metadata."""
    if isinstance(state_dict, dict):
        if state_dict.get("iteration") is not None:
            return state_dict["iteration"]
        if state_dict.get("total_iters") is not None:
            return state_dict["total_iters"]
    return fallback_iteration


def save_ds_checkpoint(iteration, model, neox_args):
    """Save a model checkpoint."""
    sd = {
        "iteration": iteration,
        "attention_norms": _attention_norm_settings(neox_args),
        "args": {
            "num_layers": neox_args.num_layers,
            "hidden_size": neox_args.hidden_size,
            "attention_softmax_scale": neox_args.attention_softmax_scale,
            "num_attention_heads": neox_args.num_attention_heads,
            "residual_stream_multiplier": neox_args.residual_stream_multiplier,
            "residual_branch_multiplier": neox_args.residual_branch_multiplier,
            "max_position_embeddings": neox_args.max_position_embeddings,
            "make_vocab_size_divisible_by": neox_args.make_vocab_size_divisible_by,
            "padded_vocab_size": neox_args.padded_vocab_size,
            "tokenizer_type": neox_args.tokenizer_type,
            "model_parallel_size": neox_args.model_parallel_size,
        },
    }
    if needs_reference_model(neox_args) and neox_args.reference_load is not None:
        sd["reference_checkpoint"] = {
            "load": neox_args.reference_load,
            "iteration": neox_args.reference_iteration,
        }
    # optimizer and lr scheduler states.
    if neox_args.no_save_optim:
        if model.zero_optimization_partition_weights():
            raise ValueError(
                "no_save_optim can't be used with ZeRO-3, which saves the model "
                "weights with the optimizer states."
            )
        if model.zero_nvme_offload_optimizer():
            raise ValueError(
                "no_save_optim is not supported with ZeRO NVMe optimizer offload."
            )
        # DeepSpeed fills in these keys of the model states file itself and then
        # applies client_state on top, so None keeps the states out of it.
        sd["optimizer"] = None
        sd["lr_scheduler"] = None

    # rng states.
    if not neox_args.no_save_rng:
        sd["random_rng_state"] = random.getstate()
        sd["np_rng_state"] = np.random.get_state()
        sd["torch_rng_state"] = torch.get_rng_state()
        sd["cuda_rng_state"] = torch.cuda.get_rng_state()
        sd["rng_tracker_states"] = mpu.get_cuda_rng_tracker().get_states()

    # checkpoint folder name
    tag = get_checkpoint_tag(iteration)
    if (
        needs_reference_model(neox_args)
        and _same_checkpoint_dir(neox_args.save, neox_args.reference_load)
        and neox_args.reference_iteration == iteration
    ):
        raise ValueError(
            f"Refusing to overwrite pinned reference checkpoint {tag} in {neox_args.save}."
        )

    if neox_args.checkpoint_validation_with_forward_pass:
        logits = do_forward_pass(neox_args=neox_args, model=model)
        sd["checkpoint_validation_logits"] = logits

    # save checkpoint
    # ZeRO and bf16 optimizers write their states (fp32 master weights included)
    # to separate *optim_states.pt files, which DeepSpeed only writes on ranks
    # where save_zero_checkpoint is set.
    save_zero_checkpoint = model.save_zero_checkpoint
    if neox_args.no_save_optim:
        model.save_zero_checkpoint = False
    try:
        model.save_checkpoint(neox_args.save, tag=tag, client_state=sd)
    finally:
        model.save_zero_checkpoint = save_zero_checkpoint

    # save config files
    if torch.distributed.get_rank() == 0 and neox_args.config_files is not None:
        configs_directory = os.path.join(neox_args.save, tag, "configs")
        os.makedirs(configs_directory, exist_ok=True)
        for config_filename, config_data in neox_args.config_files.items():
            with open(os.path.join(configs_directory, config_filename), "w") as f:
                if isinstance(config_data, str):
                    f.write(config_data)
                else:
                    json.dump(config_data, f)


def multiprocessing_starmap(func, args, num_processes=None):
    """Wrapper to allow for re-usable multiprocessing pools with `spawn` context handling
    Args:
        func (Callable): Function to call
        args (Iterable): Iterable of arguments to pass to `func`
        num_processes (int, optional): Number of processes to spawn. Defaults to `multiprocessing.cpu_count() - 1`
    """
    import multiprocessing

    num_processes = num_processes or (multiprocessing.cpu_count() - 1)
    with multiprocessing.get_context("spawn").Pool(
        processes=num_processes
    ) as process_pool:
        process_pool.starmap(func, args)
        process_pool.terminate()
        process_pool.join()
        del process_pool


def _upload(
    file_path: str,
    s3_key: str,
    chunk_size: int = 104_857_600,
    max_files: int = 64,
    parallel_failures: int = 63,
    max_retries: int = 5,
):
    """Upload local file to S3 using `hf_transfer` library
    Args:
        file_path (str): Local filename to upload
        s3_key (str): S3 key to upload to. E.g. `s3://bucket-name/path/to/file`
        chunk_size (int, optional): Chunk size to use for multipart upload.
            Defaults to 100MiB = 104_857_600
        max_files (int, optional):  Number of open file handles, which determines
            the maximum number of parallel downloads. Defaults to 64
        parallel_failures (int, optional): Number of maximum failures of different
            chunks in parallel (cannot exceed max_files). Defaults to 63
        max_retries (int, optional): Number of retries for each chunk. Defaults to 5
    """
    s3 = boto3.client("s3")
    bucket = s3_key.split("s3://")[1].split("/")[0]
    key = s3_key.split(bucket)[1].lstrip("/")

    # 1. Init multipart upload and obtain unique upload identifier
    upload = s3.create_multipart_upload(
        ACL="bucket-owner-full-control",
        Bucket=bucket,
        Key=key,
    )
    upload_id = upload["UploadId"]

    # 2. Generate presigned URLs for each part
    file_size = os.stat(file_path).st_size
    urls = []
    nb_parts = math.ceil(file_size / chunk_size)
    for part_number in range(1, nb_parts + 1):
        params = {
            "Bucket": bucket,
            "Key": key,
            "PartNumber": part_number,
            "UploadId": upload_id,
        }
        urls.append(
            s3.generate_presigned_url(
                ClientMethod="upload_part", Params=params, ExpiresIn=86400
            )
        )

    # 3. Upload parts in parallel
    responses = hf_transfer.multipart_upload(
        file_path=file_path,
        parts_urls=urls,
        chunk_size=chunk_size,
        max_files=max_files,
        parallel_failures=parallel_failures,
        max_retries=max_retries,
    )

    # 4. Complete multipart upload request with ETag values
    etag_with_parts = []
    for part_number, header in enumerate(responses):
        etag = header.get("etag")
        etag_with_parts.append({"ETag": etag, "PartNumber": part_number + 1})
    parts = {"Parts": etag_with_parts}
    s3.complete_multipart_upload(
        Bucket=bucket, Key=key, MultipartUpload=parts, UploadId=upload_id
    )


def upload_checkpoint(iteration, neox_args):
    local_checkpoint_path = os.path.join(
        os.path.abspath(neox_args.save), get_checkpoint_tag(iteration)
    )
    local_checkpoint_list = sorted(
        filter(
            lambda x: os.path.isfile(x),
            [str(p) for p in Path(local_checkpoint_path).rglob("*")],
        )
    )
    remote_checkpoint_path = os.path.join(
        neox_args.s3_path,
        os.path.basename(neox_args.save),
        get_checkpoint_tag(iteration),
    )
    remote_checkpoint_list = [
        os.path.join(
            remote_checkpoint_path,
            os.path.relpath(local_checkpoint, local_checkpoint_path),
        )
        for local_checkpoint in local_checkpoint_list
    ]
    inputs = zip(
        local_checkpoint_list,
        remote_checkpoint_list,
        [neox_args.s3_chunk_size] * len(local_checkpoint_list),
    )

    print_rank_0(
        f"[RANK {torch.distributed.get_rank()}] Uploading checkpoint `{local_checkpoint_path}` to `{remote_checkpoint_path}`..."
    )
    start = time.time()
    multiprocessing_starmap(_upload, inputs)
    total_time = time.time() - start
    print_rank_0(
        f"[RANK {torch.distributed.get_rank()}] Uploaded checkpoint `{local_checkpoint_path}` to `{remote_checkpoint_path}` in {total_time:.2f}s"
    )


def save_checkpoint(neox_args, iteration, model, optimizer, lr_scheduler):
    """Save a model checkpoint."""

    if neox_args.deepspeed:
        save_ds_checkpoint(iteration, model, neox_args)
    else:
        raise ValueError("Must be using deepspeed to use neox")

    torch.distributed.barrier()
    upload_to_s3 = torch.distributed.get_rank() == 0 and neox_args.s3_path is not None
    if upload_to_s3:
        upload_checkpoint(iteration, neox_args)

    # Wait so everyone is done (necessary)
    torch.distributed.barrier()
    if neox_args.keep_last_n_checkpoints is not None:
        protected_tags = None
        if (
            needs_reference_model(neox_args)
            and _same_checkpoint_dir(neox_args.save, neox_args.reference_load)
            and neox_args.reference_iteration is not None
        ):
            protected_tags = {get_checkpoint_tag(neox_args.reference_iteration)}
        delete_old_checkpoints(
            neox_args.save,
            neox_args.keep_last_n_checkpoints,
            protected_tags=protected_tags,
        )

    # Wait so everyone is done (not necessary)
    torch.distributed.barrier()


def load_checkpoint(
    neox_args,
    model,
    optimizer,
    lr_scheduler,
    inference=False,
    iteration=None,
    load_dir=None,
    load_module_only=None,
    load_rng=None,
    require_checkpoint=False,
    return_state_dict=False,
):
    """Load a checkpoint; return iteration, or (iteration, checkpoint_name, state_dict) when return_state_dict=True."""
    checkpoint_dir = neox_args.load if load_dir is None else load_dir
    if neox_args.deepspeed:
        if load_module_only is None:
            load_optim_and_scheduler = (
                not neox_args.no_load_optim
            )  # TODO: These should be configured by separate args
            if neox_args.finetune:
                load_optim_and_scheduler = False
            module_only = not load_optim_and_scheduler
        else:
            module_only = bool(load_module_only)
            load_optim_and_scheduler = not module_only
        if iteration is not None:
            tag = get_checkpoint_tag(iteration)
        else:
            tag = None
        if (
            tag is not None
            and module_only
            and model.zero_optimization_partition_weights()
        ):
            _validate_zero3_module_only_tag(checkpoint_dir, tag)
        checkpoint_name, state_dict = model.load_checkpoint(
            checkpoint_dir,
            load_optimizer_states=load_optim_and_scheduler,
            load_lr_scheduler_states=load_optim_and_scheduler,
            load_module_only=module_only,
            tag=tag,
            load_module_strict=neox_args.train_impl != "rm",
        )

        if checkpoint_name is None:
            # if an iteration is specified, we want to raise an error here rather than
            # continuing silently, since we are trying to load a specific checkpoint
            if iteration is not None:
                available_checkpoints = sorted(
                    int(match.group(1))
                    for i in Path(checkpoint_dir).glob("global_step*")
                    if i.is_dir()
                    and (match := re.fullmatch(r"global_step(\d+)", i.name)) is not None
                )
                raise ValueError(
                    f"Unable to load checkpoint for iteration {iteration}. \nAvailable iterations: {pformat(available_checkpoints)}"
                )
            if require_checkpoint:
                raise ValueError(f"Unable to load checkpoint from {checkpoint_dir}.")
            if mpu.get_data_parallel_rank() == 0:
                print("Unable to load checkpoint.")

            return (
                (0, None, None) if return_state_dict else 0
            )  # iteration 0, if no checkpoint loaded
    else:
        raise ValueError("Must be using deepspeed to use neox")

    # Set iteration.
    if load_module_only is not None and module_only:
        loaded_iteration = _extract_checkpoint_iteration(state_dict, iteration)
        iteration = 0 if loaded_iteration is None else loaded_iteration
    elif neox_args.finetune:
        iteration = 0
    else:
        iteration = _extract_checkpoint_iteration(state_dict)
        if iteration is None:
            state_keys = state_dict.keys() if isinstance(state_dict, dict) else type(state_dict).__name__
            raise ValueError(
                f"Unable to load iteration from checkpoint {checkpoint_name} with keys {state_keys}, exiting"
            )

    # Check arguments.
    if isinstance(state_dict, dict) and "attention_norms" in state_dict:
        requested = _attention_norm_settings(neox_args)
        for name, saved in state_dict["attention_norms"].items():
            if saved != requested[name]:
                raise ValueError(
                    f"{name} mismatch: checkpoint saved {saved!r}, "
                    f"current config requests {requested[name]!r}."
                )
    if isinstance(state_dict, dict) and "args" in state_dict:
        checkpoint_args = state_dict["args"]
        check_checkpoint_args(neox_args=neox_args, checkpoint_args=checkpoint_args)
        print_rank_0(
            " > validated currently set args with arguments in the checkpoint ..."
        )
    else:
        print_rank_0(" > could not find arguments in the checkpoint for validation...")

    # Check loaded checkpoint with forward pass
    if neox_args.checkpoint_validation_with_forward_pass:
        if (
            isinstance(state_dict, dict)
            and "checkpoint_validation_logits" in state_dict
        ):
            check_forward_pass(
                neox_args=neox_args,
                model=model,
                checkpoint_logits=state_dict["checkpoint_validation_logits"],
                inference=inference,
            )
            print_rank_0(" > validated loaded checkpoint with forward pass ...")
        else:
            if mpu.get_data_parallel_rank() == 0:
                print(
                    " > WARNING: checkpoint_validation_with_forward_pass is configured but no checkpoint validation data available in checkpoint {}".format(
                        checkpoint_name
                    )
                )

    # rng states.
    should_load_rng = (
        (not neox_args.finetune and not neox_args.no_load_rng)
        if load_rng is None
        else bool(load_rng)
    )
    if should_load_rng:
        try:
            random.setstate(state_dict["random_rng_state"])
            np.random.set_state(state_dict["np_rng_state"])
            torch.set_rng_state(state_dict["torch_rng_state"])
            torch.cuda.set_rng_state(state_dict["cuda_rng_state"])
            mpu.get_cuda_rng_tracker().set_states(state_dict["rng_tracker_states"])
        except KeyError:
            raise RuntimeError(
                f"Checkpoint {checkpoint_name} has no RNG state. "
                "Set no_load_rng or finetune to load it without one."
            )

    torch.distributed.barrier()
    if mpu.get_data_parallel_rank() == 0:
        print("  successfully loaded {}".format(checkpoint_name))

    return (iteration, checkpoint_name, state_dict) if return_state_dict else iteration
