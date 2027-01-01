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
"""Utilities for generating text."""

import copy
import json
import math
import os
import time
from contextlib import closing
from typing import List, Union

import numpy as np
import torch
import torch.nn.functional as F

from megatron import print_rank_0
from megatron import mpu
from megatron.utils import get_ltor_masks_and_position_ids, is_mp_rank_0
from megatron.data.indexed_dataset import make_builder, make_dataset
from megatron.mpu.mappings import gather_from_model_parallel_region


def get_batch(neox_args, context_tokens: torch.Tensor):
    """Return (tokens, attention_mask, position_ids) on the tokens' device."""
    tokens = context_tokens.contiguous()
    attention_mask, _, position_ids = get_ltor_masks_and_position_ids(
        data=tokens,
        eod_token=neox_args.tokenizer.eod,
        eod_mask_loss=neox_args.eod_mask_loss,
        sliding_window_width=neox_args.sliding_window_width,
    )
    return tokens, attention_mask, position_ids


def _check_context_length(length, limit):
    if length > limit:
        raise ValueError(
            f"Prompt context_length ({length} tokens) exceeds "
            f"seq_length ({limit} tokens)."
        )


def pad_batch(
    context_tokens: List[List[int]], pad_id: int, pad_len: int, truncate: bool = False
):
    """Pad rows in place to pad_len and return (rows, unpadded lengths).

    With truncate=True, a longer row is cut to pad_len and its reported length
    is capped. Otherwise an overlong row raises before the batch is modified.
    """

    context_lengths = [len(tokens) for tokens in context_tokens]
    if not truncate:
        _check_context_length(max(context_lengths, default=0), pad_len)
    for i, (tokens, context_length) in enumerate(zip(context_tokens, context_lengths)):
        if context_length < pad_len:
            tokens.extend([pad_id] * (pad_len - context_length))
        elif context_length > pad_len:
            context_tokens[i] = tokens[:pad_len]
            context_lengths[i] = pad_len
    return context_tokens, context_lengths


def _broadcast_tp_prompt_batch(context_tokens, pad_id, seq_length, device):
    """Validate the owner's batch on all TP ranks before broadcasting any token IDs."""
    src = mpu.get_model_parallel_src_rank()
    group = mpu.get_model_parallel_group()
    owner = is_mp_rank_0()
    if owner:
        lengths = [len(row) for row in context_tokens]
        header = torch.tensor(
            [len(lengths), max(lengths, default=0)], dtype=torch.long, device=device
        )
    else:
        header = torch.empty(2, dtype=torch.long, device=device)
    torch.distributed.broadcast(header, src=src, group=group)
    batch_size, width = header.tolist()
    _check_context_length(width, seq_length)

    # One more collective for a valid batch: each row carries its length and
    # token IDs. Pad to the model's context window locally, not on the wire.
    if owner:
        rows = [
            [length, *row] + [pad_id] * (width - length)
            for row, length in zip(context_tokens, lengths)
        ]
        payload = header.new_tensor(rows).view(batch_size, width + 1)
    else:
        payload = header.new_empty((batch_size, width + 1))
    torch.distributed.broadcast(payload, src=src, group=group)
    tokens = F.pad(payload[:, 1:], (0, seq_length - width), value=pad_id)
    # Keep only the lengths, not a view that pins the packed payload during decoding.
    return tokens, payload[:, 0].clone()


def filter_logits(logits, top_k=0, top_p=0.0, filter_value=-float("Inf")):
    """Apply top_k, then top_p, to [batch, vocabulary] logits in place, as HF does.

    top_k keeps the k highest scores, including ties, and 0 disables it. top_p keeps
    the smallest set of tokens whose probability reaches top_p, and 0 and 1 disable it.
    """
    if 0 < top_k < logits.size(-1):
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if 0.0 < top_p < 1.0:
        # Remove the least likely tokens whose total probability is at most 1 - top_p.
        sorted_logits, sorted_indices = torch.sort(logits, dim=-1)
        remove = sorted_logits.softmax(dim=-1).cumsum(dim=-1) <= 1.0 - top_p
        remove[..., -1] = False  # Always keep the most likely token.
        logits.masked_fill_(remove.scatter(-1, sorted_indices, remove), filter_value)

    return logits


def _gather_generation_logits(logits, padded_vocab_size, tp_size):
    """Return full-vocabulary scores for one decode position per batch item."""
    width = logits.size(-1)
    if width == padded_vocab_size:
        return logits  # The output head already gathered its shards.
    if width * tp_size != padded_vocab_size:
        raise ValueError(
            f"Unexpected generation logit width {width} for TP={tp_size} "
            f"and padded vocabulary size {padded_vocab_size}"
        )
    return gather_from_model_parallel_region(logits.contiguous())


def switch(val1, val2, boolean):
    """
    replaces items in val1 with items in val2 where boolean = True
    """
    boolean = boolean.type_as(val1)
    return (1 - boolean) * val1 + boolean * val2


def forward_model(model, model_inputs, is_pipe_parallel=False) -> torch.Tensor:
    """Run a generation forward pass and return logits on output stages only.

    Pipeline engines take one already-prepared microbatch and skip the training
    loss. Non-output pipeline stages return None.
    """
    # because someone at deepspeed decided pipeline modules couldn't use kwargs,
    # we need to forward a pipe model differently to a normal model
    if not is_pipe_parallel:
        return model.module(model_inputs)

    # The training batch function rebuilds position IDs starting at zero. Pass the
    # actual decode inputs and an empty labels tuple directly to the pipeline.
    # Do not compute cross-entropy: it can modify the returned FP32 logits in place.
    batch_fn, total_loss = model.batch_fn, model.total_loss
    monitor_enabled = model.monitor.enabled
    try:
        model.set_batch_fn(None)
        # eval_batch otherwise accumulates outputs as "loss" across differently
        # shaped forwards and tries to log a scalar loss even on non-output stages.
        model.total_loss = None
        model.monitor.enabled = False
        # A training batch, prompt prefill and incremental decode have different shapes.
        model.reset_activation_shape()
        _, logits = model.eval_batch(
            iter([(model_inputs, ())]),
            return_logits=True,
            compute_loss=False,
            reduce_output=None,
            num_micro_batches=1,
        )
        return logits
    finally:
        model.set_batch_fn(batch_fn)
        model.total_loss = total_loss
        model.monitor.enabled = monitor_enabled


def broadcast_terminate_signal(terminate_runs: int, *, device="cuda", across_job=False):
    """Send signal to all workers to terminate if we've finished the process"""
    terminate_runs_tensor = torch.tensor(
        [terminate_runs], dtype=torch.long, device=device
    )
    torch.distributed.broadcast(
        terminate_runs_tensor,
        0 if across_job else mpu.get_model_parallel_src_rank(),
        group=None if across_job else mpu.get_model_parallel_group(),
    )
    return terminate_runs_tensor[0].item()


def _generated_stop_mask(stop_tokens, tokens, end, generation_start):
    """Match suffixes in tokens[..., :end] that start at or after each prompt's end."""
    matched = tokens.new_zeros(tokens.shape[:-1], dtype=torch.bool)
    for group in stop_tokens or ():
        start = end - group.numel()
        if 0 <= start < end:
            matched |= (start >= generation_start) & (
                tokens[..., start:end] == group
            ).all(-1)
    return matched


@torch.no_grad()
def stream_tokens(
    neox_args,
    model,
    context_tokens: List[List[int]],
    eos_token_id: int = None,
    maximum_tokens: int = None,
    recompute: bool = False,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 0.0,
    stop_tokens=None,
):
    """Generate tokens for a batch of prompts, yielding after each decode step.

    context_tokens: unpadded lists of token IDs. With pipeline parallelism, global rank 0
        supplies them, and otherwise tensor-parallel rank 0 does.
    maximum_tokens: number of decode steps, counted from the shortest prompt. None fills
        the context window.
    temperature: 0 is greedy and ignores top_k and top_p. A positive value samples.
    stop_tokens: a list of token IDs, or a list of such lists. A match must lie wholly
        in the generated text.

    yields: (tokens, start index, end index, scores, done). Indices are per row and
    inclusive, and end stays -1 until a row emits a non-EOS token. scores holds one row
    per step for batch item 0 if neox_args.return_logits, and is None otherwise. done
    marks EOS or a stop sequence.
    """
    if "gmlp" in neox_args.attention_config or "amlp" in neox_args.attention_config:
        if not recompute:
            raise ValueError(
                "Generation with gMLP or aMLP layers requires `recompute: true` "
                "because the spatial gate needs the full token prefix."
            )
        model.module.inference_mode(use_cache=False)

    model.eval()

    if neox_args.is_pipe_parallel:
        # Every stage needs the prompts, and only global rank 0 has them.
        request = [context_tokens, stop_tokens]
        torch.distributed.broadcast_object_list(request, src=0)
        context_tokens, stop_tokens = request

    tp_size = mpu.get_model_parallel_world_size()
    if not neox_args.is_pipe_parallel and tp_size > 1:
        context_tokens, token_generation_start_index = _broadcast_tp_prompt_batch(
            context_tokens, neox_args.tokenizer.eod, neox_args.seq_length, model.device
        )
    else:
        context_tokens, context_lengths = pad_batch(
            copy.deepcopy(context_tokens), neox_args.tokenizer.eod, neox_args.seq_length
        )
        context_tokens = torch.tensor(
            context_tokens, dtype=torch.long, device=model.device
        )
        token_generation_start_index = context_tokens.new_tensor(context_lengths)
    if stop_tokens:
        if not isinstance(stop_tokens[0], list):
            stop_tokens = [stop_tokens]
        stop_tokens = [
            context_tokens.new_tensor(group) for group in stop_tokens if group
        ]

    context_tokens, attention_mask, position_ids = get_batch(neox_args, context_tokens)

    if eos_token_id is None:
        eos_token_id = neox_args.tokenizer.eod
    if maximum_tokens is None:
        maximum_tokens = (
            neox_args.seq_length - token_generation_start_index.max().item()
        )
    batch_size = context_tokens.size(0)

    # One rank samples and broadcasts, so all ranks keep the same tokens. With
    # pipeline parallelism, every rank joins each forward, so the broadcast spans the job.
    if neox_args.is_pipe_parallel:
        sample_src = model.grid.stage_to_global(model.num_stages - 1, data=0, model=0)
        sample_group = None
        sample_here = torch.distributed.get_rank() == sample_src
    else:
        sample_src = mpu.get_model_parallel_src_rank()
        sample_group = mpu.get_model_parallel_group()
        sample_here = tp_size == 1 or mpu.get_model_parallel_rank() == 0

    # Generation starts where the shortest prompt ends.
    token_index_to_generate = token_generation_start_index.min().item()
    first_token_index_to_generate = token_index_to_generate
    last_token_index_to_generate = min(
        neox_args.seq_length - 1, token_index_to_generate + maximum_tokens - 1
    )
    max_steps = last_token_index_to_generate - first_token_index_to_generate + 1

    state_is_done = context_tokens.new_zeros(batch_size, dtype=torch.bool)
    token_generation_end_index = context_tokens.new_full((batch_size,), -1)
    generation_logits = (
        context_tokens.new_zeros(
            (max_steps, neox_args.padded_vocab_size), dtype=torch.float32
        )
        if neox_args.return_logits
        else None
    )

    try:
        while token_index_to_generate <= last_token_index_to_generate:
            # A full-context forward must not append to the cache of an earlier prompt.
            if recompute or token_index_to_generate == first_token_index_to_generate:
                model.module.clear_cache()
            if recompute:
                model_inputs = (context_tokens, position_ids, attention_mask)
                logits = forward_model(model, model_inputs, neox_args.is_pipe_parallel)
                if logits is not None:  # only the last pipeline stage returns logits
                    generated_token_logits = logits[:, token_index_to_generate - 1, :]
            else:
                if token_index_to_generate == first_token_index_to_generate:
                    tokens_to_use = context_tokens[:, :token_index_to_generate]
                    positions_to_use = position_ids[:, :token_index_to_generate]
                else:
                    tokens_to_use = context_tokens[:, token_index_to_generate - 1].view(
                        batch_size, -1
                    )
                    positions_to_use = position_ids[
                        :, token_index_to_generate - 1
                    ].view(batch_size, -1)
                # The mask rows for the new queries, over every position so far.
                query_start = token_index_to_generate - tokens_to_use.size(1)
                model_inputs = (
                    tokens_to_use,
                    positions_to_use,
                    attention_mask[
                        ...,
                        query_start:token_index_to_generate,
                        :token_index_to_generate,
                    ],
                )
                logits = forward_model(model, model_inputs, neox_args.is_pipe_parallel)
                if logits is not None:
                    generated_token_logits = logits[:, -1].view(batch_size, -1)

            step = token_index_to_generate - first_token_index_to_generate
            if logits is not None:
                if tp_size > 1:
                    generated_token_logits = _gather_generation_logits(
                        generated_token_logits, neox_args.padded_vocab_size, tp_size
                    )
                if temperature > 0:
                    generated_token_logits = filter_logits(
                        generated_token_logits.float() / temperature,
                        top_k=top_k,
                        top_p=top_p,
                    )
                if sample_here:
                    if temperature > 0:
                        probabilities = F.softmax(generated_token_logits, dim=-1)
                        generated_tokens = torch.multinomial(probabilities, 1).view(-1)
                    else:
                        generated_tokens = generated_token_logits.argmax(dim=-1)
                if neox_args.return_logits:
                    generation_logits[step] = generated_token_logits[0]

            if neox_args.is_pipe_parallel or tp_size > 1:
                if not sample_here:
                    generated_tokens = context_tokens.new_empty(batch_size)
                torch.distributed.broadcast(
                    generated_tokens, src=sample_src, group=sample_group
                )
            if neox_args.is_pipe_parallel and neox_args.return_logits:
                torch.distributed.broadcast(generation_logits[step], src=sample_src)

            # Rows whose prompt has ended take the generated token.
            state_started = token_generation_start_index <= token_index_to_generate
            context_tokens[:, token_index_to_generate] = switch(
                context_tokens[:, token_index_to_generate].view(-1),
                generated_tokens,
                state_started,
            )

            # EOS ends a row without joining its text. A stop sequence stays in the
            # text, so lm-eval can find and strip it.
            state_is_done = state_is_done | (
                state_started & (generated_tokens == eos_token_id)
            )
            token_generation_end_index[
                state_started & ~state_is_done
            ] = token_index_to_generate
            if stop_tokens:
                state_is_done = state_is_done | _generated_stop_mask(
                    stop_tokens,
                    context_tokens,
                    token_index_to_generate + 1,
                    token_generation_start_index,
                )

            token_index_to_generate += 1
            scores = generation_logits[: step + 1] if neox_args.return_logits else None
            yield context_tokens, token_generation_start_index, token_generation_end_index, scores, state_is_done
            if torch.all(state_is_done):
                break
    finally:
        # Runs when the caller finishes, closes the generator, or a forward fails.
        model.module.clear_cache()
        if neox_args.is_pipe_parallel and max_steps > 0:
            # Training batches must not reuse the one-token pipeline buffers.
            model.reset_activation_shape()


def generate_samples_from_prompt(
    neox_args,
    model,
    text: Union[List[str], str],
    eos_token_id: int = None,
    maximum_tokens: int = 64,
    recompute: bool = False,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 0.0,
    stop_tokens=None,
    stop_strings=None,
):
    """Generate one completion per prompt, in order. See stream_tokens for the options.

    stop_strings: a list of strings to match in the decoded completion, even
        within a token. The returned text includes the matching token. In
        distributed generation, the prompt owner supplies the stop criteria.

    returns: on the rank that owns the prompts (global rank 0 with pipeline parallelism,
    otherwise tensor-parallel rank 0), a list of dicts with context, text, length,
    finished, message, duration_seconds and, with return_logits, logits. Other ranks
    return [].
    """
    if eos_token_id is None:
        eos_token_id = neox_args.tokenizer.eod
    assert isinstance(text, (str, list)), "Text should be in string or list form"
    if isinstance(text, str):
        text = [text]
    owns_prompts = (
        torch.distributed.get_rank() == 0
        if neox_args.is_pipe_parallel
        else is_mp_rank_0()
    )
    if neox_args.is_pipe_parallel or mpu.get_model_parallel_world_size() > 1:
        # Workers may have no local criteria. Share the owner's once so all ranks
        # can stop on the same generated IDs without a collective per step.
        request = [stop_strings, stop_tokens]
        src = 0 if neox_args.is_pipe_parallel else mpu.get_model_parallel_src_rank()
        group = None if neox_args.is_pipe_parallel else mpu.get_model_parallel_group()
        torch.distributed.broadcast_object_list(request, src=src, group=group)
        stop_strings, stop_tokens = request

    generated_texts = []
    input_pos = 0
    while True:
        start_time = time.time()
        terminate_runs = 0
        if not owns_prompts:
            context_tokens = [eos_token_id]  # replaced by the owner's prompt
        elif input_pos == len(text):
            terminate_runs = 1
        else:
            raw_text = text[input_pos]
            input_pos += 1
            if raw_text == "":
                context_tokens = [eos_token_id]
            else:
                context_tokens = neox_args.tokenizer.tokenize(raw_text)
            if len(context_tokens) >= neox_args.seq_length // 2:
                print_rank_0(
                    "\nWarning! Context length",
                    len(context_tokens),
                    "\nPlease give smaller context (e.g. half of the "
                    "max sequence length)!",
                )
        terminate_runs = broadcast_terminate_signal(
            terminate_runs, device=model.device, across_job=neox_args.is_pipe_parallel
        )
        if terminate_runs == 1:
            return generated_texts

        last_step = None
        steps = stream_tokens(
            neox_args=neox_args,
            model=model,
            context_tokens=[context_tokens],
            eos_token_id=eos_token_id,
            maximum_tokens=maximum_tokens,
            recompute=recompute,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_tokens=stop_tokens,
        )
        matched = False
        prefix = []
        with closing(steps):
            for last_step in steps:
                if not stop_strings:
                    continue
                # Each stream here has one prompt. Transfer only the new ID,
                # but decode in context: tokenization can depend on preceding
                # whitespace, and individual tokens may split a UTF-8 character.
                tokens, start, _, _, _ = last_step
                if not prefix:
                    first = start.item()
                token = tokens[0, first + len(prefix)].item()
                if token == eos_token_id:
                    continue
                prefix.append(token)
                try:
                    decoded = neox_args.tokenizer.detokenize(prefix)
                except (KeyError, UnicodeDecodeError):
                    continue
                if any(s and s in decoded for s in stop_strings):
                    matched = True
                    break

        if not owns_prompts:
            continue
        generated_tokens, finished, scores = [], False, None
        if last_step is not None:
            tokens, start, end, scores, done = last_step
            generated_tokens = tokens[0, start.item() : end.item() + 1].tolist()
            finished = matched or done.item()

        generated_text, message = None, None
        if generated_tokens:
            try:
                generated_text = neox_args.tokenizer.detokenize(generated_tokens)
            except KeyError:
                message = "WARNING: generated token which doesn't exist."
        elif last_step is None:
            message = "No decode steps: the token budget or available context is zero."
        data = {
            "context": raw_text,
            "text": generated_text,
            "length": len(generated_tokens),
            "finished": finished,
            "message": message,
            "duration_seconds": float(time.time() - start_time),
        }
        if neox_args.return_logits:
            data["logits"] = scores.tolist() if scores is not None else []
        generated_texts.append(data)


def generate_samples_input_from_file(
    neox_args,
    model,
    input_file,
    output_file=None,
    eos_token_id: int = None,
    maximum_tokens: int = 64,
    prompt_end: str = "\n",
    recompute: bool = False,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 0.0,
):
    """Generate a completion for each prompt in input_file, split at prompt_end.

    Global rank 0 writes the results to output_file as JSONL (default:
    input_file + ".output.jsonl"). Returns the list from generate_samples_from_prompt.
    """
    print_rank_0(
        "generate_samples_input_from_file() loading input from {}".format(input_file)
    )
    with open(input_file, "r", encoding="utf-8") as f:
        prompts = f.read().split(prompt_end)
    prompts = [p.strip() for p in prompts]
    prompts = [p for p in prompts if len(p) > 0]
    print_rank_0(
        "generate_samples_input_from_file() prompts loaded: {}".format(len(prompts))
    )
    if output_file is None:
        output_file = str(input_file) + ".output.jsonl"
        print_rank_0(
            "generate_samples_input_from_file() setting default output file to {}".format(
                output_file
            )
        )

    print_rank_0("generate_samples_input_from_file() generating...")
    generated_texts = generate_samples_from_prompt(
        neox_args=neox_args,
        model=model,
        text=prompts,
        eos_token_id=eos_token_id,
        maximum_tokens=maximum_tokens,
        recompute=recompute,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    if torch.distributed.get_rank() == 0:
        with open(output_file, "w") as f_out:
            for item in generated_texts:
                f_out.write(json.dumps(item) + "\n")
    print_rank_0("generate_samples_input_from_file() done")
    return generated_texts


def generate_samples_unconditional(
    neox_args,
    model,
    number_of_samples: int = 10,
    output_file=None,
    eos_token_id: int = None,
    maximum_tokens: int = 64,
    recompute: bool = False,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 0.0,
):
    """Generate number_of_samples completions from an empty prompt.

    If output_file is given, global rank 0 writes the results to it as JSONL.
    Returns the list from generate_samples_from_prompt.
    """
    print_rank_0("generate_samples_unconditional() generating...")
    assert number_of_samples > 0, "number_of_samples must be > 0"
    generated_texts = generate_samples_from_prompt(
        neox_args=neox_args,
        model=model,
        text=["" for _ in range(number_of_samples)],
        eos_token_id=eos_token_id,
        maximum_tokens=maximum_tokens,
        recompute=recompute,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    if output_file is not None and torch.distributed.get_rank() == 0:
        with open(output_file, "w") as f_out:
            for item in generated_texts:
                f_out.write(json.dumps(item) + "\n")
    print_rank_0("generate_samples_unconditional() done")
    return generated_texts


def generate_samples_interactive(
    neox_args,
    model,
    maximum_tokens: int = 64,
    prompt_end: str = "\n",
    eos_token_id: int = None,
    recompute: bool = False,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 0.0,
):
    """Read prompts on global rank 0 and print each completion as it grows.

    prompt_end ends a prompt (newline by default), and EOF ends the session.
    See stream_tokens for the options.
    """
    reader = torch.distributed.get_rank() == 0
    first_prompt = True
    while True:
        prompt = [None]  # None tells every rank to stop
        if reader:
            try:
                if not first_prompt:
                    input("\n<press enter to continue>")
                os.system("clear")
                lines = []
                while True:
                    line = input("Context prompt >>> ")
                    if prompt_end == "\n" or prompt_end in line:
                        lines.append(line.split(prompt_end, 1)[0])
                        break
                    lines.append(line)
                tokens = neox_args.tokenizer.tokenize("\n".join(lines))
                if len(tokens) >= neox_args.seq_length - 1:
                    print_rank_0("Reached max sequence length!")
                else:
                    prompt[0] = tokens if len(tokens) else [neox_args.tokenizer.eod]
            except EOFError:
                pass
        torch.distributed.broadcast_object_list(prompt, src=0)
        if prompt[0] is None:
            return
        first_prompt = False
        for (
            batch_context_tokens,
            batch_token_generation_start_index,
            batch_token_generation_end_index,
            batch_generated_token_logits,
            is_done,
        ) in stream_tokens(
            neox_args=neox_args,
            model=model,
            context_tokens=prompt,
            eos_token_id=eos_token_id,
            maximum_tokens=maximum_tokens,
            recompute=recompute,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
        ):
            if reader:
                generated_tokens = (
                    batch_context_tokens[0]
                    .cpu()
                    .numpy()
                    .tolist()[
                        batch_token_generation_start_index[0]
                        .item() : batch_token_generation_end_index[0]
                        .item()
                        + 1
                    ]
                )
                generated_text = neox_args.tokenizer.detokenize(generated_tokens)
                print_rank_0("Generated Text: " + generated_text)


def get_logp(logits, labels, force_fp32=False):
    if force_fp32:
        logits = logits.float()
    logp = logits.log_softmax(dim=-1)
    return torch.gather(logp, dim=2, index=labels.unsqueeze(2)).squeeze(2)


def precompute_logits(neox_args, model):
    """
    Precomputes logprobs from training/testing/validation datasets

    Saves it to the same directory as the dataset with the model name appended to it

    neox_args: NeoXArgs.
    model: a Megatron model

    """
    if neox_args.precompute_model_name is None:
        mdl_name = str(hash(neox_args.load))
    else:
        mdl_name = neox_args.precompute_model_name
    print_rank_0("Precomputing logprobs...")
    model.eval()
    data_paths = list()
    if neox_args.train_data_paths is not None:
        for path in neox_args.train_data_paths:
            data_paths.append(path)
        for path in neox_args.test_data_paths:
            data_paths.append(path)
        for path in neox_args.valid_data_paths:
            data_paths.append(path)
    elif neox_args.pos_train_data_paths is not None:
        # Pairwise data...
        for path in neox_args.pos_train_data_paths:
            data_paths.append(path)
        for path in neox_args.neg_train_data_paths:
            data_paths.append(path)
        for path in neox_args.pos_valid_data_paths:
            data_paths.append(path)
        for path in neox_args.neg_valid_data_paths:
            data_paths.append(path)
        for path in neox_args.pos_test_data_paths:
            data_paths.append(path)
        for path in neox_args.neg_test_data_paths:
            data_paths.append(path)
    for path in data_paths:
        print_rank_0(f"Precomputing logits for {path}")
        # Add hash to path...
        out_path = path + f"_{mdl_name}"
        if os.path.exists(out_path + ".idx"):
            continue
        dataset = make_dataset(path, neox_args.data_impl, not neox_args.mmap_warmup)
        if is_mp_rank_0():
            out_dataset = make_builder(out_path + ".bin", neox_args.data_impl)
            out_dataset._dtype = np.float32
        i = 0

        # TODO: Not sure why this requires a multiple of 8? Investigate later.
        while i < int(math.ceil(len(dataset) / 8.0) * 8):
            start = time.time()
            model.module.clear_cache()  # clear kv cache between batches
            if is_mp_rank_0():
                offset = (
                    mpu.get_data_parallel_rank()
                    * neox_args.train_micro_batch_size_per_gpu
                )
                context_tokens = [
                    [int(x) for x in dataset.get(j % len(dataset)).tolist()]
                    for j in range(
                        i + offset,
                        i + (neox_args.train_micro_batch_size_per_gpu + offset),
                    )
                ]
                # grab microbatch
                # pad batch in order to allow conversion to tensor
                context_tokens, context_lengths = pad_batch(
                    copy.deepcopy(context_tokens),
                    pad_id=0,
                    pad_len=neox_args.seq_length + 1,
                    truncate=True,
                )
                # print(context_tokens)
                label_tokens = [tokens[1:] for tokens in context_tokens]
                context_tokens = [tokens[:-1] for tokens in context_tokens]
            else:
                context_tokens = [
                    [0 for _ in range(neox_args.seq_length)]
                    for _ in range(neox_args.batch_size)
                ]
                label_tokens = [
                    [0 for _ in range(neox_args.seq_length)]
                    for _ in range(neox_args.batch_size)
                ]
                context_lengths = [0 for _ in range(neox_args.batch_size)]
            i += (
                neox_args.train_micro_batch_size_per_gpu
                * mpu.get_data_parallel_world_size()
            )
            # print(context_tokens)
            # convert to tensor and broadcast
            context_tokens = torch.cuda.LongTensor(context_tokens)
            label_tokens = torch.cuda.LongTensor(label_tokens)
            # Make sure context tokens + start tokens are the same across all ranks
            token_generation_start_index = torch.cuda.LongTensor(context_lengths)
            torch.distributed.broadcast(
                context_tokens,
                mpu.get_model_parallel_src_rank(),
                group=mpu.get_model_parallel_group(),
            )
            torch.distributed.broadcast(
                token_generation_start_index,
                mpu.get_model_parallel_src_rank(),
                group=mpu.get_model_parallel_group(),
            )
            torch.distributed.broadcast(
                label_tokens,
                mpu.get_model_parallel_src_rank(),
                group=mpu.get_model_parallel_group(),
            )
            # context_tokens = context_tokens[:, :chop_len].contiguous()
            # label_tokens = label_tokens[:, :chop_len].contiguous()
            with torch.no_grad():
                # get attention mask / position ids
                context_tokens, attention_mask, position_ids = get_batch(
                    neox_args, context_tokens
                )
                model_inputs = (
                    context_tokens,
                    position_ids,
                    attention_mask,
                )
                maybe_tuple = forward_model(
                    model, model_inputs, neox_args.is_pipe_parallel
                )
                if isinstance(maybe_tuple, tuple):
                    logits, _ = maybe_tuple
                else:
                    logits = maybe_tuple
                if logits is not None:  # if pipe parallel, not all ranks return logits
                    logits = gather_from_model_parallel_region(logits)
                    logp = get_logp(logits, label_tokens, True).squeeze()
                if neox_args.is_pipe_parallel:
                    # broadcast generated tokens to pipe parallel group
                    src_rank = model.grid.stage_to_global(model.num_stages - 1)
                    logp = (
                        logp
                        if logits is not None
                        else torch.zeros(
                            neox_args.batch_size, dtype=torch.float32
                        ).cuda()
                    )
                    torch.distributed.broadcast(
                        tensor=logp,
                        src=src_rank,
                        group=mpu.get_pipe_parallel_group(),
                    )
                    logp = logp.squeeze()
                logp_list = [
                    torch.zeros_like(logp)
                    for _ in range(mpu.get_data_parallel_world_size())
                ]
                torch.distributed.all_gather(
                    logp_list, logp, group=mpu.get_data_parallel_group()
                )
                logp = torch.cat(logp_list, dim=0).cpu().numpy()
                if (mpu.get_model_parallel_rank() == 0) and (
                    mpu.get_data_parallel_rank() == 0
                ):
                    for j in range(logp.shape[0]):
                        out_dataset.add_item(logp[j])
                        out_dataset.end_document()
            print_rank_0(f"Processed {i} / {len(dataset)} in {time.time() - start}")
        if is_mp_rank_0():
            out_dataset.finalize(
                out_path + ".idx",
            )
        torch.distributed.barrier()
