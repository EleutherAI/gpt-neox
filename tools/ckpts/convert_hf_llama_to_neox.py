import torch
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import tqdm


def rotary_halves_order(head_dim):
    """Indices that reorder a head's dims from HF Cohere's RoPE layout to NeoX's.

    HF Cohere rotates interleaved pairs of dims (0, 1), (2, 3), ..., while NeoX
    rotates dim i with dim i + head_dim / 2, so dims 0, 2, 4, ... go first.
    """
    return torch.arange(head_dim).view(head_dim // 2, 2).t().reshape(-1)


def to_neox_rotary_order(weight, head_dim):
    """Reorders each head's rows of a [heads * head_dim, ...] Q or K projection."""
    order = rotary_halves_order(head_dim)
    return weight.unflatten(0, (-1, head_dim))[:, order].flatten(0, 1)


def convert_model(hf_state_dict, hf_config, tp_ranks):
    is_cohere = hf_config.model_type == "cohere"
    if is_cohere and getattr(hf_config, "attention_bias", False):
        raise NotImplementedError(
            "Cohere models with attention biases are not supported"
        )
    conv_state_dicts = [{} for _ in range(tp_ranks)]
    # get embeddings...
    for i, chunk in enumerate(
        torch.chunk(hf_state_dict["model.embed_tokens.weight"], tp_ranks, dim=0)
    ):
        conv_state_dicts[i][
            "sequential.0.word_embeddings.weight"
        ] = chunk.clone().detach()
    print(
        "model.embed_tokens.weight",
        hf_state_dict["model.embed_tokens.weight"].shape,
        "sequential.0.word_embeddings.weight",
        conv_state_dicts[0]["sequential.0.word_embeddings.weight"].shape,
    )
    # Get config data...
    num_kv_heads = hf_config.num_key_value_heads
    num_q_heads = hf_config.num_attention_heads
    head_dim = hf_config.hidden_size // num_q_heads
    # do layers...
    for layer_num in tqdm.tqdm(range(hf_config.num_hidden_layers)):
        # --- attention ---
        # Output first since it's a simple row parallel...
        for i, chunk in enumerate(
            torch.chunk(
                hf_state_dict[f"model.layers.{layer_num}.self_attn.o_proj.weight"],
                tp_ranks,
                dim=1,
            )
        ):
            conv_state_dicts[i][
                f"sequential.{layer_num+2}.attention.dense.weight"
            ] = chunk.clone().detach()
        print(
            f"model.layers.{layer_num}.self_attn.o_proj.weight",
            hf_state_dict[f"model.layers.{layer_num}.self_attn.o_proj.weight"].shape,
            f"sequential.{layer_num+2}.attention.dense.weight",
            conv_state_dicts[0][
                f"sequential.{layer_num+2}.attention.dense.weight"
            ].shape,
        )
        # Now for attention...
        # Split into heads...
        q = hf_state_dict[f"model.layers.{layer_num}.self_attn.q_proj.weight"]
        k = hf_state_dict[f"model.layers.{layer_num}.self_attn.k_proj.weight"]
        v = hf_state_dict[f"model.layers.{layer_num}.self_attn.v_proj.weight"]
        if is_cohere:
            q = to_neox_rotary_order(q, head_dim)
            k = to_neox_rotary_order(k, head_dim)

        # Chunk for tensor parallelism...
        for i, q_chunk, k_chunk, v_chunk in zip(
            range(tp_ranks),
            torch.chunk(q, tp_ranks, dim=0),
            torch.chunk(k, tp_ranks, dim=0),
            torch.chunk(v, tp_ranks, dim=0),
        ):
            if num_kv_heads == num_q_heads:
                # Without GQA, NeoX interleaves Q, K and V per attention head
                qkv = torch.stack(
                    [
                        t.unflatten(0, (-1, head_dim))
                        for t in (q_chunk, k_chunk, v_chunk)
                    ],
                    dim=1,
                ).flatten(0, 2)
            else:
                # The GQA code simply expects concatenated q,k,v weights for each tp partition
                qkv = torch.cat([q_chunk, k_chunk, v_chunk], dim=0)
            conv_state_dicts[i][
                f"sequential.{layer_num+2}.attention.query_key_value.weight"
            ] = qkv.clone().detach()
        print(
            f"model.layers.{layer_num}.self_attn.(q/k/v)_proj.weight",
            hf_state_dict[f"model.layers.{layer_num}.self_attn.q_proj.weight"].shape,
            hf_state_dict[f"model.layers.{layer_num}.self_attn.k_proj.weight"].shape,
            hf_state_dict[f"model.layers.{layer_num}.self_attn.v_proj.weight"].shape,
            f"sequential.{layer_num+2}.attention.query_key_value.weight",
            conv_state_dicts[0][
                f"sequential.{layer_num+2}.attention.query_key_value.weight"
            ].shape,
        )
        if is_cohere and getattr(hf_config, "use_qk_norm", False):
            # A [heads, head_dim] weight per norm: reorder each head's dims like
            # q_proj and k_proj, then split by head like them.
            for hf_name, neox_name in (
                ("q_norm", "q_layernorm"),
                ("k_norm", "k_layernorm"),
            ):
                weight = hf_state_dict[
                    f"model.layers.{layer_num}.self_attn.{hf_name}.weight"
                ][:, rotary_halves_order(head_dim)]
                for i, chunk in enumerate(torch.chunk(weight, tp_ranks, dim=0)):
                    conv_state_dicts[i][
                        f"sequential.{layer_num+2}.attention.{neox_name}.weight"
                    ] = chunk.clone().detach()
        # --- mlp ---
        # Do SwiGLU weights...
        # w1...
        for i, (w1, w3) in enumerate(
            zip(
                torch.chunk(
                    hf_state_dict[f"model.layers.{layer_num}.mlp.gate_proj.weight"],
                    tp_ranks,
                    dim=0,
                ),
                torch.chunk(
                    hf_state_dict[f"model.layers.{layer_num}.mlp.up_proj.weight"],
                    tp_ranks,
                    dim=0,
                ),
            )
        ):
            conv_state_dicts[i][
                f"sequential.{layer_num+2}.mlp.linear1.weight"
            ] = torch.cat([w3.clone().detach(), w1.clone().detach()], dim=0)
        print(
            f"model.layers.{layer_num}.mlp.gate_proj.weight",
            hf_state_dict[f"model.layers.{layer_num}.mlp.gate_proj.weight"].shape,
            f"model.layers.{layer_num}.mlp.up_proj.weight",
            hf_state_dict[f"model.layers.{layer_num}.mlp.up_proj.weight"].shape,
            f"sequential.{layer_num+2}.mlp.w3.weight",
            conv_state_dicts[0][f"sequential.{layer_num+2}.mlp.linear1.weight"].shape,
        )
        # w2 (output)...
        for i, chunk in enumerate(
            torch.chunk(
                hf_state_dict[f"model.layers.{layer_num}.mlp.down_proj.weight"],
                tp_ranks,
                dim=1,
            )
        ):
            conv_state_dicts[i][
                f"sequential.{layer_num+2}.mlp.linear2.weight"
            ] = chunk.clone().detach()
        print(
            f"model.layers.{layer_num}.mlp.down_proj.weight",
            hf_state_dict[f"model.layers.{layer_num}.mlp.down_proj.weight"].shape,
            f"sequential.{layer_num+2}.mlp.linear2.weight",
            conv_state_dicts[0][f"sequential.{layer_num+2}.mlp.linear2.weight"].shape,
        )
        # --- norm ---
        if is_cohere:
            # One bias-free LayerNorm feeds attention and the MLP (gpt_j_tied).
            # NeoX still builds and saves post_attention_layernorm, unused.
            norm_keys = {
                "input_layernorm.weight": "input_layernorm.weight",
                "post_attention_layernorm.weight": "input_layernorm.weight",
            }
        else:
            norm_keys = {
                "input_layernorm.scale": "input_layernorm.weight",
                "post_attention_layernorm.scale": "post_attention_layernorm.weight",
            }
        for i in range(tp_ranks):
            for neox_key, hf_key in norm_keys.items():
                conv_state_dicts[i][f"sequential.{layer_num+2}.{neox_key}"] = (
                    hf_state_dict[f"model.layers.{layer_num}.{hf_key}"].clone().detach()
                )

    # Get final ln/linear....
    index = hf_config.num_hidden_layers + 3
    # LayerNorm (Cohere) or RMSNorm weight
    norm_key = "norm.weight" if is_cohere else "norm.scale"
    for i in range(tp_ranks):
        conv_state_dicts[i][f"sequential.{index}.{norm_key}"] = (
            hf_state_dict["model.norm.weight"].clone().detach()
        )
    # Tied models reuse the embedding as the output layer
    if hf_config.tie_word_embeddings:
        return conv_state_dicts
    index += 1
    # do output...
    for i, chunk in enumerate(
        torch.chunk(hf_state_dict["lm_head.weight"], tp_ranks, dim=0)
    ):
        conv_state_dicts[i][
            f"sequential.{index}.final_linear.weight"
        ] = chunk.clone().detach()
    print(
        "lm_head.weight",
        hf_state_dict["lm_head.weight"].shape,
        f"sequential.{index}.final_linear.weight",
        conv_state_dicts[0][f"sequential.{index}.final_linear.weight"].shape,
    )
    return conv_state_dicts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tp", type=int, default=1, help="Number of tensor parallelism ranks"
    )
    parser.add_argument(
        "--pp", type=int, default=0, help="Number of pipeline parallelism stages"
    )
    parser.add_argument("--model", type=str, default="gpt2", help="HF model name")
    parser.add_argument(
        "--model_path", type=str, default=None, help="Path to save model"
    )
    args = parser.parse_args()
    assert args.pp == 0, "Pipeline parallelism not supported yet"
    tokenizer = AutoTokenizer.from_pretrained(args.model).save_pretrained(
        args.model_path + "/tokenizer"
    )
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype="auto")
    state_dict = model.state_dict()
    for key in state_dict.keys():
        print(key, state_dict[key].shape)
    os.makedirs(args.model_path, exist_ok=True)
    # Setup model directory...
    os.makedirs(f"{args.model_path}/0", exist_ok=True)
    # Save the latest file so neox can figure out where to grab the weights...
    with open(f"{args.model_path}/latest", "w") as f:
        f.write("0")
    # Convert the model...
    tp_state_dicts = convert_model(state_dict, model.model.config, args.tp)
    for i in range(args.tp):
        torch.save(
            {
                "dp_world_size": 1,
                "mp_world_size": args.tp,
                "optimizer": {},
                "global_steps": 1,
                "skipped_steps": 1,
                "iteration": 1,
                "module": tp_state_dicts[i],
            },
            f"{args.model_path}/0/mp_rank_{i:02d}_model_states.pt",
        )
