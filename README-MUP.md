# μP and CompleteP

μP ([Tensor Programs V](https://arxiv.org/abs/2203.03466)) scales initialization, forward multipliers and learning rates with model width, so hyperparameters tuned on a narrow base model transfer to wider models. CompleteP ([arXiv:2505.01618](https://arxiv.org/abs/2505.01618)) also scales them with depth. NeoX implements both directly. It no longer uses the `mup` package or base shapes files.

## Configuration

```
"parameterization": "mup",      # "sp" (the default), "mup" or "completep"
"mup_base_hidden_size": 256,    # hidden size of the base model you tune

# CompleteP also needs the base depth
# "mup_base_num_layers": 8,
# "completep_alpha": 1.0,       # 1.0 is CompleteP, 0.5 is depth-μP
```

`mup_attn_temp`, `mup_output_temp`, `mup_embedding_mult` and `mup_rp_embedding_mult` are multipliers to tune on the base model. `mup_independent_weight_decay` scales the weight decay of hidden weight matrices so that the product of learning rate and weight decay stays constant across width. [configs/neox_arguments.md](configs/neox_arguments.md) describes each option.

## Coordinate check

Set `coord_check: true` and run once. NeoX trains models of six widths, from 8 to 256 times `num_attention_heads`, for four steps each. It writes the mean absolute output of every module at every step to `coord_check.<rank>.csv` and exits. Under μP, each module's values stay about the same across widths. Under `sp`, they grow with width.

## Hyperparameter transfer

1. Tune the learning rate and the multipliers on the base model, whose `hidden_size` equals `mup_base_hidden_size`. For CompleteP, its `num_layers` also equals `mup_base_num_layers`.
2. Keep those values and the `mup_base_*` options, and set `hidden_size` and `num_layers` to the target model's.
