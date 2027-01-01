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

import subprocess
from dataclasses import dataclass

try:
    from .template import NeoXArgsTemplate
except ImportError:
    from template import NeoXArgsTemplate

try:
    from typing import List, Literal, Union, Optional, Any
except ImportError:
    from typing_extensions import List, Literal, Union, Optional


ATTENTION_TYPE_CHOICES = [
    "global",
    "gmlp",
    "amlp",
    "flash",
    "rwkv",
    "mamba",
]


def normalize_attention_bias(value):
    if isinstance(value, bool):
        return "all" if value else "none"
    if isinstance(value, str) and value.lower() in ("all", "none", "qkv"):
        return value.lower()
    raise ValueError(
        f"Invalid use_bias_in_attn_linear={value!r}. Expected 'all', 'none', 'qkv', or a boolean."
    )


# Activations whose MLP splits its first projection into a gate and an up branch.
# Must match the is_gated flag of megatron.model.activations.get_activation.
GATED_ACTIVATIONS = frozenset(("geglu", "gegelu", "reglu", "bilinear", "swiglu", "glu"))


def _round_up(value, multiple):
    return multiple * ((value + multiple - 1) // multiple)


def resolve_mlp_widths(
    hidden_size,
    intermediate_size=None,
    expansion_factor=None,
    multiple_of=1,
    gated=False,
    mode="legacy",
):
    """
    Return (up_width, branch_width) for a dense ParallelMLP.

    up_width is the output width of the first projection, which a gated MLP
    fuses from its gate and up branches. branch_width is the input width of the
    down projection, i.e. what Hugging Face and Megatron-LM configs call the
    intermediate size. A gated MLP has up_width == 2 * branch_width, and an
    ungated one has up_width == branch_width.

    See NeoXArgsModel.intermediate_size_mode for the two modes.
    """
    if intermediate_size and expansion_factor:
        raise ValueError("Set either intermediate_size or expansion_factor, not both.")
    if multiple_of < 1:
        raise ValueError(f"mlp_multiple_of must be at least 1, got {multiple_of}.")

    def derived_width():
        if expansion_factor:
            return int(expansion_factor * hidden_size)
        return 4 * hidden_size

    if mode == "exact":
        if intermediate_size:
            if intermediate_size % multiple_of:
                raise ValueError(
                    f"intermediate_size={intermediate_size} must be a multiple of "
                    f"mlp_multiple_of={multiple_of} when "
                    "intermediate_size_mode is 'exact'."
                )
            branch_width = intermediate_size
        else:
            branch_width = derived_width()
            if gated:
                # Keep the parameter count of an ungated MLP of the derived width
                branch_width = int(2 * branch_width / 3)
            branch_width = _round_up(branch_width, multiple_of)
        return (2 * branch_width if gated else branch_width), branch_width

    if mode != "legacy":
        raise ValueError(
            f"Invalid intermediate_size_mode={mode!r}; expected 'legacy' or 'exact'."
        )

    # The original NeoX sizing, kept so existing configs and checkpoints keep
    # their shapes. For gated activations it scales the width by 2/3 and splits
    # the result between the two branches.
    up_width = intermediate_size or derived_width()
    branch_width = up_width
    if gated:
        up_width = int(up_width * 2 / 3)
        branch_width = up_width // 2
    up_width = _round_up(up_width, 2 * multiple_of)
    branch_width = _round_up(branch_width, multiple_of)
    if up_width != (2 * branch_width if gated else branch_width):
        raise ValueError(
            f"Legacy MLP sizing gives a first projection {up_width} wide but a "
            f"down projection {branch_width} wide, so the MLP cannot run. Set "
            "intermediate_size_mode to 'exact' and intermediate_size to the "
            "width of each MLP branch."
        )
    return up_width, branch_width


def get_git_commit_hash():
    """Gets the git commit hash of your current repo (if it exists)"""
    try:
        git_hash = subprocess.check_output(["git", "describe", "--always"]).strip()
        git_hash = git_hash.decode()
    except (subprocess.CalledProcessError, FileNotFoundError):
        git_hash = None
    return git_hash


@dataclass
class NeoXArgsParallelism(NeoXArgsTemplate):
    """
    Parallelism Arguments
    """

    pipe_parallel_size: int = 0
    """
    Number of pipeline parallel stages. Disable with 0.
    """

    model_parallel_size: int = 1
    """
    Size of the model parallelism.
    """

    pipe_partition_method: str = "type:transformer|mlp"
    """
    method used to distribute model layers across pipeline stages. Choose from "parameters", which balances the number
    of parameters on each pipeline stage, "uniform", which naively balances the number of layers per stage, or
    "type:[regex]", which balances layers whose class names match [regex]
    """

    world_size: int = None
    """
    Total world size (i.e number of gpus in cluster). Configured post-launch using distributed launcher
    """

    is_pipe_parallel: bool = False
    """
    flag to determine whether pipeline parallelism is on - shouldn't be set by user, is automatically determined
    according to pipeline parallel size.
    """

    sequence_parallel: bool = False
    """
    flag to determine whether Megatron-style Sequence Parallelism (https://arxiv.org/abs/2205.05198)
    (Layernorm inputs and activations are sharded across model parallel group) will be used. Has no effect when model_parallel_size is 1.
    **Set by user, in contrast to neox_args.is_pipe_parallel.**
    """


@dataclass
class NeoXArgsModel(NeoXArgsTemplate):
    """
    Model Arguments
    """

    precision: Literal["fp16", "fp32", "bfloat16"] = None
    """
    Numerical precision used for training. Supported values are fp16, fp32, and
    bfloat16. When omitted, fp16.enabled or bf16.enabled can select the precision.
    """

    num_layers: int = None
    """
    Number of transformer layers.
    """

    hidden_size: int = None
    """
    Transformer hidden size.
    """

    intermediate_size: int = None
    """
    Transformer intermediate size. Default = 4h. For gated MLP activations,
    intermediate_size_mode sets how it maps to the MLP's projection widths.
    """

    intermediate_size_mode: Literal["legacy", "exact"] = "legacy"
    """
    How the MLP width is set from intermediate_size.

    "exact": intermediate_size is the width of each MLP branch, as in Hugging
    Face and Megatron-LM configs. A gated activation such as swiglu gets a
    fused gate/up projection with 2 * intermediate_size outputs and a down
    projection with intermediate_size inputs. intermediate_size must be a
    multiple of mlp_multiple_of. Without intermediate_size, the width is
    expansion_factor * hidden_size (default 4 * hidden_size), scaled by 2/3 for
    gated activations to keep the parameter count of an ungated MLP, then
    rounded up to a multiple of mlp_multiple_of.

    "legacy": the original NeoX sizing, kept so existing configs resume from
    their checkpoints. For gated activations the width is scaled by 2/3 even
    when intermediate_size is set, and split between the gate and up branches,
    so each branch is about a third of intermediate_size. With
    te_layernorm_mlp, Transformer Engine uses intermediate_size (or the
    unscaled default) as the branch width instead.
    """

    mlp_multiple_of: int = 1
    """
    Round MLP widths up to a multiple of this value. With
    intermediate_size_mode "exact", an explicit intermediate_size is not
    rounded and must already be a multiple of it.
    """

    expansion_factor: float = None
    """
    Transformer intermediate size. Default = 4
    """

    num_attention_heads: int = None
    """
    Number of transformer attention heads.

    If num_kv_heads is set, will control only number of query heads.
    """

    head_dim: Optional[int] = None
    """
    Width of each query, key, and value attention head. Defaults to hidden_size / num_attention_heads.
    """

    num_kv_heads: int = None
    """
    Number of transformer key/value attention heads.

    If set to None or the same value as num_attention_heads, will perform multi-head attention (MHA).
    If set to < num_attention_heads but > 1, will perform grouped-query attention (GQA) (https://arxiv.org/pdf/2305.13245.pdf)
    If set to 1, will perform multi-query attention.

    Must be < num_attention_heads and divide num_attention_heads evenly.
    """

    seq_length: int = None
    """
    Maximum sequence length to process.
    """

    sliding_window_width: int = None
    """
    Number of earlier tokens each token attends to in sliding window attention. HF's
    `sliding_window` also counts the current token, so it is this value plus one.
    """

    max_position_embeddings: int = None
    """
    Maximum number of position embeddings to use. This is the size of position embedding.
    """

    norm: Literal[
        "layernorm",
        "rmsnorm",
        "non_parametric_layernorm",
        "non_parametric_rmsnorm",
        "scalenorm",
        "te_rmsnorm",
        "te_layernorm",
    ] = "layernorm"
    """
    Normalization layer to use. Choose from "layernorm", "rmsnorm", "non_parametric_layernorm", "non_parametric_rmsnorm", "scalenorm", "te_rmsnorm", "te_layernorm".
    The non-parametric variants have no learned weight or bias.
    """

    layernorm_fusion: bool = False
    """
    Use the fused layer norm kernel when `norm`, `qk_norm` or `v_norm` is `layernorm`.
    """

    rmsnorm_fusion: bool = False
    """
    Use the fused RMS norm kernel when `norm`, `qk_norm` or `v_norm` is `rmsnorm`.
    """

    use_qk_norm: bool = False
    """
    Use QK Normalization
    """

    qk_norm: Literal[
        "layernorm",
        "rmsnorm",
        "non_parametric_layernorm",
        "non_parametric_rmsnorm",
        "scalenorm",
        "te_rmsnorm",
        "te_layernorm",
    ] = None
    """
    Normalization to use for Q and K. When unset, this inherits `norm`, so Q/K
    normalization uses the same normalization as the rest of the model. Set it
    explicitly to use a different Q/K normalization.
    """

    qk_norm_type: Literal["per_head", "across_heads"] = "per_head"
    """
    How to apply QK Normalization when `use_qk_norm` is set. Choose from:
        - "per_head": normalize each head independently over the head dimension,
          i.e. over [*, H] (Qwen3 / Megatron-core / TorchTitan style). Works for
          both MHA and GQA.
        - "across_heads": normalize over all heads jointly, i.e. over [*, N, H]
          (OLMo2 style). Under tensor parallelism this is rank-local by default;
          enable `qk_norm_across_tp` to compute the normalization statistics
          over the full TP-sharded Q/K projections. For GQA the query and key
          projections have different numbers of heads (N vs. KV heads), so
          `qk_norm_separate` must be enabled to construct separate query/key
          norms with differently sized parameters.
    """

    qk_norm_across_tp: bool = False
    """
    Compute full-projection Q and K normalization statistics across
    tensor-parallel ranks when `qk_norm_type` is "across_heads". Q and K
    statistics are packed into one tensor and reduced with a single
    model-parallel all-reduce in forward (with the corresponding autograd
    reduction in backward), then Q and K are normalized independently. RMSNorm
    and ScaleNorm reduce sums of squares; LayerNorm variants reduce sums and sums
    of squares. The default False preserves rank-local normalization. Requires
    `use_qk_norm`. Fused and Transformer Engine Q/K norms are not supported with
    this flag because their kernels compute statistics internally; select a
    native `qk_norm`, disable norm fusion, or leave this flag disabled.
    """

    qk_norm_separate: bool = False
    """
    Use separate (independently learned) norms for the query and key projections
    when `use_qk_norm` is set. When False, query and key share a single norm.
    GQA/MQA with "across_heads" QK normalization requires this to be True because
    the query and key norm parameter shapes differ; otherwise an error is raised.
    """

    use_v_norm: bool = False
    """
    Normalize the attention values right after the V projection, the way
    `use_qk_norm` normalizes queries and keys (e.g. Gemma 4). V is normalized
    before it is written to the KV cache. Not supported with `te_mha` /
    `te_fp8_mha`.
    """

    v_norm: Literal[
        "layernorm",
        "rmsnorm",
        "non_parametric_layernorm",
        "non_parametric_rmsnorm",
        "scalenorm",
        "te_rmsnorm",
        "te_layernorm",
    ] = None
    """
    Normalization to use for V. When unset, this inherits `norm`, as `qk_norm`
    does. It does not have to match the Q/K normalization; Gemma 4, for example,
    uses "non_parametric_rmsnorm" for V alongside a learned RMSNorm for Q/K.
    Requires `use_v_norm`.
    """

    v_norm_type: Literal["per_head", "across_heads"] = "per_head"
    """
    How to apply V Normalization when `use_v_norm` is set. Choose from:
        - "per_head": normalize each head independently over the head dimension,
          i.e. over [*, H], with one set of norm weights shared by all heads.
        - "across_heads": normalize over all of this rank's KV heads jointly,
          i.e. over [*, N_kv * H]. Under tensor parallelism this is rank-local
          by default; enable `v_norm_across_tp` to compute the normalization
          statistics over the full TP-sharded V projection.
    """

    v_norm_across_tp: bool = False
    """
    Compute full-projection V normalization statistics across tensor-parallel
    ranks when `v_norm_type` is "across_heads", like `qk_norm_across_tp` does
    for Q and K. Requires `use_v_norm`. Fused and Transformer Engine V norms are
    not supported with this flag because their kernels compute statistics
    internally; select a native `v_norm`, disable norm fusion, or leave this
    flag disabled.
    """

    layernorm_epsilon: float = 1.0e-5
    """
    Layer norm epsilon.
    """

    rms_norm_epsilon: float = 1.0e-8
    """
    Root mean squared norm epsilon
    """

    scalenorm_epsilon: float = 1.0e-8
    """
    Scalenorm epsilon
    """

    pos_emb: Literal[
        "learned", "rotary", "sinusoidal", "rpe", "alibi", "none"
    ] = "learned"
    """
    Type of positional embedding to use - choose from 'learned', 'rotary', 'sinusoidal', 'rpe', 'none'
    """

    rpe_num_buckets: int = 32
    """
    T5 relative positional encoding number of buckets, default 32.
    """

    rpe_max_distance: int = 128
    """
    T5 relative positional encoding max distance, default 128.
    """

    opt_pos_emb_offset: int = 0
    """
    Learned position embedding offset (only used by OPT, where it should be set to 2).
    """

    no_weight_tying: bool = False
    """
    Disables weight tying between embedding weights and final Linear layer
    """

    attention_config: list = None

    """
    Attention configuration for gpt-neox

    The first item in the list specifies the attention type(s), and should be a list of strings. The second item
    specifies the number of times to repeat those attention types in the full list.

    attention type choices:  [global, "gmlp", "amlp", "flash", "mamba", "rwkv"]

    So a 12 layer network with only global attention could be specified like:
        [[[`global`], 12]]

    or a 12 layer network with alternating global / flash like:
        [[[`global`, `flash`], 6]]

    If none is specified, this defaults to
        [[[`global`], n_layers]]
    """

    num_unique_layers: int = None
    """
    Number of unique transformer layers. num-layers should be divisible by this value. Currently only has an effect when pipe_parallel_size=0.
    """

    param_sharing_style: str = "grouped"
    """
    Ordering of the shared parameters. For example, for a num-layers=4 and --num-unique-layers=2, we will have the following ordering for two unique layers 1 and 2-: grouped: [1, 2, 1, 2] and spaced: [1, 1, 2, 2].
    """

    make_vocab_size_divisible_by: int = 128
    """
    Pad the vocab size to be divisible by this value. This is added for computational efficiency reasons.
    """

    activation: Literal[
        "gelu",
        "geglu",
        "relu",
        "softsign",
        "swish",
        "mish",
        "silu",
        "reglu",
        "swiglu",
        "bilinear",
        "glu",
        "gegelu",
        "squared_relu",
    ] = "gelu"
    """
    Activation function to use - choose from ["gelu", "geglu", "relu", "softsign", "swish", "mish", "silu", "reglu", "swiglu", "bilinear", "glu", "gegelu", "squared_relu"]

    "gegelu" is Phi-3-small's gated activation, quick_gelu(gate) * (x + 1), with optional clamping set by gegelu_limit.
    """

    use_flashattn_swiglu: bool = False
    """
    Use flash attention's version of swiglu
    """

    gegelu_limit: float = None
    """
    Clamping bound for activation="gegelu" (Phi-3-small uses 20). The gate half is clamped to at most gegelu_limit and the linear half to [-gegelu_limit, gegelu_limit]; infinite values are left unclamped. None (the default) disables clamping. Must be positive, and can only be set with activation="gegelu".
    """

    scaled_upper_triang_masked_softmax_fusion: bool = False
    """
    Enable fusion of query_key_value_scaling time (upper diagonal) masking and softmax.
    """

    scaled_masked_softmax_fusion: bool = False
    """
    Enable fusion of query_key_value_scaling general masking and softmax.
    """

    bias_gelu_fusion: bool = False
    """
    Fuse the MLP bias addition with GELU. Requires ``use_bias_in_mlp=True``.
    """

    bias_dropout_fusion: bool = False
    """
    Enable bias and dropout fusion.
    """

    rope_fusion: bool = False
    """
    Enable rotary embedding fusion.
    """

    fused_kernels_build_path: Optional[str] = None
    """
    Optional override for the fused kernels build directory. If unset, defaults to `megatron/fused_kernels/build` relative to the package.
    """

    fp16_lm_cross_entropy: bool = False
    """
    Move the cross entropy unreduced loss calculation for lm head to fp16.
    With a nonzero z_loss, training computes it in fp32.
    """

    cross_entropy_fusion: bool = False
    """
    Fuse vocabulary-parallel cross entropy operations and reduce its tensor-parallel collectives from three to two.
    """

    init_method_std: float = 0.02
    """
    Standard deviation of the zero mean normal distribution used for weight initialization.
    """

    init_truncation: float = None
    """
    Truncate normal inits at +/- init_truncation standard deviations. OLMo uses 3.
    """

    apply_query_key_layer_scaling: bool = False
    """
    Scale Q * K^T by 1 / layer-number. If this flag is set, then it will automatically set attention-softmax-in-fp32 to true
    """

    use_cpu_initialization: bool = False
    """
    If set, affine parallel weights initialization uses CPU
    """

    attention_softmax_in_fp32: bool = False
    """
    Run attention masking and softmax in fp32.
    """

    attn_softmax_clipping: bool = False
    """
    Apply soft_clip to attention probabilities using
    ``clip((zeta - gamma) * softmax(logits) + gamma, 0, 1)``. This is supported
    by global attention and aMLP tiny attention, but not by Flash or Transformer
    Engine. When false, the zeta and gamma arguments are ignored.
    """

    attn_softmax_clipping_zeta: float = 1.03
    """
    Upper stretch bound for attention softmax clipping. Must be at least 1.0.
    The soft_clip experiments in https://arxiv.org/abs/2410.16682 use 1.03.
    This argument is only used when ``attn_softmax_clipping`` is true.
    """

    attn_softmax_clipping_gamma: float = -0.03
    """
    Lower stretch bound for attention softmax clipping. Must be at most 0.0.
    The soft_clip experiments in https://arxiv.org/abs/2410.16682 use -0.03.
    This argument is only used when ``attn_softmax_clipping`` is true.
    """

    rotary_pct: float = 1.0
    """
    Fraction of each attention head dimension to apply rotary positional embedding to.
    """

    rotary_proportional: bool = False
    """
    With partial RoPE (0 < rotary_pct < 1), space the rotary frequencies as for a full head
    instead of the rotated width, so the rotated dimensions keep the full head's highest frequencies.
    """

    rotary_emb_base: int = 10000
    """
    Base for rotary positional embedding
    """

    rope_scaling: dict = None
    """
    RoPE frequency scaling, written as in a HF config.json, e.g.
    {"rope_type": "linear", "factor": 4.0} or {"rope_type": "llama3", "factor": 8.0,
    "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}.
    None uses plain RoPE.
    """

    rotary_save_freqs_buffer: bool = False
    """
    Used to control whether the `inv_freqs` buffer in rotary embeddings
    will be stored in checkpoints (persistent=True) or not.

    Defaults to false, but is left configurable to maintain backward-compatibility
    with GPT-NeoX checkpoints that were trained with this flag.
    """

    init_method: Literal[
        "normal",
        "scaled_normal",
        "orthogonal",
        "scaled_orthogonal",
        "xavier_uniform",
        "xavier_normal",
        "wang_init",
        "small_init",
        "single_residual_scaled_normal",
        "fan_in",
    ] = "normal"
    """
    Init function used on embeddings, the readout, and the input weights of each layer.
    "fan_in" uses std = fan_in ** -0.5 from each weight's full input dimension.
    """

    output_layer_init_method: Literal[
        "normal",
        "scaled_normal",
        "orthogonal",
        "scaled_orthogonal",
        "xavier_uniform",
        "xavier_normal",
        "wang_init",
        "small_init",
        "single_residual_scaled_normal",
        "fan_in",
        "layer_scaled_normal",
        "zero",
    ] = "scaled_normal"
    """
    Init function used on the output weights of each layer, which write to the residual stream.
    "layer_scaled_normal" uses std = init_method_std / sqrt(2 * (layer_number + 1)).
    "zero" initializes them to zero.
    """

    gmlp_attn_dim: int = 64
    """
    the dimension of the single head self attention in gmlp model (not used in gpt models).
    If None - gmlp model doesn't use attention.
    """

    gpt_j_residual: bool = False
    """
    If false, we use the conventional residual path:
      x = x + attn(ln1(x))
      x = x + mlp(ln2(x))
    Otherwise, we use the residual path from GPT-J, which offers a slight speedup:
      x = ln(x)
      x = x + attn(x) + mlp(x)
    """

    gpt_j_tied: bool = False
    """
    If false, we use
      x = x + attn(ln1(x)) + mlp(ln2(x))
    Otherwise, we tie the layer norms
      y = ln(x)
      x = x + attn(y) + mlp(y)
    """

    residual_stream_multiplier: float = 1.0
    """
    Multiply the residual stream by this value at each residual add in transformer layers:
      x = residual_stream_multiplier * x + residual_branch_multiplier * branch(x)
    """

    residual_branch_multiplier: float = 1.0
    """
    Multiply the attention and MLP outputs, including their biases, by this value before each
    residual add in transformer layers (see residual_stream_multiplier). Under completep it also
    multiplies the depth multiplier. Granite's HF residual_multiplier maps to this.
    """

    use_bias_in_norms: bool = True
    """
    If false, norms (e.g. LayerNorm) will not have bias terms
    """
    use_bias_in_attn_linear: Literal["all", "none", "qkv"] = "all"
    """
    Which attention linear layers have bias terms:
    "all": the fused Q/K/V projection and the attention output projection;
    "none": neither;
    "qkv": the Q/K/V projection only (e.g. Qwen 1 through Qwen 2.5).
    For backward compatibility, true and false are accepted and mean "all" and "none".
    """
    use_bias_in_mlp: bool = True
    """
    If false, mlps will not have bias terms
    """
    use_bias_in_output_layer: bool = False
    """
    Add a bias to the output layer (LM head), as in Phi-2 and GPT-J. Requires no_weight_tying=True.
    Under mup and completep the bias is not scaled with width.
    """

    soft_prompt_tuning: dict = None
    """
    Dictionary configuring the soft prompt tuning parameters.
    If enabled, will train *only* the soft prompt, and freezes the rest of the model.
    parameters in the dict are:
        'enabled': bool = True # enables soft prompting
        'n_tokens': int = 10 # length of the soft prompt in tokens
        'init_string': str = '' # if provided, initialize the soft prompt with the word embeddings of this string
        'init_range': float = 0.5 # if no init string is provided, initialize the soft prompt with a uniform distribution between -init_range and init_rang
    """

    mamba_selective_scan_fusion: bool = False
    """
    Enable fused kernels for Mamba selective scan.
    """

    mamba_causal_conv_fusion: bool = False
    """
    Enable fused kernels for Mamba causal Conv1d.
    """

    mamba_inner_func_fusion: bool = False
    """
    Enable fused inner operator for Mamba. (Supersedes conv. and selective scan fusion flags, requires each of those kernels to be installed.)
    """

    mamba_selective_fp32_params: bool = True
    """
    Keep selected parameters in fp32 for Mamba (A and D).
    Requires https://github.com/EleutherAI/DeeperSpeed/pull/61 .
    """

    mamba_use_bias_in_conv: bool = True
    """
    If false, conv1d in mamba block will not have bias term
    """

    mamba_use_bias_in_linears: bool = False
    """
    Enable bias terms in mamba block up- and down- projections (in_proj and out_proj).
    """

    # Output layer parallelism over the hidden dim is currently broken (https://github.com/EleutherAI/gpt-neox/issues/905)
    output_layer_parallelism: Literal["column"] = "column"

    """
    Parameter controlling whether the output layer is parallelized over the hidden dim (row) or the vocab dim (column)
    """

    serve_model_weights: bool = False
    """
    If true, serve model weight pointers over a socket connection
    """

    weight_server_port: Union[int, List[int]] = 6000
    """
    Port(s) to serve model weights over
    If an integer is provided, the port for each GPU will be 6000 + global rank
    If a list is provided, the ports will be used in order, e.g. rank0 will be weight_server_port[0]
    """

    online_dataserver_ips: Union[str, List[str]] = "localhost"
    """
    ip addresses to connect to for online data serving, defaults to localhost
    """

    online_dataserver_ports: Union[int, List[int]] = 10000
    """
    Port(s) to connect to for online data serving, defaults to 10000
    """

    te_columnparallel: bool = False
    """
    Use TransformerEngine for RowParallelLinear layer.
    """

    te_rowparallel: bool = False
    """
    Use TransformerEngine for ColumnParallelLinear layer.
    """

    te_layernorm_mlp: bool = False
    """
    Use TransformerEngine's LayerNormMLP for dense MLP layers. MoE layers keep a separate
    post-attention norm.
    """

    te_mha: bool = False
    """
    Use TransformerEngine for MultiheadAttention layer.
    """

    te_fp8_format: Literal["e4m3", "hybrid"] = "hybrid"
    """
    Controls the FP8 data format used during forward and backward pass by TransformerEngine.
    Hybrid uses E4M3 during forward pass, E5M2 during backward pass.
    """

    te_fp8_wgrad: bool = True
    """
    When set to False, override FP8 config options and do the wgrad computation
    in higher precision.
    """

    te_fp8_amax_history_len: int = 1
    """
    The length of the amax history window used for scaling factor computation.
    """

    te_fp8_amax_compute_algo: str = "most_recent"
    """
    Algorithm used for choosing the `amax` value for the scaling factor computation. There are 2
    predefined choices: `max` chooses the largest `amax` in the history window, while `most_recent`
    always chooses the most recently seen value.
    """

    te_fp8_margin: int = 0
    """
    Margin for the scaling factor computation.
    """

    te_fp8_mha: bool = False
    """
    When set to True, use the FP8 implementation of Multi Head Attention.
    """

    dim_att: int = None
    """
    Total dimension of the attention mechanism for RWKV. If not set, defaults to hidden_size.
    """

    head_size: int = None
    """
    Size of each attention head for RWKV. Calculated as dim_att // num_attention_heads.
    """

    ffn_dim: int = None
    """
    Dimension of the feed-forward network for RWKV. If not set, calculated based on hidden_size and expansion_factor.
    """


@dataclass
class NeoXArgsOptimizer(NeoXArgsTemplate):
    """
    Optimizer Arguments
    """

    optimizer_type: Literal[
        "adam",
        "onebitadam",
        "cpu_adam",
        "cpu_torch_adam",
        "sm3",
        "madgrad_wd",
        "sgd",
        "lion",
    ] = "adam"
    """
    Type of optimizer to use. Choose from ['adam', 'onebitadam', 'cpu_adam', 'cpu_torch_adam', 'sm3', 'madgrad_wd', 'sgd', 'lion']
    NOTE: sgd will use MuSGD from Mup. Mup must be enabled for this optimizer.
    """

    use_bnb_optimizer: bool = False
    """
    Whether to enable the bitsandbytes optimizers
    """

    zero_stage: Union[int, List[int], Literal["all"]] = None
    """
    Zero Optimizer stage
    """

    lr: float = None
    """
    Max Learning rate during training
    """


@dataclass
class NeoXArgsLRScheduler(NeoXArgsTemplate):
    """
    LR Scheduler Arguments
    """

    lr_decay_style: Literal[
        "constant", "linear", "cosine", "exponential", "wsd"
    ] = "linear"
    """
    Learning rate decay function. Choose from 'constant', 'linear', 'cosine', 'exponential', 'wsd'.
    'wsd' implements the Warmup-Stable-Decay schedule from the MiniCPM paper
    (https://arxiv.org/abs/2404.06395): linear warmup, constant LR, then cosine decay.
    """

    lr_decay_iters: int = None
    """
    Number of iterations to decay learning rate over, If None defaults to
    --train-iters or the equivalent inferred valued from train_epochs.
    """

    lr_decay_fraction: float = None
    """
    Effective fraction of training over which to decay lr, overrides lr_decay_iters, useful when specifying train_epochs
    """

    min_lr: float = 0.0
    """
    Minimum value for learning rate. The scheduler clips values below this threshold.
    """

    warmup: float = 0.01
    """
    Percentage of total iterations to warmup on (.01 = 1 percent of all training iters).
    """

    wsd_decay_ratio: float = 0.1
    """
    Fraction of the iterations after warmup spent in the final cosine decay to min_lr
    when lr_decay_style is 'wsd'.
    """

    override_lr_scheduler: bool = False
    """
    Reset the values of the scheduler (learning rate,warmup iterations, minimum learning rate, maximum number of iterations, and decay style from input arguments and ignore values from checkpoints. Note that all the above values will be reset.
    """

    use_checkpoint_lr_scheduler: bool = False
    """
    Use checkpoint to set the values of the scheduler (learning rate, warmup iterations, minimum learning rate, maximum number of iterations, and decay style from checkpoint and ignore input arguments.
    """


@dataclass
class NeoXArgsLogging(NeoXArgsTemplate):
    """
    Logging Arguments
    """

    ### BEGIN WANDB ARGS ###
    use_wandb: bool = None
    """Flag indicating if wandb is to be used."""

    wandb_group: str = None
    """Weights and Biases group name - used to group together "runs"."""

    wandb_run_name: str = None
    """Weights and Biases run name for the current experiment"""

    wandb_team: str = None
    """Team name for Weights and Biases."""

    wandb_project: str = "neox"
    """wandb project name"""

    wandb_host: str = "https://api.wandb.ai"
    """url of the wandb host"""

    wandb_init_all_ranks: bool = False
    """Initialize wandb on all ranks."""
    ### END WANDB ARGS ###

    git_hash: str = get_git_commit_hash()
    """current git hash of repository"""

    log_dir: str = None
    """
    Directory to save logs to.
    """

    quiet: bool = False
    """
    Skip the argument printout at launch and only show DeepSpeed warnings and errors.
    """

    ### BEGIN TENSORBOARD ARGS ###
    tensorboard_writer = None
    """
    initialized tensorboard writer
    """

    tensorboard_dir: str = None
    """
    Write TensorBoard logs to this directory.
    """
    ### END TENSORBOARD ARGS ###

    ### BEGIN COMET ARGS ###
    use_comet: bool = None
    """Flag indicating if comet is to be used."""

    comet_workspace: Optional[str] = None
    """
    Comet workspace name, if not configured Comet Experiments will be created in the user configured default workspace.
    """

    comet_project: Optional[str] = None
    """
    Comet project name, if not configured Comet Experiments will be created in the Uncategorized Experiments project.
    """

    comet_experiment_name: Optional[str] = None
    """
    Custom name for the Comet experiment. If not provided, a random name is used.
    """

    comet_tags: Optional[list] = None
    """
    List of tags to attach to the created Comet Experiment.
    """

    comet_others: Optional[dict] = None
    """
    Custom metadata to attach to the created Comet Experiment.
    """

    comet_experiment: Any = None
    """
    Initialized comet experiment object used to log data
    """
    ### END COMET ARGS ###

    peak_theoretical_tflops: float = None
    """
    The peak hardware flops with which to compute MFU and HFU, in units of teraflops. Automatic detection is more trouble than it's worth, so this is left to the user. Helpful table listed at https://github.com/stas00/ml-engineering/tree/master/compute/accelerator#tflops-comparison-table
    """

    log_interval: int = 100
    """
    Interval between logging.
    """

    log_grad_pct_zeros: bool = False
    """
    Log the percentage of zeros for the gradient of each parameter to wandb / tensorboard (useful for debugging). Needs wandb_init_all_ranks set to True if using pipeline parallelism to log all ranks.
    """

    log_param_norm: bool = False
    """
    Log the frob norm of the parameters to wandb / tensorboard (useful for debugging). Needs wandb_init_all_ranks set to True if using pipeline parallelism to log all ranks.
    """

    log_grad_norm: bool = False
    """
    Log the frob norm of the gradients to wandb / tensorboard (useful for debugging).
    (N.B - this will only work with pp = 0 for now, as we don't have access to the gradients of the model because deepspeed.)
    """

    log_optimizer_states: bool = False
    """
    Log the frob norm of the optimizer states to wandb / tensorboard (useful for debugging).
    """

    log_gradient_noise_scale: bool = False
    """
    Whether to log the gradient noise scale when training (cf. https://arxiv.org/abs/1812.06162 for explanation)
    """

    gradient_noise_scale_n_batches: int = 5
    """
    Number of batches to accumulate gradients for in the gradient noise scale logger.
    """

    gradient_noise_scale_cpu_offload: bool = False
    """
    Whether to offload the buffered gradients to cpu when measuring gradient noise scale.
    """

    ### BEGIN PROFILING ARGS
    memory_profiling: bool = False
    """
    Whether to take a memory snapshot of the model. Useful for debugging memory issues.
    """

    memory_profiling_path: str = None
    """
    Path to save memory snapshot to.
    """

    profile: bool = False
    """
    Enable nsys and pytorch profiling. When using this option with nsys,
    nsys options should be directly specified in commandline.
    An example nsys commandline is
    ```
    nsys profile -s none -t nvtx,cuda -o <path/to/output_file>
    --force-overwrite true
    --capture-range=cudaProfilerApi
    --capture-range-end=stop
    ```
    """

    profile_step_start: int = 10
    """
    Step to start profiling at.
    """

    profile_step_stop: int = 12
    """
    Step to stop profiling at.
    """
    ### END PROFILING ARGS ###


@dataclass
class NeoXArgsOther(NeoXArgsTemplate):
    """
    Misc. Arguments
    """

    distributed_backend: str = "nccl"
    """
    Which backend to use for distributed training.
    """

    local_rank: int = None
    """
    local rank passed from distributed launcher.
    """

    rank: int = None
    """
    global rank of process being run (passed in via distributed launcher)
    """

    lazy_mpu_init: bool = False
    """
    If set to True, initialize_megatron() skips DDP initialization and returns function to complete it instead. Also turns on use-cpu-initialization flag. This is for external DDP manager.
    """

    eod_mask_loss: bool = False
    """
    Mask loss for the end of document tokens.
    """

    adlr_autoresume: bool = False
    """
    Enable auto-resume on adlr cluster.
    """

    adlr_autoresume_object = None
    """
    imported autoresume
    """

    adlr_autoresume_interval: int = 1000
    """
    Intervals over which check for auto-resume termination signal
    """

    seed: int = 1234
    """
    Random seed used for python, numpy, pytorch, and cuda.
    """

    onnx_safe: bool = False
    """
    Use workarounds for known problems with Torch ONNX exporter
    """

    deepscale_config: str = None
    """(Deprecated) deepscale json configuration file."""

    deepspeed_mpi: bool = False
    """
    Run via MPI, this will attempt to discover the necessary variables to initialize torch distributed from the MPI environment
    """

    deepspeed_slurm: bool = False
    """
    Run via SLURM, this will attempt to discover the necessary variables to initialize torch distributed from the SLURM environment
    """

    user_script: str = None
    """
    user script to be run
    """

    iteration: int = None
    """
    Set during training
    """

    do_train: bool = None
    """
    Set during training
    """

    do_valid: bool = None
    """
    Set during training
    """

    do_test: bool = None
    """
    Set during training
    """

    global_num_gpus: int = None
    """
    Set during launching
    """


@dataclass
class NeoXArgsTokenizer(NeoXArgsTemplate):
    """
    Tokenizer Arguments
    """

    tokenizer_type: Literal[
        "GPT2BPETokenizer",
        "HFTokenizer",
        "HFGPT2Tokenizer",
        "SPMTokenizer",
        "CharLevelTokenizer",
        "TiktokenTokenizer",
    ] = "GPT2BPETokenizer"
    """
    Type of tokenizer to use - should be one of ["GPT2BPETokenizer", "HFTokenizer", "HFGPT2Tokenizer", "SPMTokenizer", "CharLevelTokenizer", "TiktokenTokenizer"]
    """

    tokenizer_eod_token: str = None
    """
    End-of-document token for HFTokenizer and SPMTokenizer when the vocab has no "<|endoftext|>", e.g. "<|end_of_text|>" for Llama 3.
    """

    padded_vocab_size: int = None
    """
    Total (padded) vocabulary size of tokenizer. Configured after launching of training,
    as it's dependent on the parallelism size.
    """

    tokenizer = None
    """
    tokenizer object loaded into memory and accessible by other functions
    """


@dataclass
class NeoXArgsTraining(NeoXArgsTemplate):
    """
    Training Arguments
    """

    data_path: str = None
    """
    Path to combined dataset to split.
    """

    preserve_data_order: bool = False
    """
    Preserve source document and sample order for training, repeating that order each epoch.
    Requires dataset_impl='gpt2', pack_impl='packed', and a single training dataset.
    Validation and test datasets retain their default ordering. Ordered index maps are cached separately.
    """

    use_shared_fs: bool = True
    """
    Whether to use a shared filesystem for data loading. If False, local rank 0 on all nodes will preprocess the data,
    otherwise only global rank 0 will preprocess the data. This is implemented in megatron/data/gpt2_dataset.py::_build_index_mappings.
    """

    train_data_paths: list = None
    """
    List of paths to train datasets.
    """

    train_label_data_paths: list = None
    """
    List of paths to train label datasets (not shifted by 1 yet!).
    """

    train_reward_data_paths: list = None
    """
    List of paths to train reward datasets
    """

    test_data_paths: list = None
    """
    List of paths to test datasets.
    """

    test_label_data_paths: list = None
    """
    List of paths to test label datasets (not shifted by 1 yet!).
    """

    test_reward_data_paths: list = None
    """
    List of paths to test reward datasets
    """

    valid_data_paths: list = None
    """
    List of paths to validation datasets.
    """

    valid_label_data_paths: list = None
    """
    List of paths to validation label datasets (not shifted by 1 yet!).
    """

    valid_reward_data_paths: list = None
    """
    List of paths to validation reward datasets
    """

    valid_data_names: list = None
    """
    Optional names for validation dataset subsets when eval_loss_logging uses separate logging.
    Defaults to valid_0, valid_1, ...
    """

    test_data_names: list = None
    """
    Optional names for test dataset subsets when eval_loss_logging uses separate logging.
    Defaults to test_0, test_1, ...
    """

    pos_train_data_paths: list = None
    neg_train_data_paths: list = None
    """
    List of paths to positive and negative training datasets.
    """

    pos_train_label_data_paths: list = None
    neg_train_label_data_paths: list = None
    """
    List of paths to positive and negative training label datasets (not shifted by 1 yet!).
    """

    pos_valid_data_paths: list = None
    neg_valid_data_paths: list = None
    """
    List of paths to positive and negative validation datasets.
    """

    pos_valid_label_data_paths: list = None
    neg_valid_label_data_paths: list = None
    """
    List of paths to positive and negative validation label datasets (not shifted by 1 yet!).
    """

    pos_test_data_paths: list = None
    neg_test_data_paths: list = None
    """
    List of paths to positive and negative test datasets.
    """

    pos_test_label_data_paths: list = None
    neg_test_label_data_paths: list = None
    """
    List of paths to positive and negative test label datasets (not shifted by 1 yet!).
    """

    train_data_weights: list = None
    """
    List of 'weights' that decide how often to sample from each training dataset when blending datasets. If None, defaults to equal weighting.
    Should be a list the same length as `train_data_paths`
    """

    valid_data_weights: list = None
    """
    List of 'weights' that decide how often to sample from each validation dataset when blending datasets. If None, defaults to equal weighting.
    Should be a list the same length as `valid_data_paths`
    """

    test_data_weights: list = None
    """
    List of 'weights' that decide how often to sample from each test dataset when blending datasets. If None, defaults to equal weighting.
    Should be a list the same length as `test_data_paths`
    """

    eval_loss_logging: Literal[
        "blended", "separate", "blended_and_separate"
    ] = "blended"
    """
    Validation/test loss logging mode. "blended" preserves the historical blended metric;
    "separate" logs each validation/test subset independently; "blended_and_separate"
    logs each subset and synthesizes a blended metric from subset losses.
    """

    weight_by_num_documents: bool = False
    """
    If True, Builds dataset weights from a multinomial distribution over groups of data according to the number of
    documents in each group.

    WARNING: setting this to True will override any user provided weights

    We sample from a group according to the probability p(L) ∝ |L| ** α,
    where p(L) is the probability of sampling from a given group,
          |L| is the number of examples in that datapoint,
          and α is a coefficient that acts to upsample data from underrepresented groups

    Hence α (`alpha`) allows us to control how much to 'boost' the probability of training on low-resource groups.

    See https://arxiv.org/abs/1911.02116 for more details
    """

    weighted_sampler_alpha: float = 1.0
    """
    Alpha value for `weight_by_num_documents`. Only has an effect if `weight_by_num_documents` = True.

    when alpha = 1, the probability of sampling from a given group = n_samples / total_samples
    as alpha -> 0, the probability of sampling from all groups becomes equal, and number of documents has no effect
    as alpha -> inf, the probability of sampling from the groups with *the most samples* -> 1
    """

    data_impl: Literal["infer", "mmap", "cached"] = "infer"
    """
    Implementation of indexed datasets, can be one of "infer", "cached", or "mmap"
    """

    pack_impl: Literal["packed", "pack_until_overflow", "unpacked"] = "packed"
    """
    Packing implementation, can be one of "packed", "pack_until_overflow", or "unpacked".

    warning: pack_until_overflow is very naive and will likely have issues with pretraining scale datasets
    """

    inter_document_attention_masking: bool = False
    """
    Prevent tokens in packed gpt2 dataset samples from attending across document
    boundaries, and restart position ids at each boundary. Requires flash attention
    in every layer or te_mha.
    """

    dataset_impl: Literal["gpt2", "pairwise", "online"] = "gpt2"
    """
    Dataset implementation, can be one of "gpt2", "pairwise", or "online"
    """

    train_impl: Literal["normal", "dpo", "rm", "kto", "reinforce"] = "normal"
    """
    Training implementation, can be one of "normal", "dpo", "kto", "reinforce", or "rm"
    """

    dpo_fp32: bool = True
    """
    Whether to cast logits to fp32 for DPO loss calculation.
    """

    dpo_reference_free: bool = False
    """
    Whether to use reference-free DPO.
    """

    dpo_beta: float = 0.1
    """
    Beta value for DPO
    """

    kto_fp32: bool = True
    """
    Whether to cast logits to fp32 for KTO loss calculation.
    """

    kto_desirable_weight: float = 1.0
    """
    Weight for desirable loss in KTO. Might help if you have unbalanced desirable and undesirable classes.
    """

    kto_undesirable_weight: float = 1.0
    """
    Weight for undesirable loss in KTO. Might help if you have unbalanced desirable and undesirable classes.
    """

    z_loss: float = 0.0
    """
    Z-loss coefficient for language-model and reward-model training; 0.0 disables it. Evaluation
    reports the loss without Z-loss. With a nonzero coefficient, training logs train/lm_loss without
    Z-loss, train/z_loss (the raw penalty) and train/lm_loss_with_z_loss.
    https://arxiv.org/pdf/2204.02311
    https://arxiv.org/pdf/2309.10305
    """

    kto_beta: float = 0.1
    """
    Beta value for KTO
    """

    fp32_reinforce: bool = True
    """
    Whether to cast logits to fp32 for Reinforce loss calculation.
    """

    kl_impl: Literal["abs", "mse", "kl", "full"] = "mse"
    """
    KL divergence implementation, can be one of "abs", "mse", "kl", or "full"
    """

    kl_div_beta: float = 0.1
    """
    Beta value for KL divergence in Reinforce loss calculation.
    """

    reinforce_leave_one_out: bool = False
    """
    Whether to use reinforce leave one out for training
    (from https://arxiv.org/abs/2402.14740 and https://api.semanticscholar.org/CorpusID:198489118)
    """

    allow_chopped: bool = True
    """
    WARNING: if your packing impl is packed, this is ignored.

    Allow chopped samples in the dataset.
    (e.g if your sequence length is 1024 and you have a sample of length 1026, it will be chopped to 1024)
    """

    mmap_warmup: bool = False
    """
    Warm up mmap files.
    """

    save: str = None
    """
    Output directory to save checkpoints to.
    """

    s3_path: str = None
    """
    Path to s3 bucket for saving checkpoints.
    """

    s3_chunk_size: int = 104_857_600
    """
    The number of bytes in each file chunk when uploading to s3. Defaults to 100MiB.
    """

    config_files: dict = None
    """
    Store of original config files mapping config filename to file contents
    """

    load: str = None
    """
    Directory containing a model checkpoint.
    """

    checkpoint_validation_with_forward_pass: bool = False
    """
    save input and output of a forward pass with the checkpoint and validate after load
    """

    checkpoint_scale: Literal["linear", "log"] = "linear"
    """
    How step at which checkpoints are saved should scale. "linear" implies 1 checkpoint will be saved at every multiple of `checkpoint-factor`,
    while "log" implies that the number of steps between each checkpoint will be multiplied by `checkpoint-factor` at each step, starting from step 1.
    """

    checkpoint_factor: Union[int, float] = None
    """
    Acts as a multiplier on either the "log" or "linear" checkpoint spacing.

    With `checkpoint-scale="linear"`, `checkpoint-factor=20`, and `train-iters=100`, checkpoints will be saved at
    steps [20, 40, 60, 80, 100].

    With `checkpoint-scale="log"`, `checkpoint-factor=2`, and `train-iters=100`, checkpoints will be saved at
    steps [1, 2, 4, 8, 16, 32, 64, 100].

    Note that the last checkpoint step is always saved.
    """

    extra_save_iters: list = None
    """
    Additional iterations when a checkpoint should be saved.
    Must be a list of ints or `None`.
    """

    no_save_optim: bool = False
    """
    Do not save optimizer or lr scheduler states in checkpoints. With fp16 or bf16 this also leaves out the fp32 master weights.
    Not supported with ZeRO-3 or ZeRO NVMe optimizer offload.
    Load these checkpoints with `no_load_optim: true` for inference, or with `finetune: true` to train from their weights.
    """

    no_save_rng: bool = False
    """
    Do not save current rng state.
    """

    no_load_optim: bool = False
    """
    Do not load optimizer or lr scheduler states, for inference. NeoX then builds a dummy SGD optimizer
    with learning rate 0, so use `finetune: true` instead to train from checkpoint weights.
    """

    no_load_rng: bool = False
    """
    Do not load rng state when loading checkpoint.
    """

    finetune: bool = False
    """
    Load checkpoint weights and start training at iteration 0. Optimizer, learning-rate scheduler,
    and RNG states start fresh.
    """

    batch_size: int = None
    """
    training microbatch size per gpu
    """

    train_iters: int = None
    """
    Number of iterations to run for training.
    """

    train_epochs: int = None
    """
    Number of epochs to run for training. Do not specify both train_epochs and train_iters.
    Not currently compatible with data reweighing, pairwise datasets, and packing other than 'packed'
    """

    eval_iters: int = 100
    """
    Number of iterations to run for evaluation validation/test for.
    """

    keep_last_n_checkpoints: int = None
    """
    Number of last checkpoints to keep
    """

    eval_interval: int = 1000
    """
    Interval between running evaluation on validation set.
    """

    extra_eval_iters: list = None
    """
    Additional iterations when evaluation should run on the validation set.
    Include iteration 0 to evaluate before training starts.
    Must be a list of ints or `None`.
    """

    split: str = "969, 30, 1"
    """
    Comma_separated list of proportions for training, validation, and test split. For example the split 90,5,5 will use 90% of data for training, 5% for validation and 5% for test.
    """

    vocab_file: str = None
    """
    Path to the vocab file.
    """

    merge_file: str = None
    """
    Path to the BPE merge file.
    """

    num_workers: int = 2
    """
    Dataloader number of workers.
    """

    exit_interval: int = None
    """
    Exit the program after the iteration is divisible by this value.
    """

    attention_dropout: float = 0.0
    """
    Post attention dropout probability.
    """

    hidden_dropout: float = 0.0
    """
    Dropout probability for hidden state transformer.
    """

    embedding_dropout: float = None
    """
    Dropout probability for the input embeddings. Defaults to hidden_dropout.
    """

    weight_decay: float = 0.1
    """
    Weight decay coefficient for L2 regularization.
    """

    weight_decay_exclude: Optional[list] = None
    """
    Groups of parameters that receive zero weight decay. Setting this option requires
    nonzero `weight_decay`. When decay is enabled, the default is `["norms", "biases"]`.
    An explicit list replaces the default. A parameter is exempt if it matches any
    selected group.

    - `norms` selects learned normalization scales and offsets, including those in fused layers.
    - `biases` selects bias terms in linear, normalization, and other layers, including fused layers.
    - `non_matrix` selects every scalar and 1-D parameter using its original shape.
      This includes ordinary norm scales and bias vectors.
    - `input_embeddings` selects token and token-type embedding tables.
    - `position_embeddings` selects learned absolute position embeddings (`pos_emb: learned`)
      and relative-position bias tables (`pos_emb: rpe`).
    - `output_layer` selects the final output projection or reward-model head.
    - `router` selects mixture-of-experts gating weights (`moe_num_experts > 1`).

    With untied weights, use `["norms", "biases", "input_embeddings"]` to add token
    embeddings to the default exemptions. With `["input_embeddings"]` alone, norms
    and biases are eligible for decay. With tied weights (`no_weight_tying: false`),
    the input embedding and output layer share one tensor. List both `input_embeddings`
    and `output_layer` to exempt it, or omit both.

    An empty list (`[]`) applies the configured decay to every eligible parameter.
    Parameters marked `_no_weight_decay` in code, such as Mamba's `A_log` and `D`,
    are always exempt.

    Changing the list can change the optimizer's parameter groups. To train from a checkpoint
    with different groups, set `finetune: true`.
    """

    checkpoint_activations: bool = False
    """
    Checkpoint activation to allow for training with larger models, sequences, and batch sizes.
    """

    checkpoint_num_layers: int = 1
    """
    Chunk size (number of layers) for checkpointing.
    """

    deepspeed_activation_checkpointing: bool = True
    """
    DEPRECATED - TODO: remove
    Uses activation checkpointing from deepspeed
    """

    contiguous_checkpointing: bool = False
    """
    Contiguous memory checkpointing for activations.
    """

    checkpoint_in_cpu: bool = False
    """
    Move the activation checkpoints to CPU.
    """

    synchronize_each_layer: bool = False
    """
    does a synchronize at the beginning and end of each checkpointed layer.
    """

    profile_backward: bool = False
    """
    Enables backward pass profiling for checkpointed layers.
    """

    partition_activations: bool = False
    """
    Partition Activations across GPUs before checkpointing.
    """

    char_level_ppl: bool = False
    """
    Whether to calculate character level perplexity as well as token level perplexity. (may incur a time cost)
    """

    parameterization: Literal["sp", "mup", "completep"] = "sp"
    """
    How initialization, forward multipliers, and per-layer learning rates scale with model size.
    "sp" is the standard parameterization. "mup" scales with width relative to mup_base_hidden_size.
    "completep" also scales with depth relative to mup_base_num_layers (https://arxiv.org/abs/2505.01618).
    """

    mup_base_hidden_size: int = None
    """
    Hidden size of the base model whose hyperparameters transfer. Required for mup and completep.
    """

    mup_base_num_layers: int = None
    """
    Number of layers of the base model whose hyperparameters transfer. Required for completep.
    """

    completep_alpha: float = 1.0
    """
    Depth exponent for completep, between 0.5 and 1. Residual branches are multiplied by
    (num_layers / mup_base_num_layers) ** -completep_alpha. 1.0 is CompleteP and 0.5 is depth-muP.
    """

    mup_independent_weight_decay: bool = False
    """
    Multiply the weight decay of hidden weight matrices by the width multiplier, so the product of
    learning rate and weight decay stays constant across width.
    """

    coord_check: bool = False
    """
    Train models of several widths for a few steps, save the mean absolute activation of each layer
    to coord_check.<rank>.csv, and exit. Used to check that activations stay the same size across width.
    """

    mup_attn_temp: float = 1.0
    """
    Attention temperature for mup and completep. Attention scores are scaled by
    1 / (head_dim * mup_attn_temp) before softmax. Must be greater than zero.
    """

    mup_output_temp: float = 1.0
    """
    Output temperature for mup and completep. Logits are divided by mup_output_temp times the
    width multiplier. Must be greater than zero.
    """

    mup_embedding_mult: float = 1.0
    """
    Multiplier on the embedding output for mup and completep.
    """

    mup_rp_embedding_mult: float = 1.0
    """
    Multiplier on learned position embeddings.
    """


@dataclass
class NeoXArgsTextgen(NeoXArgsTemplate):
    """
    Text Generation arguments
    """

    text_gen_type: str = None
    """
    How to generate text/sample the model.
    Options: `unconditional`, `input-file`, `interactive`, `precompute`
    """

    precompute_model_name: str = None
    """
    Model name to use for saving precomputed logprobs
    """

    temperature: float = 0.0
    """
    0 is greedy decoding, which ignores top_k and top_p. A positive value samples from
    the logits divided by the temperature.
    """

    top_p: float = 0.0
    """
    Nucleus sampling: keep the smallest set of tokens whose probability reaches top_p.
    0 and 1 both disable it.
    """

    top_k: int = 0
    """
    Keep the k highest-scoring tokens, including ties. 0 disables it.
    """

    return_logits: bool = False
    """
    Return the scores of batch item 0, one row per decode step, after temperature and filtering.
    """

    maximum_tokens: int = 64
    """
    maximum number of tokens to be generated
    """

    prompt_end: str = "\n"
    """
    a single prompt's end. Defaults to newline
    """

    sample_input_file: str = None
    """
    Get input from file instead of interactive mode, each line is an input.
    """

    sample_output_file: str = "samples.txt"
    """
    Output file
    """

    num_samples: int = 1
    """
    Number of samples to generate unconditionally, defaults to 1 and interactive conditional sampling
    """

    recompute: bool = False
    """
    Recompute the full context at each generation step. Set to true when generating with any gMLP or aMLP layer.
    """

    eval_results_prefix: str = ""
    """
    prefix to which to save evaluation results - final fp will be {eval_results_prefix}_eval_results_yy-mm-dd-HH-MM.json
    """

    eval_tasks: list = None
    """
    Tasks to evaluate on using lm_eval_harness

    NOTE: Requires internet connection
    """

    eval_tasks_limit: int = None
    """
    Number of examples per lm_eval_harness task. None runs every example.
    """


@dataclass
class NeoXArgsMoE(NeoXArgsTemplate):
    """
    Mixture of Expert (MoE) Arguments
    """

    moe_num_experts: int = 1
    """
    The number of experts in MoE layers. MoE layers not used if set to 1
    """

    moe_expert_interval: int = 1
    """
    Have one MoE layer every expert_interval layers. Ignored when moe_layer_indices is set.
    """

    moe_layer_indices: list = None
    """
    Zero-based global decoder layer indices (0 to num_layers - 1) that use an MoE block instead of a dense MLP,
    e.g. [1, 3, 5]. Overrides moe_expert_interval when set. If None, moe_expert_interval decides which layers use MoE.
    Each index must be unique and point to a transformer layer (not a gmlp, amlp, rwkv or mamba layer).
    Ignored when moe_num_experts is 1.
    """

    moe_top_k: int = 1
    """
    The number of experts each token is routed to in MoE layers.
    """

    moe_router_type: Literal["sinkhorn", "topk"] = "sinkhorn"
    """
    What token routing algorithm to use. Currently only sinkhorn is supported for training.
    TopK is only intended for inference/eval: it does not apply a load balancing loss,
    so configuring it with moe_num_experts > 1 logs a warning that training with it
    will silently produce a poorly balanced MoE model.
    """

    moe_jitter_eps: float = None
    """
    Coefficient for MoE routing jitter. Jitter is
    not used if set to None
    """
