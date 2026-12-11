# coding=utf-8
# Copyright 2025 MiniMax AI and The HuggingFace Inc. team. All rights reserved.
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
"""MiniMax model configuration."""

from ...configuration_utils import PretrainedConfig


class MiniMaxConfig(PretrainedConfig):
    r"""
    Configuration for the [MiniMaxAI/MiniMax-Text-01](https://huggingface.co/MiniMaxAI/MiniMax-Text-01) decoder.

    MiniMax alternates lightning (linear) attention layers, denoted by `0` in
    `attn_type_list`, with full softmax attention layers, denoted by `1`.

    Args:
        vocab_size (`int`, *optional*, defaults to 200064):
            Vocabulary size of the model.
        hidden_size (`int`, *optional*, defaults to 6144):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 9216):
            Dimension of each routed expert's intermediate representation.
        num_hidden_layers (`int`, *optional*, defaults to 80):
            Number of decoder layers.
        num_attention_heads (`int`, *optional*, defaults to 64):
            Number of attention heads.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            Number of key and value heads used by full attention.
        head_dim (`int`, *optional*):
            Dimension of each attention head. If unset, it is inferred from
            `hidden_size` and `num_attention_heads`.
        rotary_dim (`int`, *optional*):
            Number of dimensions to which rotary embeddings are applied. If
            unset, all head dimensions are rotated.
        hidden_act (`str`, *optional*, defaults to `"silu"`):
            Activation used by the experts and lightning attention.
        max_position_embeddings (`int`, *optional*, defaults to 10240000):
            Maximum sequence length supported by the rotary embeddings.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weights.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            Epsilon used by the decoder RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether to return and use key/value and linear-attention states.
        rope_theta (`float`, *optional*, defaults to 10000000):
            Base period of the rotary embeddings.
        sliding_window (`int`, *optional*):
            Optional sliding window for full attention.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout applied to full-attention probabilities.
        attn_type_list (`List[int]`, *optional*):
            Attention type for every layer: `0` for lightning attention and
            `1` for full attention. By default, every eighth layer is full
            attention and all other layers use lightning attention.
        postnorm (`bool`, *optional*, defaults to `True`):
            Whether the normalized hidden states are used as residual inputs.
        layernorm_full_attention_alpha (`float`, *optional*, defaults to 1.0):
            Residual multiplier before a full-attention output is added.
        layernorm_full_attention_beta (`float`, *optional*, defaults to 1.0):
            Multiplier for a full-attention output.
        layernorm_linear_attention_alpha (`float`, *optional*, defaults to 1.0):
            Residual multiplier before a lightning-attention output is added.
        layernorm_linear_attention_beta (`float`, *optional*, defaults to 1.0):
            Multiplier for a lightning-attention output.
        layernorm_mlp_alpha (`float`, *optional*, defaults to 1.0):
            Residual multiplier before an MoE output is added.
        layernorm_mlp_beta (`float`, *optional*, defaults to 1.0):
            Multiplier for an MoE output.
        num_experts_per_tok (`int`, *optional*, defaults to 2):
            Number of experts selected for each token.
        num_local_experts (`int`, *optional*, defaults to 32):
            Number of routed experts in each decoder layer.
        output_router_logits (`bool`, *optional*, defaults to `False`):
            Whether to return router logits and the load-balancing loss.
        router_aux_loss_coef (`float`, *optional*, defaults to 0.001):
            Weight of the load-balancing auxiliary loss.
        router_jitter_noise (`float`, *optional*, defaults to 0.0):
            Multiplicative router jitter used during training.
        shared_intermediate_size (`int`, *optional*, defaults to 0):
            If positive, enables the original checkpoint's gated shared MLP.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether input and output embeddings are tied.
        pad_token_id (`int`, *optional*):
            The padding token ID.
        bos_token_id (`int`, *optional*):
            The beginning-of-sequence token ID.
        eos_token_id (`int`, *optional*):
            The end-of-sequence token ID.
    """

    model_type = "minimax"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=200064,
        hidden_size=6144,
        intermediate_size=9216,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=None,
        rotary_dim=None,
        hidden_act="silu",
        max_position_embeddings=10240000,
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        use_cache=True,
        rope_theta=10000000,
        sliding_window=None,
        attention_dropout=0.0,
        attn_type_list=None,
        postnorm=True,
        layernorm_full_attention_alpha=1.0,
        layernorm_full_attention_beta=1.0,
        layernorm_linear_attention_alpha=1.0,
        layernorm_linear_attention_beta=1.0,
        layernorm_mlp_alpha=1.0,
        layernorm_mlp_beta=1.0,
        num_experts_per_tok=2,
        num_local_experts=32,
        output_router_logits=False,
        router_aux_loss_coef=0.001,
        router_jitter_noise=0.0,
        shared_intermediate_size=0,
        tie_word_embeddings=False,
        pad_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
        **kwargs,
    ):
        # This field is present in the released remote config but is not read by
        # its modeling code: the shared-MoE gate is always sigmoid.
        kwargs.pop("shared_moe_mode", None)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_attention_heads if num_key_value_heads is None else num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads if head_dim is None else head_dim
        self.rotary_dim = self.head_dim if rotary_dim is None else rotary_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.sliding_window = sliding_window
        self.attention_dropout = attention_dropout
        self.attn_type_list = (
            [int((layer_idx + 1) % 8 == 0) for layer_idx in range(num_hidden_layers)]
            if attn_type_list is None
            else list(attn_type_list)
        )
        if len(self.attn_type_list) != num_hidden_layers:
            raise ValueError("`attn_type_list` must contain one entry per decoder layer.")
        self.postnorm = postnorm
        self.layernorm_full_attention_alpha = layernorm_full_attention_alpha
        self.layernorm_full_attention_beta = layernorm_full_attention_beta
        self.layernorm_linear_attention_alpha = layernorm_linear_attention_alpha
        self.layernorm_linear_attention_beta = layernorm_linear_attention_beta
        self.layernorm_mlp_alpha = layernorm_mlp_alpha
        self.layernorm_mlp_beta = layernorm_mlp_beta
        self.num_experts_per_tok = num_experts_per_tok
        self.num_local_experts = num_local_experts
        self.output_router_logits = output_router_logits
        self.router_aux_loss_coef = router_aux_loss_coef
        self.router_jitter_noise = router_jitter_noise
        self.shared_intermediate_size = shared_intermediate_size

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )


__all__ = ["MiniMaxConfig"]
