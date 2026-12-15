# coding=utf-8
# Copyright 2025 Meituan and the HuggingFace Inc. team. All rights reserved.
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
"""LongCat-Flash model configuration."""

from ..deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config


class LongcatFlashConfig(DeepseekV3Config):
    r"""
    This is the configuration class to store the configuration of a [`LongcatFlashModel`]. It is used to instantiate a
    LongCat-Flash model according to the specified arguments, defining the model architecture. Instantiating a
    configuration with the defaults will yield a similar configuration to that of
    [meituan-longcat/LongCat-Flash-Chat](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat).

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 131072):
            Vocabulary size of the LongCat-Flash model.
        hidden_size (`int`, *optional*, defaults to 6144):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 12288):
            Dimension of the dense MLP representations.
        moe_intermediate_size (`int`, *optional*, defaults to 2048):
            Dimension of each routed expert's MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 28):
            Number of decoder layers. Each decoder layer contains two attention and two dense MLP sublayers.
        num_attention_heads (`int`, *optional*, defaults to 64):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*):
            Number of key and value heads. Defaults to `num_attention_heads`.
        n_routed_experts (`int`, *optional*, defaults to 512):
            Number of routed experts with parameters.
        routed_scaling_factor (`float`, *optional*, defaults to 6.0):
            Scaling factor applied to the routed expert weights.
        kv_lora_rank (`int`, *optional*, defaults to 512):
            Rank of the key-value LoRA decomposition.
        q_lora_rank (`int`, *optional*, defaults to 1536):
            Rank of the query LoRA decomposition.
        qk_rope_head_dim (`int`, *optional*, defaults to 64):
            Dimension of the query/key head components that use rotary position embeddings.
        v_head_dim (`int`, *optional*, defaults to 128):
            Dimension of the value heads.
        qk_nope_head_dim (`int`, *optional*, defaults to 128):
            Dimension of the query/key head components that do not use rotary position embeddings.
        num_experts_per_tok (`int`, *optional*, defaults to 12):
            Number of experts selected for each token, including identity experts.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the MLPs.
        max_position_embeddings (`int`, *optional*, defaults to 131072):
            Maximum sequence length supported by the model.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            Epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return key/value states for incremental decoding.
        pad_token_id (`int`, *optional*):
            Padding token ID.
        bos_token_id (`int`, *optional*, defaults to 1):
            Beginning-of-sequence token ID.
        eos_token_id (`int`, *optional*, defaults to 2):
            End-of-sequence token ID.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie input and output embeddings.
        rope_theta (`float`, *optional*, defaults to 10000000.0):
            Base period of the rotary position embeddings.
        rope_scaling (`dict`, *optional*):
            Configuration for scaling rotary position embeddings.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use biases in the attention projections.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout probability for attention probabilities.
        initializer_range (`float`, *optional*, defaults to 0.006):
            Standard deviation used to initialize weight matrices.
        router_bias (`bool`, *optional*, defaults to `False`):
            Whether the router classifier has a bias parameter.
        zero_expert_num (`int`, *optional*, defaults to 256):
            Number of parameter-free identity experts included in routing.
        zero_expert_type (`str`, *optional*, defaults to `"identity"`):
            Type of the parameter-free experts. Only `"identity"` is supported.

    ```python
    >>> from transformers import LongcatFlashConfig, LongcatFlashModel

    >>> configuration = LongcatFlashConfig()
    >>> model = LongcatFlashModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "longcat_flash"
    keys_to_ignore_at_inference = ["past_key_values"]
    base_model_tp_plan = {
        "layers.*.self_attn.*.q_a_proj": "colwise",
        "layers.*.self_attn.*.q_b_proj": "colwise",
        "layers.*.self_attn.*.kv_a_proj_with_mqa": "colwise",
        "layers.*.self_attn.*.kv_b_proj": "colwise",
        "layers.*.self_attn.*.o_proj": "rowwise",
        "layers.*.mlp.experts.*.gate_proj": "local_colwise",
        "layers.*.mlp.experts.*.up_proj": "local_colwise",
        "layers.*.mlp.experts.*.down_proj": "local_rowwise",
        "layers.*.mlps.*.gate_proj": "local_colwise",
        "layers.*.mlps.*.up_proj": "local_colwise",
        "layers.*.mlps.*.down_proj": "local_rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size=131072,
        hidden_size=6144,
        intermediate_size=12288,
        moe_intermediate_size=2048,
        num_hidden_layers=28,
        num_attention_heads=64,
        num_key_value_heads=None,
        n_routed_experts=512,
        routed_scaling_factor=6.0,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=64,
        v_head_dim=128,
        qk_nope_head_dim=128,
        num_experts_per_tok=12,
        hidden_act="silu",
        max_position_embeddings=131072,
        rms_norm_eps=1e-5,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        rope_theta=10000000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        initializer_range=0.006,
        router_bias=False,
        zero_expert_num=256,
        zero_expert_type="identity",
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            moe_intermediate_size=moe_intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            n_routed_experts=n_routed_experts,
            routed_scaling_factor=routed_scaling_factor,
            kv_lora_rank=kv_lora_rank,
            q_lora_rank=q_lora_rank,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            qk_nope_head_dim=qk_nope_head_dim,
            num_experts_per_tok=num_experts_per_tok,
            hidden_act=hidden_act,
            max_position_embeddings=max_position_embeddings,
            initializer_range=initializer_range,
            rms_norm_eps=rms_norm_eps,
            use_cache=use_cache,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            attention_bias=attention_bias,
            attention_dropout=attention_dropout,
            **kwargs,
        )
        for name in (
            "n_shared_experts",
            "n_group",
            "topk_group",
            "first_k_dense_replace",
            "norm_topk_prob",
            "pretraining_tp",
        ):
            delattr(self, name)
        self.router_bias = router_bias
        self.zero_expert_num = zero_expert_num
        self.zero_expert_type = zero_expert_type

    @property
    def layer_types(self):
        return ["full_attention"] * (2 * self.num_hidden_layers)

    @layer_types.setter
    def layer_types(self, value):
        if value != self.layer_types:
            raise ValueError("LongCat-Flash uses two full-attention layers per decoder block")


__all__ = ["LongcatFlashConfig"]
