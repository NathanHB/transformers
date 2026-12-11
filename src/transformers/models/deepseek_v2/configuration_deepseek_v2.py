# coding=utf-8
# Copyright 2025 DeepSeek-AI and The HuggingFace Inc. team. All rights reserved.
#
# This code is based on the DeepSeekV2 implementations from the DeepSeek AI team. (https://huggingface.co/deepseek-ai/DeepSeek-V2)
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
"""DeepSeekV2 model configuration"""

from ...configuration_utils import PretrainedConfig
from ...modeling_rope_utils import rope_config_validation


class DeepseekV2Config(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`DeepseekV2Model`]. It is used to instantiate a
    DeepSeek-V2 model according to the specified arguments, defining the model architecture. Instantiating a
    configuration with the defaults will yield a similar configuration to that of DeepSeek-V2.
    e.g. [deepseek-ai/DeepSeek-V2](https://huggingface.co/deepseek-ai/DeepSeek-V2).

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 102400):
            Vocabulary size of the DeepSeek-V2 model.
        hidden_size (`int`, *optional*, defaults to 5120):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 12288):
            Dimension of the dense MLP representations.
        moe_intermediate_size (`int`, *optional*, defaults to 1536):
            Dimension of each MoE expert's intermediate representation.
        num_hidden_layers (`int`, *optional*, defaults to 60):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 128):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*, defaults to 128):
            Number of key and value heads. DeepSeek-V2 uses multi-head latent attention and sets this to
            `num_attention_heads`.
        n_shared_experts (`int`, *optional*, defaults to 2):
            Number of shared experts. Their intermediate sizes are combined in one MLP. `None` disables shared experts.
        n_routed_experts (`int`, *optional*, defaults to 160):
            Number of routed experts. `None` disables routed experts.
        routed_scaling_factor (`float`, *optional*, defaults to 16.0):
            Scaling factor applied to routed expert weights when `norm_topk_prob=False`.
        kv_lora_rank (`int`, *optional*, defaults to 512):
            Rank of the low-rank key/value projection.
        q_lora_rank (`int`, *optional*, defaults to 1536):
            Rank of the low-rank query projection.
        qk_rope_head_dim (`int`, *optional*, defaults to 64):
            Dimension of the query/key head components to which rotary embeddings are applied.
        v_head_dim (`int`, *optional*, defaults to 128):
            Dimension of the value heads.
        qk_nope_head_dim (`int`, *optional*, defaults to 128):
            Dimension of the query/key head components without rotary embeddings.
        topk_method (`str`, *optional*, defaults to `"group_limited_greedy"`):
            Expert selection method. Supported values are `"gready"` and `"group_limited_greedy"`.
        n_group (`int`, *optional*, defaults to 8):
            Number of routed expert groups.
        topk_group (`int`, *optional*, defaults to 3):
            Number of groups from which routed experts are selected.
        num_experts_per_tok (`int`, *optional*, defaults to 6):
            Number of routed experts selected for each token.
        moe_layer_freq (`int`, *optional*, defaults to 1):
            Frequency of MoE layers after the initial dense layers.
        first_k_dense_replace (`int`, *optional*, defaults to 1):
            Number of initial dense decoder layers.
        norm_topk_prob (`bool`, *optional*, defaults to `False`):
            Whether to normalize selected expert probabilities to sum to one.
        scoring_func (`str`, *optional*, defaults to `"softmax"`):
            Scoring function used by the router. DeepSeek-V2 uses `"softmax"`.
        aux_loss_alpha (`float`, *optional*, defaults to 0.001):
            Weight of the auxiliary load-balancing loss used during training.
        seq_aux (`bool`, *optional*, defaults to `True`):
            Whether to compute the auxiliary loss independently for each sequence.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 163840):
            Maximum sequence length supported by the model.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize linear and embedding weights.
        rms_norm_eps (`float`, *optional*, defaults to 1e-06):
            Epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return key/value states for autoregressive decoding.
        pad_token_id (`int`, *optional*):
            Padding token ID.
        bos_token_id (`int`, *optional*, defaults to 100000):
            Beginning-of-sequence token ID.
        eos_token_id (`int`, *optional*, defaults to 100001):
            End-of-sequence token ID.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie input and output embeddings.
        rope_theta (`float`, *optional*, defaults to 10000.0):
            Base period of the rotary embeddings.
        rope_scaling (`Dict`, *optional*):
            Rotary scaling configuration. DeepSeek-V2 supports default, linear, dynamic and YaRN scaling.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use biases in the attention projections.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout probability for attention probabilities.

    ```python
    >>> from transformers import DeepseekV2Config, DeepseekV2Model

    >>> configuration = DeepseekV2Config()
    >>> model = DeepseekV2Model(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "deepseek_v2"
    keys_to_ignore_at_inference = ["past_key_values"]
    rope_interleave = True
    base_model_tp_plan = {
        "layers.*.mlp.experts.*.gate_proj": "local_colwise",
        "layers.*.mlp.experts.*.up_proj": "local_colwise",
        "layers.*.mlp.experts.*.down_proj": "local_rowwise",
        "layers.*.mlp.experts.*": "local",
        "layers.*.mlp.shared_experts.gate_proj": "local_colwise",
        "layers.*.mlp.shared_experts.up_proj": "local_colwise",
        "layers.*.mlp.shared_experts.down_proj": "local_rowwise",
        "layers.*.mlp.shared_experts": "local",
        "layers.*.mlp.gate_proj": "local_colwise",
        "layers.*.mlp.up_proj": "local_colwise",
        "layers.*.mlp.down_proj": "local_rowwise",
        "layers.*.mlp": "gather",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size=102400,
        hidden_size=5120,
        intermediate_size=12288,
        moe_intermediate_size=1536,
        num_hidden_layers=60,
        num_attention_heads=128,
        num_key_value_heads=128,
        n_shared_experts=2,
        n_routed_experts=160,
        routed_scaling_factor=16.0,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=64,
        v_head_dim=128,
        qk_nope_head_dim=128,
        topk_method="group_limited_greedy",
        n_group=8,
        topk_group=3,
        num_experts_per_tok=6,
        moe_layer_freq=1,
        first_k_dense_replace=1,
        norm_topk_prob=False,
        scoring_func="softmax",
        aux_loss_alpha=0.001,
        seq_aux=True,
        hidden_act="silu",
        max_position_embeddings=163840,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=100000,
        eos_token_id=100001,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_attention_heads if num_key_value_heads is None else num_key_value_heads
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.topk_method = topk_method
        self.n_group = n_group
        self.topk_group = topk_group
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_layer_freq = moe_layer_freq
        self.first_k_dense_replace = first_k_dense_replace
        self.norm_topk_prob = norm_topk_prob
        self.scoring_func = scoring_func
        self.aux_loss_alpha = aux_loss_alpha
        self.seq_aux = seq_aux
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling.copy() if rope_scaling is not None else None
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout

        if self.rope_scaling is not None:
            if "type" in self.rope_scaling and "rope_type" not in self.rope_scaling:
                self.rope_scaling["rope_type"] = self.rope_scaling.pop("type")
            for key in ["beta_fast", "beta_slow", "factor"]:
                if key in self.rope_scaling:
                    self.rope_scaling[key] = float(self.rope_scaling[key])
        rope_config_validation(self)

        kwargs.pop("pretraining_tp", None)
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def qk_head_dim(self):
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def head_dim(self):
        return self.qk_rope_head_dim


__all__ = ["DeepseekV2Config"]
