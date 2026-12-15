# coding=utf-8
# Copyright 2025 Baidu, Inc. and the HuggingFace Inc. team. All rights reserved.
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
"""ERNIE 4.5 MoE model configuration."""

from ...configuration_utils import PretrainedConfig
from ...modeling_rope_utils import rope_config_validation
from ...utils import logging


logger = logging.get_logger(__name__)


class Ernie4_5_MoEConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of an [`Ernie4_5_MoEModel`]. It is used to instantiate
    an ERNIE 4.5 MoE model according to the specified arguments, defining the model architecture. Instantiating a
    configuration with the defaults will yield a similar configuration to that of
    [baidu/ERNIE-4.5-21B-A3B-PT](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT).

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 103424):
            Vocabulary size of the model.
        hidden_size (`int`, *optional*, defaults to 2560):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 12288):
            Dimension of the dense MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 28):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 20):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*, defaults to 4):
            Number of key/value heads used for grouped-query attention.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the MLPs.
        max_position_embeddings (`int`, *optional*, defaults to 131072):
            Maximum sequence length that the model can handle.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            Epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `False`):
            Whether the model should return key/value states for generation.
        tie_word_embeddings (`bool`, *optional*, defaults to `True`):
            Whether to tie the input and output word embeddings.
        rope_theta (`float`, *optional*, defaults to 500000):
            Base period of the rotary position embeddings.
        rope_scaling (`dict`, *optional*):
            Scaling configuration for the rotary position embeddings.
        use_bias (`bool`, *optional*, defaults to `False`):
            Whether linear projections use bias parameters.
        weight_share_add_bias (`bool`, *optional*, defaults to `True`):
            Whether the output embedding uses a bias when `use_bias=True`.
        attention_probs_dropout_prob (`float`, *optional*, defaults to 0.0):
            Dropout ratio for the attention probabilities.
        hidden_dropout_prob (`float`, *optional*, defaults to 0.0):
            Dropout ratio for the attention and MLP residual branches.
        use_moe (`bool`, *optional*, defaults to `True`):
            Whether to use mixture-of-experts layers.
        moe_num_experts (`int`, *optional*, defaults to 64):
            Number of routed experts in each MoE layer.
        moe_num_shared_experts (`int`, *optional*, defaults to 2):
            Number of shared experts, implemented as one wider MLP.
        moe_layer_start_index (`int`, *optional*, defaults to 1):
            First decoder layer index that can use MoE.
        moe_layer_end_index (`int`, *optional*, defaults to -1):
            Last decoder layer index that can use MoE. `-1` means the final layer.
        moe_intermediate_size (`int`, *optional*, defaults to 1536):
            Dimension of each routed expert's intermediate representation.
        moe_k (`int`, *optional*, defaults to 6):
            Number of routed experts selected for each token.
        moe_layer_interval (`int`, *optional*, defaults to 1):
            Interval between MoE layers.
        moe_gate_act (`str`, *optional*, defaults to `"softmax"`):
            Router activation, either `"softmax"` or `"sigmoid"`.
        moe_use_aux_free (`bool`, *optional*, defaults to `True`):
            Whether to use the expert score correction bias when selecting experts.
        num_nextn_predict_layers (`int`, *optional*, defaults to 1):
            Number of multi-token prediction blocks used during training.
        multi_token_pred_lambda (`float`, *optional*, defaults to 1.0):
            Weight of the multi-token prediction loss.
        output_router_logits (`bool`, *optional*, defaults to `False`):
            Whether to return router logits.
        pad_token_id (`int`, *optional*, defaults to 0):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 1):
            Beginning-of-sequence token id.
        eos_token_id (`int`, *optional*, defaults to 2):
            End-of-sequence token id.

    ```python
    >>> from transformers import Ernie4_5_MoEConfig, Ernie4_5_MoEModel

    >>> configuration = Ernie4_5_MoEConfig()
    >>> model = Ernie4_5_MoEModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "ernie4_5_moe"
    keys_to_ignore_at_inference = ["past_key_values"]

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.experts.*.gate_proj": "colwise",
        "layers.*.mlp.experts.*.up_proj": "colwise",
        "layers.*.mlp.experts.*.down_proj": "rowwise",
        "layers.*.mlp.shared_experts.gate_proj": "colwise",
        "layers.*.mlp.shared_experts.up_proj": "colwise",
        "layers.*.mlp.shared_experts.down_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size=103424,
        hidden_size=2560,
        intermediate_size=12288,
        num_hidden_layers=28,
        num_attention_heads=20,
        num_key_value_heads=4,
        hidden_act="silu",
        max_position_embeddings=131072,
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        use_cache=False,
        tie_word_embeddings=True,
        rope_theta=500000,
        rope_scaling=None,
        use_bias=False,
        weight_share_add_bias=True,
        attention_probs_dropout_prob=0.0,
        hidden_dropout_prob=0.0,
        use_moe=True,
        moe_num_experts=64,
        moe_num_shared_experts=2,
        moe_layer_start_index=1,
        moe_layer_end_index=-1,
        moe_intermediate_size=1536,
        moe_k=6,
        moe_layer_interval=1,
        moe_gate_act="softmax",
        moe_use_aux_free=True,
        num_nextn_predict_layers=1,
        multi_token_pred_lambda=1.0,
        output_router_logits=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        rope_config_validation(self)
        self.use_bias = use_bias
        self.weight_share_add_bias = weight_share_add_bias
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.hidden_dropout_prob = hidden_dropout_prob

        self.use_moe = use_moe and moe_num_experts > 0
        self.moe_num_experts = moe_num_experts
        self.moe_num_shared_experts = moe_num_shared_experts
        self.moe_layer_start_index = moe_layer_start_index
        self.moe_layer_end_index = num_hidden_layers - 1 if moe_layer_end_index == -1 else moe_layer_end_index
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_k = moe_k
        self.moe_layer_interval = moe_layer_interval
        if moe_gate_act not in ("softmax", "sigmoid"):
            raise ValueError("`moe_gate_act` must be either 'softmax' or 'sigmoid'.")
        self.moe_gate_act = moe_gate_act
        self.moe_use_aux_free = moe_use_aux_free
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.multi_token_pred_lambda = multi_token_pred_lambda
        self.output_router_logits = output_router_logits

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["Ernie4_5_MoEConfig"]
