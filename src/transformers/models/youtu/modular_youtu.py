# Copyright 2025 Tencent Youtu Lab and the HuggingFace Inc. team. All rights reserved.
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

import torch
from torch import nn

from ... import initialization as init
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import PreTrainedModel
from ..deepseek_v3.modeling_deepseek_v3 import DeepseekV3Attention
from ..helium.configuration_helium import HeliumConfig
from ..llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaMLP,
    LlamaModel,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)


class YoutuConfig(HeliumConfig):
    r"""
    This is the configuration class to store the configuration of a [`YoutuModel`]. It is used to instantiate a Youtu
    model according to the specified arguments, defining the model architecture. Instantiating a configuration with the
    defaults will yield a similar configuration to that of [tencent/Youtu-LLM-2B](https://huggingface.co/tencent/Youtu-LLM-2B).

    Configuration objects inherit from [`PreTrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PreTrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 128256):
            Vocabulary size of the Youtu model. Defines the number of different tokens that can be represented by the
            `input_ids` passed when calling [`YoutuModel`].
        hidden_size (`int`, *optional*, defaults to 2048):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 6144):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 16):
            Number of attention heads for each attention layer in the Transformer decoder.
        num_key_value_heads (`int`, *optional*, defaults to 16):
            Number of key-value heads. In Youtu's multi-latent attention this equals `num_attention_heads`.
        kv_lora_rank (`int`, *optional*, defaults to 512):
            Rank of the low-rank key-value projection.
        q_lora_rank (`int`, *optional*, defaults to 1536):
            Rank of the low-rank query projection.
        qk_rope_head_dim (`int`, *optional*, defaults to 64):
            Dimension of the query/key head components that use rotary position embeddings.
        v_head_dim (`int`, *optional*, defaults to 128):
            Dimension of the value heads.
        qk_nope_head_dim (`int`, *optional*, defaults to 128):
            Dimension of the query/key head components that do not use rotary position embeddings.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 131072):
            The maximum sequence length that this model might ever be used with.
        initializer_range (`float`, *optional*):
            Standard deviation for initializing all weight matrices except embeddings. If `None`, uses
            `(2.0 / (5.0 * hidden_size)) ** 0.5`.
        embedding_initializer_range (`float`, *optional*):
            Standard deviation for initializing embedding matrices. If `None`, uses twice `initializer_range`.
        rms_norm_eps (`float`, *optional*, defaults to 1e-06):
            The epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return the last key/value states for generation.
        pad_token_id (`int`, *optional*):
            Padding token ID.
        bos_token_id (`int`, *optional*, defaults to 128000):
            Beginning-of-sequence token ID.
        eos_token_id (`int`, *optional*, defaults to 128001):
            End-of-sequence token ID.
        tie_word_embeddings (`bool`, *optional*, defaults to `True`):
            Whether to tie input and output word embeddings.
        rope_parameters (`RopeParameters`, *optional*):
            Dictionary containing the configuration parameters for the RoPE embeddings.
        rope_interleave (`bool`, *optional*, defaults to `True`):
            Whether the query and key projections store rotary dimensions in interleaved layout.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use a bias in the attention projections.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the attention probabilities.
        mlp_bias (`bool`, *optional*, defaults to `False`):
            Whether to use a bias in the MLP projections.

    ```python
    >>> from transformers import YoutuConfig, YoutuModel

    >>> configuration = YoutuConfig()
    >>> model = YoutuModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "youtu"
    keys_to_ignore_at_inference = ["past_key_values"]
    default_theta = 1_600_000.0
    base_model_tp_plan = {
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
        vocab_size: int | None = 128256,
        hidden_size: int | None = 2048,
        intermediate_size: int | None = 6144,
        num_hidden_layers: int | None = 32,
        num_attention_heads: int | None = 16,
        num_key_value_heads: int | None = 16,
        kv_lora_rank: int | None = 512,
        q_lora_rank: int | None = 1536,
        qk_rope_head_dim: int | None = 64,
        v_head_dim: int | None = 128,
        qk_nope_head_dim: int | None = 128,
        hidden_act: str | None = "silu",
        max_position_embeddings: int | None = 131072,
        initializer_range: float | None = None,
        embedding_initializer_range: float | None = None,
        rms_norm_eps: float | None = 1e-6,
        use_cache: bool | None = True,
        pad_token_id: int | None = None,
        bos_token_id: int | None = 128000,
        eos_token_id: int | None = 128001,
        tie_word_embeddings: bool | None = True,
        rope_parameters: RopeParameters | dict[str, RopeParameters] | None = None,
        rope_interleave: bool | None = True,
        attention_bias: bool | None = False,
        attention_dropout: float | None = 0.0,
        mlp_bias: bool | None = False,
        **kwargs,
    ):
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.rope_interleave = rope_interleave
        self.embedding_initializer_range = embedding_initializer_range
        head_dim = qk_rope_head_dim
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            hidden_act=hidden_act,
            attention_dropout=attention_dropout,
            max_position_embeddings=max_position_embeddings,
            initializer_range=initializer_range,
            rms_norm_eps=rms_norm_eps,
            use_cache=use_cache,
            tie_word_embeddings=tie_word_embeddings,
            rope_parameters=rope_parameters,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            attention_bias=attention_bias,
            mlp_bias=mlp_bias,
            **kwargs,
        )
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim


class YoutuRMSNorm(LlamaRMSNorm):
    pass


class YoutuRotaryEmbedding(LlamaRotaryEmbedding):
    pass


class YoutuMLP(LlamaMLP):
    pass


class YoutuAttention(DeepseekV3Attention):
    pass


class YoutuDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: YoutuConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = YoutuAttention(config=config, layer_idx=layer_idx)


class YoutuPreTrainedModel(LlamaPreTrainedModel):
    _can_compile_fullgraph = False

    @torch.no_grad()
    def _init_weights(self, module):
        std = self.config.initializer_range
        if std is None:
            std = (2.0 / (5.0 * self.config.hidden_size)) ** 0.5
        embedding_std = self.config.embedding_initializer_range
        if embedding_std is None:
            embedding_std = 2.0 * std

        PreTrainedModel._init_weights(self, module)
        if isinstance(module, nn.Linear):
            init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, mean=0.0, std=embedding_std)
            if module.padding_idx is not None:
                init.zeros_(module.weight[module.padding_idx])


class YoutuModel(LlamaModel):
    pass


class YoutuForCausalLM(LlamaForCausalLM):
    def forward(self, **super_kwargs):
        r"""
        Example:
            Convert the released `tencent/Youtu-LLM-2B` checkpoint with `convert_youtu_weights_to_hf.py` before
            loading it with this class.
        """
        return super().forward(**super_kwargs)


__all__ = ["YoutuConfig", "YoutuPreTrainedModel", "YoutuModel", "YoutuForCausalLM"]
