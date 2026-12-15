# coding=utf-8
# Copyright 2024 Allen Institute for AI and The HuggingFace Inc. team. All rights reserved.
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
"""OLMo 2 November 2024 model configuration."""

from ..olmo.configuration_olmo import OlmoConfig


class Olmo1124Config(OlmoConfig):
    r"""
    This is the configuration class to store the configuration of an [`Olmo1124Model`]. Instantiating a configuration
    with the defaults yields the [allenai/OLMo-2-1124-7B](https://huggingface.co/allenai/OLMo-2-1124-7B)
    architecture.

    Args:
        vocab_size (`int`, *optional*, defaults to 100352):
            Vocabulary size of the model, including any padding rows in the original embedding table.
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 11008):
            Dimension of each of the two SwiGLU projections.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*):
            Number of key and value heads. Defaults to `num_attention_heads`.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 4096):
            Maximum sequence length supported by the model.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-06):
            Epsilon used by all RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return key/value states for incremental decoding.
        pad_token_id (`int`, *optional*, defaults to 100277):
            Padding token id.
        bos_token_id (`int`, *optional*):
            Beginning of stream token id.
        eos_token_id (`int`, *optional*, defaults to 100257):
            End of stream token id.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie input and output embeddings.
        rope_theta (`float`, *optional*, defaults to 500000.0):
            Base period of the rotary embeddings.
        rope_scaling (`dict`, *optional*):
            Scaling configuration for rotary embeddings.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether attention projections use bias parameters.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout probability for attention probabilities.
        clip_qkv (`float`, *optional*):
            If set, clips query, key and value projections. November 2024 checkpoints leave this unset.

    ```python
    >>> from transformers import Olmo1124Config, Olmo1124Model

    >>> config = Olmo1124Config()
    >>> model = Olmo1124Model(config)
    >>> config = model.config
    ```
    """

    model_type = "olmo_1124"

    def __init__(
        self,
        vocab_size=100352,
        hidden_size=4096,
        intermediate_size=11008,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=None,
        hidden_act="silu",
        max_position_embeddings=4096,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=100277,
        bos_token_id=None,
        eos_token_id=100257,
        tie_word_embeddings=False,
        rope_theta=500000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        clip_qkv=None,
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            hidden_act=hidden_act,
            max_position_embeddings=max_position_embeddings,
            initializer_range=initializer_range,
            use_cache=use_cache,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            attention_bias=attention_bias,
            attention_dropout=attention_dropout,
            clip_qkv=clip_qkv,
            **kwargs,
        )
        self.rms_norm_eps = rms_norm_eps


__all__ = ["Olmo1124Config"]
