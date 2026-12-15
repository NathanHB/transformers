# coding=utf-8
# Copyright 2025 Meta Platforms, Inc. and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch CWM model."""

from torch import nn

from ...configuration_utils import PreTrainedConfig, layer_type_validation
from ...modeling_outputs import CausalLMOutputWithPast
from ...modeling_rope_utils import rope_config_validation
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ..llama.configuration_llama import LlamaConfig
from ..llama.modeling_llama import (
    LlamaForCausalLM,
    LlamaMLP,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)
from ..qwen2.modeling_qwen2 import Qwen2Attention, Qwen2DecoderLayer, Qwen2Model


class CwmConfig(LlamaConfig):
    r"""
    This is the configuration class to store the configuration of a [`CwmModel`]. It is used to instantiate a CWM
    model according to the specified arguments, defining the model architecture. Instantiating a configuration with the
    defaults will yield a similar configuration to that of [facebook/cwm](https://huggingface.co/facebook/cwm).

    Configuration objects inherit from [`PreTrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PreTrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 128256):
            Vocabulary size of the CWM model. Defines the number of different tokens that can be represented by the
            `input_ids` passed when calling [`CwmModel`].
        hidden_size (`int`, *optional*, defaults to 6144):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 21504):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 64):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 48):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            Number of key and value heads used for grouped-query attention.
        head_dim (`int`, *optional*, defaults to 128):
            Attention head dimension.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 131072):
            Maximum sequence length supported by the model.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            Epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return key/value states for generation.
        pad_token_id (`int`, *optional*):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 128000):
            Beginning-of-stream token id.
        eos_token_id (`int` or `list[int]`, *optional*, defaults to `[128001, 128008, 128009]`):
            End-of-stream token ids.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie input and output word embeddings.
        rope_theta (`float`, *optional*, defaults to 1000000.0):
            Base period of the RoPE embeddings.
        rope_scaling (`dict`, *optional*, defaults to `{'factor': 16.0, 'high_freq_factor': 4.0, 'low_freq_factor': 1.0, 'original_max_position_embeddings': 8192, 'rope_type': 'llama3'}`):
            RoPE scaling configuration. CWM uses the `"llama3"` scaling strategy.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use biases in query, key and value projections.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout ratio for attention probabilities.
        mlp_bias (`bool`, *optional*, defaults to `False`):
            Whether to use biases in the MLP projections.
        use_sliding_window (`bool`, *optional*, defaults to `True`):
            Whether to use the alternating sliding-window attention pattern.
        sliding_window (`int`, *optional*, defaults to 8192):
            Size of the sliding attention window.
        layer_types (`list[str]`, *optional*):
            Attention pattern for each layer. If omitted, every fourth layer and the final layer use full attention;
            all other layers use sliding attention.

    ```python
    >>> from transformers import CwmConfig, CwmModel

    >>> configuration = CwmConfig()
    >>> model = CwmModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "cwm"

    def __init__(
        self,
        vocab_size=128256,
        hidden_size=6144,
        intermediate_size=21504,
        num_hidden_layers=64,
        num_attention_heads=48,
        num_key_value_heads=8,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=131072,
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=128000,
        eos_token_id=[128001, 128008, 128009],
        tie_word_embeddings=False,
        rope_theta=1000000.0,
        rope_scaling={
            "factor": 16.0,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
            "original_max_position_embeddings": 8192,
            "rope_type": "llama3",
        },
        attention_bias=False,
        attention_dropout=0.0,
        mlp_bias=False,
        use_sliding_window=True,
        sliding_window=8192,
        layer_types=None,
        **kwargs,
    ):
        PreTrainedConfig.__init__(
            self,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.mlp_bias = mlp_bias
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window
        if layer_types is None:
            layer_types = [
                "full_attention"
                if not use_sliding_window or sliding_window is None or i % 4 == 0 or i == num_hidden_layers - 1
                else "sliding_attention"
                for i in range(num_hidden_layers)
            ]
        self.layer_types = layer_types
        layer_type_validation(self.layer_types, self.num_hidden_layers)
        rope_config_validation(self)


class CwmMLP(LlamaMLP):
    pass


class CwmAttention(Qwen2Attention):
    def __init__(self, config: CwmConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )


class CwmRMSNorm(LlamaRMSNorm):
    pass


class CwmRotaryEmbedding(LlamaRotaryEmbedding):
    pass


class CwmDecoderLayer(Qwen2DecoderLayer):
    pass


class CwmPreTrainedModel(LlamaPreTrainedModel):
    pass


class CwmModel(Qwen2Model):
    def __init__(self, config: CwmConfig):
        super().__init__(config)
        self.has_sliding_layers = self.config.use_sliding_window and "sliding_attention" in self.config.layer_types


@auto_docstring(checkpoint="facebook/cwm")
class CwmForCausalLM(LlamaForCausalLM):
    def forward(self, **super_kwargs: Unpack[TransformersKwargs]) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, CwmForCausalLM

        >>> model = CwmForCausalLM.from_pretrained("facebook/cwm", revision="35e58094e5")
        >>> tokenizer = AutoTokenizer.from_pretrained("facebook/cwm", revision="35e58094e5")
        >>> inputs = tokenizer("def fibonacci(n):", return_tensors="pt")
        >>> generated = model.generate(**inputs, max_new_tokens=20)
        ```
        """
        return super().forward(**super_kwargs)


__all__ = ["CwmConfig", "CwmPreTrainedModel", "CwmModel", "CwmForCausalLM"]
