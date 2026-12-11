# coding=utf-8
# Copyright 2025 Liquid AI and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch LFM2 model."""

from typing import Optional

import torch
from torch import nn

from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PretrainedConfig
from ...generation import GenerationMixin
from ...masking_utils import create_causal_mask
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_rope_utils import rope_config_validation
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.generic import check_model_inputs
from ...utils.import_utils import is_causal_conv1d_available
from ..qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM,
    Qwen3MLP,
    Qwen3Model,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)


if is_causal_conv1d_available():
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
else:
    causal_conv1d_fn, causal_conv1d_update = None, None

is_fast_path_available = all((causal_conv1d_fn, causal_conv1d_update))


class Lfm2Config(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of an [`Lfm2Model`]. It is used to instantiate an LFM2
    model according to the specified arguments, defining the model architecture. Instantiating a configuration with the
    defaults will yield a similar configuration to that of [LiquidAI/LFM2-1.2B](https://huggingface.co/LiquidAI/LFM2-1.2B).

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 65536):
            Vocabulary size of the LFM2 model.
        hidden_size (`int`, *optional*, defaults to 2048):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 8192):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 16):
            Number of hidden layers in the decoder.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            Number of key and value heads for grouped-query attention.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the MLP.
        max_position_embeddings (`int`, *optional*, defaults to 128000):
            Maximum sequence length supported by the model.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            Epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return key/value and convolution states for generation.
        pad_token_id (`int`, *optional*, defaults to 0):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 1):
            Beginning-of-sequence token id.
        eos_token_id (`int`, *optional*, defaults to 7):
            End-of-sequence token id.
        tie_word_embeddings (`bool`, *optional*, defaults to `True`):
            Whether to tie the input and output word embeddings.
        rope_theta (`float`, *optional*, defaults to 1000000.0):
            Base period of the rotary position embeddings.
        rope_scaling (`dict`, *optional*):
            Scaling configuration for the rotary position embeddings.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use biases in the attention projections.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout ratio for the attention probabilities.
        conv_dim (`int`, *optional*, defaults to 2048):
            Number of channels in each short-convolution layer.
        conv_kernel_size (`int`, *optional*, defaults to 3):
            Kernel size and cache length of each short-convolution layer.
        conv_bias (`bool`, *optional*, defaults to `False`):
            Whether to use biases in the short-convolution projections and convolution.
        layer_types (`list[str]`, *optional*):
            Operator for each layer, either `"conv"` or `"full_attention"`. By default, this matches LFM2-1.2B.

    ```python
    >>> from transformers import Lfm2Config, Lfm2Model

    >>> configuration = Lfm2Config()
    >>> model = Lfm2Model(configuration)  # doctest: +SKIP
    >>> configuration = model.config  # doctest: +SKIP
    ```
    """

    model_type = "lfm2"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=65536,
        hidden_size=2048,
        intermediate_size=8192,
        num_hidden_layers=16,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_act="silu",
        max_position_embeddings=128000,
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        use_cache=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=7,
        tie_word_embeddings=True,
        rope_theta=1000000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        conv_dim=2048,
        conv_kernel_size=3,
        conv_bias=False,
        layer_types=None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_attention_heads if num_key_value_heads is None else num_key_value_heads
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.conv_dim = conv_dim
        self.conv_kernel_size = conv_kernel_size
        self.conv_bias = conv_bias

        if layer_types is None:
            attention_layers = {2, 5, 8, 10, 12, 14}
            layer_types = [
                "full_attention" if i in attention_layers else "conv" for i in range(self.num_hidden_layers)
            ]
        if len(layer_types) != self.num_hidden_layers:
            raise ValueError("`layer_types` must contain one entry per hidden layer.")
        if any(layer_type not in ("conv", "full_attention") for layer_type in layer_types):
            raise ValueError("`layer_types` entries must be either 'conv' or 'full_attention'.")
        self.layer_types = layer_types

        if self.rope_scaling is not None and "type" in self.rope_scaling:
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]
        rope_config_validation(self)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class Lfm2Cache(DynamicCache):
    """Dynamic cache storing attention key/value states and short-convolution states."""

    def __init__(self, config: Lfm2Config, max_batch_size: int, dtype=torch.float32, device=None):
        super().__init__()
        self._seen_tokens = 0
        self.key_cache = [torch.tensor([], device=device) for _ in range(config.num_hidden_layers)]
        self.value_cache = [torch.tensor([], device=device) for _ in range(config.num_hidden_layers)]
        self.conv_cache = []
        for layer_type in config.layer_types:
            if layer_type == "conv":
                conv_state = torch.zeros(
                    max_batch_size,
                    config.conv_dim,
                    config.conv_kernel_size,
                    dtype=dtype,
                    device=device,
                )
            else:
                conv_state = torch.tensor([], device=device)
            self.conv_cache.append(conv_state)

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        return self._seen_tokens

    def reorder_cache(self, beam_idx: torch.LongTensor):
        super().reorder_cache(beam_idx)
        self.conv_cache = [
            state.index_select(0, beam_idx.to(state.device)) if state.numel() else state for state in self.conv_cache
        ]

    def reset(self):
        self._seen_tokens = 0
        self.key_cache = [key_states.new_empty(0) for key_states in self.key_cache]
        self.value_cache = [value_states.new_empty(0) for value_states in self.value_cache]
        for conv_state in self.conv_cache:
            conv_state.zero_()


class Lfm2RMSNorm(Qwen3RMSNorm):
    pass


class Lfm2RotaryEmbedding(Qwen3RotaryEmbedding):
    pass


class Lfm2Attention(Qwen3Attention):
    pass


class Lfm2MLP(Qwen3MLP):
    pass


def apply_mask_to_padding_states(hidden_states, attention_mask):
    """Zero hidden states at padding positions before a stateful convolution."""
    if attention_mask is not None:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
    return hidden_states


class Lfm2ShortConv(nn.Module):
    def __init__(self, config: Lfm2Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.L_cache = config.conv_kernel_size
        self.bias = config.conv_bias

        self.conv = nn.Conv1d(
            in_channels=config.conv_dim,
            out_channels=config.conv_dim,
            kernel_size=self.L_cache,
            groups=config.conv_dim,
            bias=self.bias,
            padding=self.L_cache - 1,
        )
        self.in_proj = nn.Linear(config.conv_dim, 3 * config.conv_dim, bias=self.bias)
        self.out_proj = nn.Linear(config.conv_dim, config.conv_dim, bias=self.bias)

    def cuda_kernels_forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Optional[Lfm2Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        BCx = self.in_proj(hidden_states).transpose(-1, -2)
        B, C, x = BCx.chunk(3, dim=-2)
        Bx = B * x
        Bx = apply_mask_to_padding_states(Bx.transpose(-1, -2), attention_mask).transpose(-1, -2)

        conv_weights = self.conv.weight.view(self.conv.weight.size(0), self.conv.weight.size(2))
        if cache_params is not None and cache_position[0] > 0:
            conv_out = causal_conv1d_update(
                Bx.squeeze(-1),
                cache_params.conv_cache[self.layer_idx],
                conv_weights,
                self.conv.bias,
                None,
            )
            conv_out = conv_out.unsqueeze(-1)
        else:
            if cache_params is not None:
                conv_state = nn.functional.pad(Bx, (self.L_cache - Bx.shape[-1], 0))
                cache_params.conv_cache[self.layer_idx].copy_(conv_state)
            conv_out = causal_conv1d_fn(Bx, conv_weights, self.conv.bias, activation=None)

        y = C * conv_out
        return self.out_proj(y.transpose(-1, -2).contiguous())

    def slow_forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Optional[Lfm2Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        seqlen = hidden_states.shape[1]
        BCx = self.in_proj(hidden_states).transpose(-1, -2)
        B, C, x = BCx.chunk(3, dim=-2)
        Bx = B * x
        Bx = apply_mask_to_padding_states(Bx.transpose(-1, -2), attention_mask).transpose(-1, -2)

        if cache_params is not None and cache_position[0] > 0:
            conv_state = cache_params.conv_cache[self.layer_idx]
            cache_position = cache_position.clamp(0, self.L_cache - 1)
            conv_state = conv_state.roll(shifts=-1, dims=-1)
            conv_state[:, :, cache_position] = Bx.to(device=conv_state.device, dtype=conv_state.dtype)
            cache_params.conv_cache[self.layer_idx].copy_(conv_state)
            conv_out = torch.sum(conv_state.to(Bx.device) * self.conv.weight[:, 0, :], dim=-1)
            if self.bias:
                conv_out += self.conv.bias
            conv_out = conv_out.unsqueeze(-1)
        else:
            if cache_params is not None:
                conv_state = nn.functional.pad(Bx, (self.L_cache - Bx.shape[-1], 0))
                cache_params.conv_cache[self.layer_idx].copy_(conv_state)
            conv_out = self.conv(Bx)[..., :seqlen]

        y = C * conv_out
        y = y.transpose(-1, -2).contiguous()
        return self.out_proj(y)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Optional[Lfm2Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        if is_fast_path_available and "cuda" in hidden_states.device.type and not torch._dynamo.is_compiling():
            return self.cuda_kernels_forward(hidden_states, cache_params, cache_position, attention_mask)
        return self.slow_forward(hidden_states, cache_params, cache_position, attention_mask)


class Lfm2DecoderLayer(Qwen3DecoderLayer):
    def __init__(self, config: Lfm2Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "conv":
            del self.self_attn
            self.conv = Lfm2ShortConv(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == "conv":
            hidden_states = self.conv(
                hidden_states,
                cache_params=past_key_value,
                cache_position=cache_position,
                attention_mask=attention_mask,
            )
        else:
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


@auto_docstring
class Lfm2PreTrainedModel(Qwen3PreTrainedModel):
    config_class = Lfm2Config
    _no_split_modules = ["Lfm2DecoderLayer"]
    _supports_cache_class = True
    _supports_static_cache = False
    _supports_quantized_cache = False
    _is_stateful = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, Lfm2RMSNorm):
            module.weight.data.fill_(1.0)


@auto_docstring
class Lfm2Model(Qwen3Model, Lfm2PreTrainedModel):
    def __init__(self, config: Lfm2Config):
        Lfm2PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Lfm2DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Lfm2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Lfm2RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    @check_model_inputs
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = Lfm2Cache(
                config=self.config,
                max_batch_size=inputs_embeds.shape[0],
                dtype=self.dtype,
                device=self.device,
            )
        if past_key_values is not None and not isinstance(past_key_values, Lfm2Cache):
            raise TypeError("LFM2 requires an `Lfm2Cache` when `past_key_values` is provided.")

        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        if cache_position is None:
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if not isinstance(attention_mask, dict):
            causal_mask = create_causal_mask(
                config=self.config,
                input_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
            conv_attention_mask = attention_mask
            if attention_mask is not None and attention_mask.ndim == 2:
                if attention_mask.shape[1] != inputs_embeds.shape[1]:
                    conv_attention_mask = attention_mask[:, cache_position]
            else:
                conv_attention_mask = None
            mask_mapping = {"full_attention": causal_mask, "conv": conv_attention_mask}
        else:
            mask_mapping = attention_mask

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=mask_mapping[decoder_layer.layer_type],
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        if past_key_values is not None:
            past_key_values._seen_tokens = past_seen_tokens + inputs_embeds.shape[1]
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


@auto_docstring
class Lfm2ForCausalLM(Qwen3ForCausalLM, Lfm2PreTrainedModel):
    def __init__(self, config: Lfm2Config):
        Lfm2PreTrainedModel.__init__(self, config)
        self.model = Lfm2Model(config)
        self.vocab_size = config.vocab_size
        self.tie_word_embeddings = config.tie_word_embeddings
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(
        self,
        **super_kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, Lfm2ForCausalLM

        >>> model = Lfm2ForCausalLM.from_pretrained("LiquidAI/LFM2-1.2B")
        >>> tokenizer = AutoTokenizer.from_pretrained("LiquidAI/LFM2-1.2B")
        >>> prompt = "What is C. elegans?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)  # doctest: +SKIP
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]  # doctest: +SKIP
        ```"""
        return super().forward(**super_kwargs)

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        **kwargs,
    ):
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(past_seen_tokens, input_ids.shape[1], device=input_ids.device)
        if use_cache and past_key_values is None:
            past_key_values = Lfm2Cache(self.config, input_ids.shape[0], dtype=self.dtype, device=self.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        return GenerationMixin.prepare_inputs_for_generation(
            self,
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            **kwargs,
        )

    def _supports_default_dynamic_cache(self) -> bool:
        return False


__all__ = ["Lfm2Config", "Lfm2ForCausalLM", "Lfm2Model", "Lfm2PreTrainedModel"]
