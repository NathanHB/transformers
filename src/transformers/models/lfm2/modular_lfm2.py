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

import copy
from typing import Optional, Union

import torch
from torch import nn

from ...cache_utils import DynamicCache
from ...configuration_utils import PretrainedConfig
from ...masking_utils import create_causal_mask
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, logging
from ...utils.generic import check_model_inputs
from ...utils.import_utils import is_causal_conv1d_available
from ..gemma.modeling_gemma import GemmaModel
from ..llama.modeling_llama import LlamaForCausalLM, LlamaMLP, LlamaPreTrainedModel, LlamaRMSNorm, LlamaRotaryEmbedding
from ..qwen3.modeling_qwen3 import Qwen3Attention


if is_causal_conv1d_available():
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
else:
    causal_conv1d_fn, causal_conv1d_update = None, None


logger = logging.get_logger(__name__)

_CHECKPOINT_FOR_DOC = "LiquidAI/LFM2-1.2B"


class Lfm2Config(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of an [`Lfm2Model`]. Instantiating a configuration with
    the defaults will yield the configuration of [LiquidAI/LFM2-1.2B](https://huggingface.co/LiquidAI/LFM2-1.2B).

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 65536):
            Vocabulary size of the LFM2 model.
        hidden_size (`int`, *optional*, defaults to 2048):
            Dimension of the hidden representations.
        num_hidden_layers (`int`, *optional*, defaults to 16):
            Number of hidden layers in the decoder.
        pad_token_id (`int`, *optional*, defaults to 0):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 1):
            Beginning-of-stream token id.
        eos_token_id (`int`, *optional*, defaults to 7):
            End-of-stream token id.
        tie_word_embeddings (`bool`, *optional*, defaults to `True`):
            Whether to tie the input and output word embeddings.
        rope_theta (`float`, *optional*, defaults to 1000000.0):
            Base period of the rotary position embeddings.
        max_position_embeddings (`int`, *optional*, defaults to 128000):
            Maximum sequence length supported by the model.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return past key values and convolution states.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            Epsilon used by the RMS normalization layers.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weight matrices.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            Number of key and value heads used for grouped-query attention.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout ratio for the attention probabilities.
        mlp_bias (`bool`, *optional*, defaults to `False`):
            Whether the feed-forward projections use biases.
        conv_L_cache (`int`, *optional*, defaults to 3):
            Width of the short convolution kernel and its cached state.
        block_ff_dim (`int`, *optional*, defaults to 12288):
            Feed-forward dimension before the SwiGLU adjustment.
        block_multiple_of (`int`, *optional*, defaults to 256):
            Multiple to which the adjusted feed-forward dimension is rounded.
        full_attn_idxs (`list[int]`, *optional*, defaults to `[2, 5, 8, 10, 12, 14]`):
            Indices of layers that use full attention. All other layers use short convolutions.
        rope_scaling (`dict`, *optional*):
            Configuration for scaled rotary position embeddings.
    """

    model_type = "lfm2"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {"norm_eps": "rms_norm_eps", "block_dim": "hidden_size", "conv_dim": "hidden_size"}

    def __init__(
        self,
        vocab_size=65536,
        hidden_size=2048,
        num_hidden_layers=16,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=7,
        tie_word_embeddings=True,
        rope_theta=1000000.0,
        max_position_embeddings=128000,
        use_cache=True,
        rms_norm_eps=1e-5,
        initializer_range=0.02,
        num_attention_heads=32,
        num_key_value_heads=8,
        attention_dropout=0.0,
        mlp_bias=False,
        conv_L_cache=3,
        block_ff_dim=12288,
        block_multiple_of=256,
        full_attn_idxs=[2, 5, 8, 10, 12, 14],
        rope_scaling=None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.max_position_embeddings = max_position_embeddings
        self.use_cache = use_cache
        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.attention_dropout = attention_dropout
        self.attention_bias = False
        self.hidden_act = "silu"
        self.mlp_bias = mlp_bias
        self.conv_L_cache = conv_L_cache
        self.block_ff_dim = block_ff_dim
        self.block_multiple_of = block_multiple_of
        self.full_attn_idxs = full_attn_idxs

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def conv_dim(self):
        return self.hidden_size

    @property
    def block_dim(self):
        return self.hidden_size

    @property
    def layer_types(self):
        return ["full_attention" if i in self.full_attn_idxs else "convolution" for i in range(self.num_hidden_layers)]

    @property
    def layers_block_type(self):
        return ["attention" if i in self.full_attn_idxs else "conv" for i in range(self.num_hidden_layers)]


class Lfm2RMSNorm(LlamaRMSNorm):
    pass


class Lfm2RotaryEmbedding(LlamaRotaryEmbedding):
    pass


class Lfm2Cache(DynamicCache):
    """Dynamic cache storing attention key/value states and short-convolution states."""

    def __init__(
        self,
        config: Lfm2Config,
        max_batch_size: int,
        dtype: torch.dtype = torch.float32,
        device: Optional[Union[torch.device, str]] = None,
    ):
        super().__init__()
        self.full_attn_idxs = config.full_attn_idxs
        self.conv_L_cache = config.conv_L_cache
        self._seen_tokens = 0
        self.key_cache = [torch.tensor([]) for _ in range(config.num_hidden_layers)]
        self.value_cache = [torch.tensor([]) for _ in range(config.num_hidden_layers)]
        self.conv_cache = [
            torch.zeros(max_batch_size, config.conv_dim, config.conv_L_cache, dtype=dtype, device=device)
            for _ in range(config.num_hidden_layers)
        ]

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        layer_idx = self.full_attn_idxs[0] if layer_idx not in self.full_attn_idxs else layer_idx
        if len(self.key_cache) > layer_idx and self.key_cache[layer_idx].numel() > 0:
            return self.key_cache[layer_idx].shape[-2]
        return self._seen_tokens

    def reorder_cache(self, beam_idx: torch.LongTensor):
        super().reorder_cache(beam_idx)
        for layer_idx in range(len(self.conv_cache)):
            device = self.conv_cache[layer_idx].device
            self.conv_cache[layer_idx] = self.conv_cache[layer_idx].index_select(0, beam_idx.to(device))

    def reset(self):
        self._seen_tokens = 0
        for conv_state in self.conv_cache:
            conv_state.zero_()

    def crop(self, max_length: int):
        raise NotImplementedError("Lfm2Cache cannot restore earlier convolution states when cropping")


class Lfm2Attention(Qwen3Attention):
    def __init__(self, config: Lfm2Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_layernorm = self._modules.pop("q_norm")
        self.k_layernorm = self._modules.pop("k_norm")
        self.out_proj = self._modules.pop("o_proj")

    @property
    def q_norm(self):
        return self.q_layernorm

    @property
    def k_norm(self):
        return self.k_layernorm

    @property
    def o_proj(self):
        return self.out_proj


class Lfm2MLP(LlamaMLP):
    def __init__(self, config: Lfm2Config):
        config = copy.deepcopy(config)
        ff_dim = int(2 * config.block_ff_dim / 3)
        config.intermediate_size = config.block_multiple_of * (
            (ff_dim + config.block_multiple_of - 1) // config.block_multiple_of
        )
        super().__init__(config)
        self.hidden_size = config.block_dim
        self.w1 = self._modules.pop("gate_proj")
        self.w3 = self._modules.pop("up_proj")
        self.w2 = self._modules.pop("down_proj")

    @property
    def gate_proj(self):
        return self.w1

    @property
    def up_proj(self):
        return self.w3

    @property
    def down_proj(self):
        return self.w2


def apply_mask_to_padding_states(hidden_states, attention_mask):
    if attention_mask is not None:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
    return hidden_states


class Lfm2ShortConv(nn.Module):
    def __init__(self, config: Lfm2Config, dim: int, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.L_cache = config.conv_L_cache
        self.conv = nn.Conv1d(
            in_channels=dim,
            out_channels=dim,
            kernel_size=self.L_cache,
            groups=dim,
            bias=False,
            padding=self.L_cache - 1,
        )
        self.in_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def cuda_kernels_forward(
        self,
        x: torch.Tensor,
        cache_params: Optional[Lfm2Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        seqlen = x.shape[1]
        x = apply_mask_to_padding_states(x, attention_mask)
        BCx = self.in_proj(x).transpose(-1, -2)
        B, C, x = BCx.chunk(3, dim=-2)
        Bx = B * x
        if attention_mask is not None:
            Bx = Bx * attention_mask[:, None, :].to(Bx.dtype)

        conv_weights = self.conv.weight.view(self.conv.weight.size(0), self.conv.weight.size(2))
        if cache_params is not None and cache_position[0] > 0:
            conv_out = causal_conv1d_update(
                Bx.squeeze(-1),
                cache_params.conv_cache[self.layer_idx],
                conv_weights,
                self.conv.bias,
                None,
            ).unsqueeze(-1)
        else:
            if cache_params is not None:
                conv_state = nn.functional.pad(Bx, (self.L_cache - Bx.shape[-1], 0))
                cache_params.conv_cache[self.layer_idx].copy_(conv_state)
            conv_out = causal_conv1d_fn(Bx, conv_weights, self.conv.bias, activation=None)

        y = C * conv_out[..., :seqlen]
        return self.out_proj(y.transpose(-1, -2).contiguous())

    def slow_forward(
        self,
        x: torch.Tensor,
        cache_params: Optional[Lfm2Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        seqlen = x.shape[1]
        x = apply_mask_to_padding_states(x, attention_mask)
        BCx = self.in_proj(x).transpose(-1, -2)
        B, C, x = BCx.chunk(3, dim=-2)
        Bx = B * x
        if attention_mask is not None:
            Bx = Bx * attention_mask[:, None, :].to(Bx.dtype)

        if cache_params is not None and cache_position[0] > 0:
            conv_state = cache_params.conv_cache[self.layer_idx]
            cache_position = cache_position.clamp(0, self.L_cache - 1)
            conv_state = conv_state.roll(shifts=-1, dims=-1)
            conv_state[:, :, cache_position] = Bx.to(device=conv_state.device, dtype=conv_state.dtype)
            cache_params.conv_cache[self.layer_idx].copy_(conv_state)
            conv_out = torch.sum(conv_state.to(Bx.device) * self.conv.weight[:, 0, :], dim=-1)
            conv_out = conv_out.unsqueeze(-1)
        else:
            if cache_params is not None:
                conv_state = nn.functional.pad(Bx, (self.L_cache - Bx.shape[-1], 0))
                cache_params.conv_cache[self.layer_idx].copy_(conv_state)
            conv_out = self.conv(Bx)[..., :seqlen]

        y = C * conv_out
        return self.out_proj(y.transpose(-1, -2).contiguous())

    def forward(
        self,
        x: torch.Tensor,
        cache_params: Optional[Lfm2Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        if (
            causal_conv1d_fn is not None
            and causal_conv1d_update is not None
            and "cuda" in x.device.type
            and not torch._dynamo.is_compiling()
        ):
            return self.cuda_kernels_forward(x, cache_params, cache_position, attention_mask)
        return self.slow_forward(x, cache_params, cache_position, attention_mask)


class Lfm2DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Lfm2Config, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "full_attention":
            self.self_attn = Lfm2Attention(config, layer_idx)
        else:
            self.conv = Lfm2ShortConv(config, dim=config.conv_dim, layer_idx=layer_idx)
        self.feed_forward = Lfm2MLP(config)
        self.operator_norm = Lfm2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn_norm = Lfm2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Lfm2Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.operator_norm(hidden_states)
        if self.layer_type == "full_attention":
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_value=past_key_value,
                cache_position=cache_position,
                **kwargs,
            )
        else:
            hidden_states = self.conv(
                hidden_states,
                cache_params=past_key_value,
                cache_position=cache_position,
                attention_mask=attention_mask,
            )
        hidden_states = residual + hidden_states
        return hidden_states + self.feed_forward(self.ffn_norm(hidden_states))


@auto_docstring
class Lfm2PreTrainedModel(LlamaPreTrainedModel):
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
class Lfm2Model(GemmaModel):
    def __init__(self, config: Lfm2Config):
        super().__init__(config)
        del self.norm
        del self.rotary_emb
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Lfm2DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.pos_emb = Lfm2RotaryEmbedding(config)
        self.embedding_norm = Lfm2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    @check_model_inputs
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Lfm2Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        use_cache = use_cache if use_cache is not None else self.config.use_cache
        if use_cache and past_key_values is None:
            past_key_values = Lfm2Cache(
                config=self.config,
                max_batch_size=inputs_embeds.shape[0],
                dtype=self.dtype,
                device=self.device,
            )

        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        if cache_position is None:
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
        conv_attention_mask = attention_mask if cache_position[0] == 0 else None

        hidden_states = inputs_embeds
        position_embeddings = self.pos_emb(hidden_states, position_ids)
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            layer_mask = conv_attention_mask if decoder_layer.layer_type == "convolution" else causal_mask
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=layer_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        if past_key_values is not None:
            past_key_values._seen_tokens = past_seen_tokens + inputs_embeds.shape[1]

        hidden_states = self.embedding_norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


@auto_docstring
class Lfm2ForCausalLM(LlamaForCausalLM):
    def __init__(self, config: Lfm2Config):
        super().__init__(config)
        self.model = Lfm2Model(config)
        self._tied_weights_keys = ["lm_head.weight"] if config.tie_word_embeddings else None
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
        >>> inputs = tokenizer("The future of edge AI is", return_tensors="pt")
        >>> generate_ids = model.generate(**inputs, max_new_tokens=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]
        ```"""
        return super().forward(**super_kwargs)

    def _supports_default_dynamic_cache(self) -> bool:
        return False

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
        empty_past_kv = past_key_values is None or past_key_values.get_seq_length() == 0
        if not empty_past_kv:
            if inputs_embeds is not None or cache_position[-1] >= input_ids.shape[1]:
                input_ids = input_ids[:, -cache_position.shape[0] :]
            elif input_ids.shape[1] != cache_position.shape[0]:
                input_ids = input_ids[:, cache_position]
        elif use_cache:
            past_key_values = Lfm2Cache(self.config, input_ids.shape[0], dtype=self.dtype, device=self.device)

        if inputs_embeds is not None and (empty_past_kv or input_ids.shape[1] == 0):
            if not empty_past_kv:
                inputs_embeds = inputs_embeds[:, -cache_position.shape[0] :]
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids.contiguous()}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
            }
        )
        return model_inputs


__all__ = ["Lfm2Config", "Lfm2ForCausalLM", "Lfm2Model", "Lfm2PreTrainedModel"]
