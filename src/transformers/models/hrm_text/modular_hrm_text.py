# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch HRM-Text model."""

from collections.abc import Callable

import torch
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...generation import GenerationMixin
from ...masking_utils import create_causal_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..gemma.modeling_gemma import GemmaMLP, GemmaTextScaledWordEmbedding
from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from .configuration_hrm_text import HrmTextConfig


logger = logging.get_logger(__name__)


class HrmTextRotaryEmbedding(LlamaRotaryEmbedding):
    pass


class HrmTextScaledEmbedding(GemmaTextScaledWordEmbedding):
    pass


class HrmTextMLP(GemmaMLP):
    def __init__(self, config: HrmTextConfig):
        super().__init__(config)
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        del self.gate_proj
        del self.up_proj

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(self.act_fn(gate) * up)


class HrmTextAttention(LlamaAttention):
    def __init__(self, config: HrmTextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        del self.q_proj
        del self.k_proj
        del self.v_proj
        num_projected_heads = 2 * config.num_attention_heads + 2 * config.num_key_value_heads
        self.gqkv_proj = nn.Linear(config.hidden_size, num_projected_heads * self.head_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        cache_layer_idx: int | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        num_key_value_heads = self.config.num_key_value_heads
        gqkv = self.gqkv_proj(hidden_states).view(
            *input_shape, 2 * self.config.num_attention_heads + 2 * num_key_value_heads, self.head_dim
        )
        gate, query_states, key_states, value_states = gqkv.split(
            [
                self.config.num_attention_heads,
                self.config.num_attention_heads,
                num_key_value_heads,
                num_key_value_heads,
            ],
            dim=-2,
        )

        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            layer_idx = self.layer_idx if cache_layer_idx is None else cache_layer_idx
            key_states, value_states = past_key_values.update(key_states, value_states, layer_idx)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = torch.sigmoid(gate) * attn_output
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class HrmTextRMSNorm(LlamaRMSNorm):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__(hidden_size, eps)
        del self.weight
        self.register_buffer("weight", torch.ones(hidden_size), persistent=False)


class HrmTextDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: HrmTextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        del self.self_attn
        self.attn = HrmTextAttention(config, layer_idx)
        self.mlp = HrmTextMLP(config)
        self.input_layernorm = HrmTextRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = HrmTextRMSNorm(config.hidden_size, config.rms_norm_eps)
        # Keep Llama's forward without registering a duplicate attention module in the state dict.
        object.__setattr__(self, "self_attn", self.attn)


class HrmTextStack(nn.Module):
    def __init__(self, config: HrmTextConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(
            [HrmTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = HrmTextRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_injection: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        past_key_values: Cache | None = None,
        cache_offset: int = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        hidden_states = hidden_states + input_injection
        for layer_idx, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
                past_key_values=past_key_values,
                cache_layer_idx=cache_offset + layer_idx,
                **kwargs,
            )
        return self.norm(hidden_states)


def _trunc_normal_init_(tensor: torch.Tensor) -> None:
    if getattr(tensor, "_is_hf_initialized", False):
        return
    init.normal_(tensor, std=1.0)
    tensor.fmod_(3.0).mul_(1.014762601732121)


@auto_docstring
class HrmTextPreTrainedModel(LlamaPreTrainedModel):
    config: HrmTextConfig

    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, HrmTextModel):
            _trunc_normal_init_(module.z_L_init)
        elif isinstance(module, HrmTextScaledEmbedding):
            init.constant_(module.embed_scale, module.scalar_embed_scale)


@auto_docstring
class HrmTextModel(HrmTextPreTrainedModel):
    def __init__(self, config: HrmTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = HrmTextScaledEmbedding(
            config.vocab_size, config.hidden_size, None, embed_scale=config.embedding_scale
        )
        self.H_module = HrmTextStack(config)
        self.L_module = HrmTextStack(config)
        self.register_buffer("z_L_init", torch.empty(config.hidden_size), persistent=True)
        self.rotary_emb = HrmTextRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring(
        custom_args="""
        prefix_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Boolean mask marking tokens in the bidirectional prefix. Unmarked tokens use causal attention. If omitted,
            every token uses causal attention. Padding is controlled independently by `attention_mask`.
        """
    )
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        prefix_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if isinstance(attention_mask, dict):
            causal_mask = attention_mask[self.config.layer_types[0]]
        else:
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            if self.config.prefix_lm and prefix_mask is not None:
                mask_kwargs["block_sequence_ids"] = torch.where(prefix_mask, 0, -1)
            causal_mask = create_causal_mask(**mask_kwargs)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)

        z_H = inputs_embeds
        z_L = self.z_L_init
        cache_offset = 0
        for h_idx in range(self.config.H_cycles):
            for l_idx in range(self.config.L_cycles):
                with torch.set_grad_enabled(
                    torch.is_grad_enabled() and l_idx >= self.config.L_cycles - self.config.L_bp_steps[h_idx]
                ):
                    z_L = self.L_module(
                        z_L,
                        z_H,
                        attention_mask=causal_mask,
                        position_embeddings=position_embeddings,
                        past_key_values=past_key_values,
                        cache_offset=cache_offset,
                        **kwargs,
                    )
                cache_offset += self.config.num_hidden_layers
            z_H = self.H_module(
                z_H,
                z_L,
                attention_mask=causal_mask,
                position_embeddings=position_embeddings,
                past_key_values=past_key_values,
                cache_offset=cache_offset,
                **kwargs,
            )
            cache_offset += self.config.num_hidden_layers

        return BaseModelOutputWithPast(
            last_hidden_state=z_H,
            past_key_values=past_key_values if use_cache else None,
        )


@auto_docstring
class HrmTextForCausalLM(LlamaForCausalLM, HrmTextPreTrainedModel, GenerationMixin):
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        prefix_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        prefix_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
            Boolean mask marking tokens in the bidirectional prefix. Unmarked tokens use causal attention. If omitted,
            every token uses causal attention. Padding is controlled independently by `attention_mask`.

        Example:

        ```python
        >>> from transformers import AutoModelForCausalLM, AutoTokenizer

        >>> checkpoint = "sapientinc/HRM-Text-1B"
        >>> model = AutoModelForCausalLM.from_pretrained(checkpoint)
        >>> tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        >>> inputs = tokenizer("1 + 1 =", return_tensors="pt")
        >>> outputs = model.generate(**inputs, max_new_tokens=20)
        >>> tokenizer.decode(outputs[0])
        ```
        """
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            prefix_mask=prefix_mask,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = ["HrmTextForCausalLM", "HrmTextModel", "HrmTextPreTrainedModel"]
