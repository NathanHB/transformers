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
"""PyTorch ERNIE-4.5-MoE model."""

from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from ...cache_utils import Cache, DynamicCache
from ...masking_utils import create_causal_mask
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import OutputRecorder, check_model_inputs
from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeMLP
from .configuration_ernie4_5_moe import Ernie4_5_MoEConfig


class Ernie4_5_MoERMSNorm(LlamaRMSNorm):
    pass


class Ernie4_5_MoERotaryEmbedding(LlamaRotaryEmbedding):
    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, None, :].float()
        position_ids_expanded = position_ids[..., None].float()
        freqs = inv_freq_expanded * position_ids_expanded
        cos = torch.cos(freqs) * self.attention_scaling
        sin = torch.sin(freqs) * self.attention_scaling
        return cos, sin


def rotate_half(x):
    """Rotate adjacent pairs of hidden dimensions."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).reshape(x.shape)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Apply interleaved rotary embeddings in float32, independently for each batch row."""
    sin = torch.stack([sin, sin], dim=-1).reshape(*sin.shape[:-1], -1).unsqueeze(unsqueeze_dim)
    cos = torch.stack([cos, cos], dim=-1).reshape(*cos.shape[:-1], -1).unsqueeze(unsqueeze_dim)
    input_dtype = q.dtype
    q_embed = q.float() * cos + rotate_half(q).float() * sin
    k_embed = k.float() * cos + rotate_half(k).float() * sin
    return q_embed.to(input_dtype), k_embed.to(input_dtype)


class Ernie4_5_MoEAttention(LlamaAttention):
    pass


class Ernie4_5_MoEMLP(Qwen3MoeMLP):
    def __init__(self, config, intermediate_size=None):
        super().__init__(config, intermediate_size)
        if config.mlp_bias:
            for name in ("gate_proj", "up_proj", "down_proj"):
                projection = getattr(self, name)
                setattr(
                    self,
                    name,
                    nn.Linear(projection.in_features, projection.out_features, bias=True),
                )


class Ernie4_5_MoEStatics(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(1, config.num_experts, dtype=torch.float32), requires_grad=False
        )

    def forward(self):
        return self.e_score_correction_bias


class Ernie4_5_MoESparseMoeBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.gate = nn.Linear(config.hidden_size, self.num_experts, bias=False, dtype=torch.float32)
        if config.moe_gate_act == "softmax":
            self.gate_act = lambda x: F.softmax(x, dim=-1)
        elif config.moe_gate_act == "sigmoid":
            self.gate_act = F.sigmoid
        else:
            raise ValueError(f"{config.moe_gate_act} is not supported.")

        self.experts = nn.ModuleList(
            [Ernie4_5_MoEMLP(config, intermediate_size=config.moe_intermediate_size) for _ in range(self.num_experts)]
        )
        if config.moe_use_aux_free:
            self.moe_statics = Ernie4_5_MoEStatics(config)
        self.shared_experts = (
            Ernie4_5_MoEMLP(config, intermediate_size=config.moe_intermediate_size * config.num_shared_experts)
            if config.num_shared_experts > 0
            else None
        )

    def forward(self, hidden_states):
        original_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        num_tokens, hidden_dim = hidden_states.shape
        flat_hidden_states = hidden_states

        router_logits = self.gate(hidden_states.float())
        routing_weights = self.gate_act(router_logits)
        if hasattr(self, "moe_statics"):
            selected_experts = torch.topk(routing_weights + self.moe_statics(), self.top_k, dim=-1).indices
            routing_weights = torch.gather(routing_weights, dim=-1, index=selected_experts)
        else:
            routing_weights, selected_experts = torch.topk(routing_weights, self.top_k, dim=-1)

        routing_weights = routing_weights / torch.clamp(routing_weights.sum(dim=-1, keepdim=True), min=1e-12)
        routing_weights = routing_weights.to(hidden_states.dtype)

        # Keep route-order combination, as in the released implementation, but impose no expert capacity.
        expert_outputs = hidden_states.new_zeros((num_tokens, self.top_k, hidden_dim))
        for expert_idx, expert in enumerate(self.experts):
            token_indices, route_indices = torch.where(selected_experts == expert_idx)
            if token_indices.numel() > 0:
                expert_outputs[token_indices, route_indices] = expert(hidden_states[token_indices])

        hidden_states = torch.matmul(routing_weights.unsqueeze(1), expert_outputs).squeeze(1)
        if self.shared_experts is not None:
            hidden_states = hidden_states + self.shared_experts(flat_hidden_states)
        hidden_states = hidden_states.reshape(original_shape)
        return hidden_states, router_logits


class Ernie4_5_MoEDecoderLayer(LlamaDecoderLayer, nn.Module):
    def __init__(self, config, layer_idx):
        nn.Module.__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Ernie4_5_MoEAttention(config, layer_idx)

        moe_layer_start_index = (
            min(config.moe_layer_start_index)
            if isinstance(config.moe_layer_start_index, (tuple, list))
            else config.moe_layer_start_index
        )
        moe_layer_end_index = (
            max(config.moe_layer_end_index)
            if isinstance(config.moe_layer_end_index, (tuple, list))
            else config.moe_layer_end_index
        )
        if (
            config.num_experts > 0
            and (layer_idx + 1) % config.moe_layer_interval == 0
            and layer_idx >= moe_layer_start_index
            and layer_idx <= moe_layer_end_index
        ):
            self.mlp = Ernie4_5_MoESparseMoeBlock(config)
        else:
            self.mlp = Ernie4_5_MoEMLP(config, intermediate_size=config.intermediate_size)

        self.input_layernorm = Ernie4_5_MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Ernie4_5_MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_dropout = nn.Dropout(config.residual_dropout)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        use_cache=False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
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
        hidden_states = residual + self.residual_dropout(hidden_states)

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        hidden_states = residual + self.residual_dropout(hidden_states)
        return hidden_states


@auto_docstring
class Ernie4_5_MoEPreTrainedModel(LlamaPreTrainedModel):
    _supports_static_cache = False
    _can_record_outputs = {
        "router_logits": OutputRecorder(Ernie4_5_MoESparseMoeBlock, index=1),
        "hidden_states": Ernie4_5_MoEDecoderLayer,
        "attentions": Ernie4_5_MoEAttention,
    }

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, Ernie4_5_MoERMSNorm):
            module.weight.data.fill_(1.0)
        elif isinstance(module, Ernie4_5_MoEStatics):
            module.e_score_correction_bias.data.zero_()


@auto_docstring
class Ernie4_5_MoEModel(LlamaModel):
    def __init__(self, config: Ernie4_5_MoEConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Ernie4_5_MoEDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Ernie4_5_MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Ernie4_5_MoERotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        self.mtp_block = nn.ModuleList(
            [Ernie4_5_MoEDecoderLayer(config, layer_idx) for layer_idx in range(config.num_nextn_predict_layers)]
        )
        self.mtp_emb_norm = nn.ModuleList(
            [
                Ernie4_5_MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                for _ in range(config.num_nextn_predict_layers)
            ]
        )
        self.mtp_hidden_norm = nn.ModuleList(
            [
                Ernie4_5_MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                for _ in range(config.num_nextn_predict_layers)
            ]
        )
        self.mtp_linear_proj = nn.ModuleList(
            [
                nn.Linear(config.hidden_size * 2, config.hidden_size, bias=config.mlp_bias)
                for _ in range(config.num_nextn_predict_layers)
            ]
        )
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
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        inputs_embeds = inputs_embeds.to(self.embed_tokens.weight.dtype)
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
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

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)


class Ernie4_5_MoEForCausalLM(LlamaForCausalLM):
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_router_logits: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithPast:
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "Ernie4_5_MoEForCausalLM",
    "Ernie4_5_MoEModel",
    "Ernie4_5_MoEPreTrainedModel",
]
