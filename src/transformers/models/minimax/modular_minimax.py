# coding=utf-8
# Copyright 2025 MiniMax AI and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch MiniMax model."""

import math
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from ...cache_utils import Cache, DynamicCache
from ...generation import GenerationMixin
from ...masking_utils import create_causal_mask, create_sliding_window_causal_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS
from ...processing_utils import Unpack
from ...utils import auto_docstring, can_return_tuple, logging
from ..mistral.modeling_mistral import MistralMLP
from ..mixtral.modeling_mixtral import (
    MixtralAttention,
    MixtralBlockSparseTop2MLP,
    MixtralForCausalLM,
    MixtralModel,
    MixtralPreTrainedModel,
    MixtralRMSNorm,
    MixtralSparseMoeBlock,
    load_balancing_loss_func,
)
from .configuration_minimax import MiniMaxConfig


logger = logging.get_logger(__name__)


class MiniMaxCache(DynamicCache):
    """Dynamic cache holding both full-attention KV states and lightning-attention states."""

    def __init__(self, attn_type_list=None, _distributed_cache_data=None):
        super().__init__(_distributed_cache_data)
        self.attn_type_list = list(attn_type_list) if attn_type_list is not None else None
        self.linear_cache = []

    def _ensure_layer(self, layer_idx):
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(torch.tensor([]))
            self.value_cache.append(torch.tensor([]))
        while len(self.linear_cache) <= layer_idx:
            self.linear_cache.append(None)

    def get_linear_state(self, layer_idx):
        if layer_idx >= len(self.linear_cache):
            return None
        return self.linear_cache[layer_idx]

    def update_linear(self, state, layer_idx, seq_length):
        self._ensure_layer(layer_idx)
        if layer_idx == 0:
            self._seen_tokens += seq_length
        self.linear_cache[layer_idx] = state
        return state

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self._ensure_layer(layer_idx)
        return super().update(key_states, value_states, layer_idx, cache_kwargs)

    def get_seq_length(self, layer_idx=0):
        return self._seen_tokens

    def reorder_cache(self, beam_idx):
        super().reorder_cache(beam_idx)
        for layer_idx, state in enumerate(self.linear_cache):
            if state is not None:
                self.linear_cache[layer_idx] = state.index_select(0, beam_idx.to(state.device))

    def batch_repeat_interleave(self, repeats):
        super().batch_repeat_interleave(repeats)
        self.linear_cache = [
            state.repeat_interleave(repeats, dim=0) if state is not None else None for state in self.linear_cache
        ]

    def batch_select_indices(self, indices):
        super().batch_select_indices(indices)
        self.linear_cache = [state[indices] if state is not None else None for state in self.linear_cache]

    def batch_split(self, full_batch_size, split_size):
        out = []
        for start in range(0, full_batch_size, split_size):
            current = MiniMaxCache(self.attn_type_list)
            current._seen_tokens = self._seen_tokens
            current.key_cache = [tensor[start : start + split_size] for tensor in self.key_cache]
            current.value_cache = [tensor[start : start + split_size] for tensor in self.value_cache]
            current.linear_cache = [
                state[start : start + split_size] if state is not None else None for state in self.linear_cache
            ]
            out.append(current)
        return out

    def to_legacy_cache(self):
        legacy_cache = ()
        for layer_idx in range(len(self.key_cache)):
            state = self.get_linear_state(layer_idx)
            if state is not None:
                legacy_cache += (state,)
            else:
                legacy_cache += ((self.key_cache[layer_idx], self.value_cache[layer_idx]),)
        return legacy_cache

    @classmethod
    def from_legacy_cache(cls, past_key_values, attn_type_list=None):
        cache = cls(attn_type_list)
        if past_key_values is None:
            return cache
        for layer_idx, layer_past in enumerate(past_key_values):
            if torch.is_tensor(layer_past):
                cache._ensure_layer(layer_idx)
                cache.linear_cache[layer_idx] = layer_past
            else:
                key_states, value_states = layer_past
                cache._ensure_layer(layer_idx)
                cache.key_cache[layer_idx] = key_states
                cache.value_cache[layer_idx] = value_states
                if key_states.ndim >= 3:
                    cache._seen_tokens = key_states.shape[-2]
        return cache


class MiniMaxRMSNorm(MixtralRMSNorm):
    pass


class MiniMaxRotaryEmbedding(nn.Module):
    def __init__(self, config: MiniMaxConfig, device=None):
        super().__init__()
        self.dim = config.rotary_dim
        self.base = config.rope_theta
        self.max_position_embeddings = config.max_position_embeddings
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float().to(device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    @torch.no_grad()
    def forward(self, x, position_ids):
        # The reference keeps its trigonometric tables in float32, irrespective
        # of the model dtype, and indexes them with position_ids.
        position = position_ids.to(device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(position.reshape(-1), self.inv_freq.float()).reshape(*position.shape, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos(), emb.sin()


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Apply rotary embeddings to the first `rotary_dim` dimensions only."""
    rot_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rot_dim], q[..., rot_dim:]
    k_rot, k_pass = k[..., :rot_dim], k[..., rot_dim:]
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat((q_embed, q_pass), dim=-1).to(q.dtype), torch.cat((k_embed, k_pass), dim=-1).to(k.dtype)


def repeat_kv(hidden_states, n_rep):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    return attn_output.transpose(1, 2).contiguous(), attn_weights


class MiniMaxAttention(MixtralAttention):
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        **kwargs: Unpack[FlashAttentionKwargs],
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=getattr(self.config, "sliding_window", None),
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class MiniMaxLightningAttention(nn.Module):
    """The blocked lightning-attention recurrence used by MiniMax-Text-01."""

    def __init__(self, config: MiniMaxConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.out_proj = nn.Linear(self.head_dim * self.num_heads, self.hidden_size, bias=False)
        self.act = F.silu if config.hidden_act in ("silu", "swish") else None
        if self.act is None:
            from ...activations import ACT2FN

            self.act = ACT2FN[config.hidden_act]
        self.norm = MiniMaxRMSNorm(self.head_dim * self.num_heads, eps=1e-6)
        self.qkv_proj = nn.Linear(self.hidden_size, 3 * self.head_dim * self.num_heads, bias=False)
        self.output_gate = nn.Linear(self.hidden_size, self.head_dim * self.num_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[MiniMaxCache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        slope_rate: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        x = hidden_states
        batch_size, seq_len, _ = x.shape
        qkv = self.act(self.qkv_proj(x))
        qkv = qkv.view(*qkv.size()[:-1], self.num_heads, -1)
        q, k, v = torch.split(qkv, [self.head_dim] * 3, dim=3)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        past_state = past_key_value.get_linear_state(self.layer_idx) if past_key_value is not None else None
        ratio = torch.exp(-slope_rate)

        if past_state is None:
            slope_rate = slope_rate.to(torch.float32)
            if attention_mask is not None:
                # Padding must not enter the recurrent state. Only the current
                # positions are masked when this is a cached, multi-token call.
                current_mask = attention_mask[:, -seq_len:]
                v = v * current_mask[:, None, :, None].to(dtype=v.dtype)

            block_size = 256
            num_blocks = (seq_len + block_size - 1) // block_size
            _, num_heads, _, head_dim = q.shape
            value_dim = v.shape[-1]
            array = torch.arange(block_size, device=q.device) + 1
            q_decay = torch.exp(-slope_rate * array.reshape(-1, 1))
            k_decay = torch.exp(-slope_rate * (block_size - array.reshape(-1, 1)))
            index = array[:, None] - array[None, :]
            s_index = slope_rate * index[None, None]
            s_index = torch.where(index >= 0, -s_index, float("-inf"))
            diag_decay = torch.exp(s_index)

            kv = torch.zeros(batch_size, num_heads, head_dim, value_dim, dtype=torch.float32, device=q.device)
            output = torch.empty(batch_size, num_heads, seq_len, value_dim, dtype=q.dtype, device=q.device)
            for block_idx in range(num_blocks):
                start = block_idx * block_size
                end = min(start + block_size, seq_len)
                block_len = end - start
                qi = q[:, :, start:end].contiguous()
                ki = k[:, :, start:end].contiguous()
                vi = v[:, :, start:end].contiguous()
                qkv_none_diag = torch.matmul(qi * q_decay[:, :block_len], kv).to(torch.float32)
                qk = (
                    torch.matmul(qi, ki.transpose(-1, -2)).to(torch.float32) * diag_decay[:, :, :block_len, :block_len]
                )
                qkv_diag = torch.matmul(qk, vi.to(torch.float32))
                block_decay = torch.exp(-slope_rate * block_len)
                output[:, :, start:end] = qkv_none_diag + qkv_diag
                kv = block_decay * kv + torch.matmul((ki * k_decay[:, -block_len:]).transpose(-1, -2).to(vi.dtype), vi)
        else:
            kv = past_state
            output = []
            for token_idx in range(seq_len):
                kv = ratio * kv + torch.einsum(
                    "... n d, ... n e -> ... d e",
                    k[:, :, token_idx : token_idx + 1],
                    v[:, :, token_idx : token_idx + 1],
                )
                token_output = torch.einsum(
                    "... n e, ... e d -> ... n d", q[:, :, token_idx : token_idx + 1], kv.to(q.dtype)
                )
                output.append(token_output)
            output = torch.concat(output, dim=-2)

        if use_cache and past_key_value is not None:
            past_key_value.update_linear(kv, self.layer_idx, seq_len)

        output = output.transpose(1, 2).reshape(batch_size, seq_len, -1)
        output = self.norm(output)
        output = F.sigmoid(self.output_gate(x)) * output
        return self.out_proj(output), None


class MiniMaxMLP(MistralMLP):
    pass


class MiniMaxBlockSparseTop2MLP(MixtralBlockSparseTop2MLP):
    pass


class MiniMaxSparseMoeBlock(MixtralSparseMoeBlock):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.intermediate_size
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.gate = nn.Linear(self.hidden_dim, self.num_experts, bias=False)
        self.experts = nn.ModuleList([MiniMaxBlockSparseTop2MLP(config) for _ in range(self.num_experts)])
        self.jitter_noise = config.router_jitter_noise


class MiniMaxDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: MiniMaxConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.layer_type = config.attn_type_list[layer_idx]
        if self.layer_type == 0:
            self.self_attn = MiniMaxLightningAttention(config, layer_idx)
            self.layernorm_attention_alpha = config.layernorm_linear_attention_alpha
            self.layernorm_attention_beta = config.layernorm_linear_attention_beta
        else:
            self.self_attn = MiniMaxAttention(config, layer_idx)
            self.layernorm_attention_alpha = config.layernorm_full_attention_alpha
            self.layernorm_attention_beta = config.layernorm_full_attention_beta
        self.block_sparse_moe = MiniMaxSparseMoeBlock(config)
        self.input_layernorm = MiniMaxRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = MiniMaxRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.postnorm = config.postnorm
        self.layernorm_mlp_alpha = config.layernorm_mlp_alpha
        self.layernorm_mlp_beta = config.layernorm_mlp_beta
        self.shared_moe = config.shared_intermediate_size > 0
        if self.shared_moe:
            # The original uses intermediate_size for this MLP (rather than
            # shared_intermediate_size) and a sigmoid coefficient.
            self.shared_mlp = MiniMaxMLP(config)
            self.coefficient = nn.Linear(self.hidden_size, 1, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[MiniMaxCache] = None,
        output_attentions: bool = False,
        output_router_logits: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        slope_rate: Optional[torch.Tensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.postnorm:
            residual = hidden_states

        hidden_states, self_attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            slope_rate=slope_rate,
            **kwargs,
        )
        hidden_states = residual * self.layernorm_attention_alpha + hidden_states * self.layernorm_attention_beta

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        if self.postnorm:
            residual = hidden_states
        moe_hidden_states, router_logits = self.block_sparse_moe(hidden_states)
        if self.shared_moe:
            output_mlp = self.shared_mlp(hidden_states)
            weight_fp32 = self.coefficient.weight.float()
            coef = hidden_states.to(torch.float32) @ weight_fp32.T
            coef = torch.sigmoid(coef).to(hidden_states.dtype)
            hidden_states = moe_hidden_states * (1 - coef) + output_mlp * coef
        else:
            hidden_states = moe_hidden_states
        hidden_states = residual * self.layernorm_mlp_alpha + hidden_states * self.layernorm_mlp_beta

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if output_router_logits:
            outputs += (router_logits,)
        return outputs


class MiniMaxPreTrainedModel(MixtralPreTrainedModel):
    config_class = MiniMaxConfig
    _no_split_modules = ["MiniMaxDecoderLayer"]
    _supports_static_cache = False
    _supports_quantized_cache = False
    _supports_flex_attn = False
    _is_stateful = True


class MiniMaxModel(MixtralModel):
    def __init__(self, config: MiniMaxConfig):
        MiniMaxPreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.attn_type_list = config.attn_type_list
        self.layers = nn.ModuleList(
            [MiniMaxDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = MiniMaxRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = MiniMaxRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.slopes = self._build_slope_tensor(config.num_attention_heads)
        self.post_init()

    @staticmethod
    def _build_slope_tensor(n_attention_heads):
        def get_slopes(n):
            def get_slopes_power_of_2(n):
                start = 2 ** (-(2 ** -(math.log2(n) - 3)))
                ratio = start
                return [start * ratio**i for i in range(n)]

            if math.log2(n).is_integer():
                return get_slopes_power_of_2(n)
            closest_power_of_2 = 2 ** math.floor(math.log2(n))
            return (
                get_slopes_power_of_2(closest_power_of_2)
                + get_slopes(2 * closest_power_of_2)[0::2][: n - closest_power_of_2]
            )

        return torch.tensor(get_slopes(n_attention_heads), dtype=torch.float32).reshape(n_attention_heads, 1, 1)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        output_router_logits: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **flash_attn_kwargs: Unpack[FlashAttentionKwargs],
    ) -> MoeModelOutputWithPast:
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        use_cache = use_cache if use_cache is not None else self.config.use_cache

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once(
                "`use_cache=True` is incompatible with gradient checkpointing. Setting `use_cache=False`."
            )
            use_cache = False

        if past_key_values is not None and not isinstance(past_key_values, Cache):
            past_key_values = MiniMaxCache.from_legacy_cache(past_key_values, self.attn_type_list)
        if past_key_values is not None and not isinstance(past_key_values, MiniMaxCache):
            if isinstance(past_key_values, DynamicCache) and len(past_key_values) == 0:
                past_key_values = MiniMaxCache(self.attn_type_list)
            else:
                raise ValueError("MiniMax requires a MiniMaxCache when `past_key_values` is used.")
        if use_cache and past_key_values is None:
            past_key_values = MiniMaxCache(self.attn_type_list)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        batch_size, seq_length = inputs_embeds.shape[:2]
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + seq_length, dtype=torch.long, device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        else:
            position_ids = position_ids.view(-1, seq_length).long()

        mask_function = create_causal_mask if self.config.sliding_window is None else create_sliding_window_causal_mask
        causal_mask = mask_function(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
        )
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        all_router_logits = () if output_router_logits else None
        slopes = self.slopes.to(device=inputs_embeds.device, dtype=torch.float32)
        num_layers = len(self.layers)

        for layer_idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            layer_mask = attention_mask if decoder_layer.layer_type == 0 else causal_mask
            slope_rate = slopes * (1 - layer_idx / max(num_layers - 1, 1) + 1e-5)
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=layer_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                output_router_logits=output_router_logits,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                slope_rate=slope_rate,
                **flash_attn_kwargs,
            )
            hidden_states = layer_outputs[0]
            if output_attentions and layer_outputs[1] is not None:
                # Lightning attention has no softmax attention matrix.
                all_self_attns += (layer_outputs[1],)
            if output_router_logits:
                all_router_logits += (layer_outputs[-1],)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
            router_logits=all_router_logits,
        )


class MiniMaxForCausalLM(MixtralForCausalLM):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        MiniMaxPreTrainedModel.__init__(self, config)
        self.model = MiniMaxModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_local_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        output_router_logits: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs,
    ) -> MoeCausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the causal language-modeling loss. Indices should be in `[0, config.vocab_size]`;
            `-100` marks positions ignored by the loss.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        outputs: MoeModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            output_router_logits=output_router_logits,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        # The released implementation always upcasts its logits.
        logits = self.lm_head(hidden_states[:, slice_indices, :]).float()

        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.vocab_size, **kwargs)

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits,
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            if labels is not None:
                loss += self.router_aux_loss_coef * aux_loss.to(loss.device)

        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        **kwargs,
    ):
        if cache_position is None:
            past_length = past_key_values.get_seq_length() if past_key_values is not None else 0
            input_length = input_ids.shape[1]
            if past_key_values is not None and input_length > past_length:
                input_length -= past_length
            cache_position = torch.arange(
                past_length, past_length + input_length, dtype=torch.long, device=input_ids.device
            )
        if position_ids is None:
            # MiniMax's reference uses absolute, zero-based positions and does
            # not renumber tokens after removing padding.
            position_ids = cache_position.unsqueeze(0)
        return GenerationMixin.prepare_inputs_for_generation(
            self,
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            **kwargs,
        )

    def _supports_default_dynamic_cache(self):
        return False


__all__ = ["MiniMaxForCausalLM", "MiniMaxModel", "MiniMaxPreTrainedModel"]
