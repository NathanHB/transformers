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
from functools import partial
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from ...activations import ACT2FN
from ...cache_utils import DynamicCache
from ...configuration_utils import PretrainedConfig
from ...masking_utils import create_causal_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...processing_utils import Unpack
from ...utils import LossKwargs, auto_docstring, can_return_tuple, logging
from ..llama.modeling_llama import rotate_half
from ..mistral.modeling_mistral import (
    MistralAttention,
    MistralMLP,
    MistralRMSNorm,
    MistralRotaryEmbedding,
)
from ..mixtral.configuration_mixtral import MixtralConfig
from ..mixtral.modeling_mixtral import (
    MixtralBlockSparseTop2MLP,
    MixtralDecoderLayer,
    MixtralForCausalLM,
    MixtralModel,
    MixtralPreTrainedModel,
    MixtralSparseMoeBlock,
)


logger = logging.get_logger(__name__)

_CHECKPOINT_FOR_DOC = "MiniMaxAI/MiniMax-Text-01"
_LIGHTNING_ATTENTION_BLOCK_SIZE = 256


class MiniMaxConfig(MixtralConfig):
    r"""
    Configuration for [`MiniMaxModel`], using the architecture of
    [MiniMaxAI/MiniMax-Text-01](https://huggingface.co/MiniMaxAI/MiniMax-Text-01).

    Args:
        vocab_size (`int`, *optional*, defaults to 200064):
            Vocabulary size of the model.
        hidden_size (`int`, *optional*, defaults to 6144):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 9216):
            Dimension of each expert MLP.
        num_hidden_layers (`int`, *optional*, defaults to 80):
            Number of decoder layers.
        num_attention_heads (`int`, *optional*, defaults to 64):
            Number of attention heads.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            Number of key and value heads used by grouped-query full attention.
        head_dim (`int`, *optional*, defaults to 128):
            Dimension of each attention head.
        rotary_dim (`int`, *optional*, defaults to 64):
            Number of dimensions in each head to which rotary embeddings are applied.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            Activation function used by the experts and Lightning Attention.
        max_position_embeddings (`int`, *optional*, defaults to 10240000):
            Maximum sequence length supported by the model.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            Epsilon used by residual RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether to return KV caches and Lightning Attention states.
        pad_token_id (`int`, *optional*):
            Padding token ID.
        bos_token_id (`int`, *optional*):
            Beginning-of-sequence token ID.
        eos_token_id (`int`, *optional*):
            End-of-sequence token ID.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie input and output embeddings.
        rope_theta (`float`, *optional*, defaults to 10000000.0):
            Base period of rotary position embeddings.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout probability for full-attention probabilities.
        num_experts_per_tok (`int`, *optional*, defaults to 2):
            Number of experts selected for each token.
        num_local_experts (`int`, *optional*, defaults to 32):
            Number of experts in each sparse MLP layer.
        output_router_logits (`bool`, *optional*, defaults to `False`):
            Whether to return router logits and the auxiliary load-balancing loss.
        router_aux_loss_coef (`float`, *optional*, defaults to 0.001):
            Coefficient of the router auxiliary loss.
        router_jitter_noise (`float`, *optional*, defaults to 0.0):
            Multiplicative jitter noise applied to router inputs during training.
        layer_types (`list[str]`, *optional*, defaults to `['linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'linear_attention', 'full_attention']`):
            Attention type for each layer. The default repeats seven `"linear_attention"` layers followed by one
            `"full_attention"` layer ten times, matching the released checkpoint.
        layernorm_full_attention_alpha (`float`, *optional*, defaults to 3.5565588200778455):
            Residual multiplier around full-attention layers.
        layernorm_full_attention_beta (`float`, *optional*, defaults to 1.0):
            Output multiplier for full-attention layers.
        layernorm_linear_attention_alpha (`float`, *optional*, defaults to 3.5565588200778455):
            Residual multiplier around Lightning Attention layers.
        layernorm_linear_attention_beta (`float`, *optional*, defaults to 1.0):
            Output multiplier for Lightning Attention layers.
        layernorm_mlp_alpha (`float`, *optional*, defaults to 3.5565588200778455):
            Residual multiplier around sparse MLP layers.
        layernorm_mlp_beta (`float`, *optional*, defaults to 1.0):
            Output multiplier for sparse MLP layers.
        shared_intermediate_size (`int`, *optional*, defaults to 0):
            If greater than zero, enables the gated shared MLP branch.
    """

    model_type = "minimax"

    def __init__(
        self,
        vocab_size=200064,
        hidden_size=6144,
        intermediate_size=9216,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
        rotary_dim=64,
        hidden_act="silu",
        max_position_embeddings=10240000,
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
        tie_word_embeddings=False,
        rope_theta=1e7,
        attention_dropout=0.0,
        num_experts_per_tok=2,
        num_local_experts=32,
        output_router_logits=False,
        router_aux_loss_coef=0.001,
        router_jitter_noise=0.0,
        layer_types=(["linear_attention"] * 7 + ["full_attention"]) * 10,
        layernorm_full_attention_alpha=3.5565588200778455,
        layernorm_full_attention_beta=1.0,
        layernorm_linear_attention_alpha=3.5565588200778455,
        layernorm_linear_attention_beta=1.0,
        layernorm_mlp_alpha=3.5565588200778455,
        layernorm_mlp_beta=1.0,
        shared_intermediate_size=0,
        **kwargs,
    ):
        self.rotary_dim = rotary_dim
        if len(layer_types) != num_hidden_layers:
            if len(layer_types) == 80:
                layer_types = [layer_types[layer_idx % 80] for layer_idx in range(num_hidden_layers)]
            else:
                raise ValueError(
                    f"`layer_types` must contain one entry per layer ({num_hidden_layers}), got {len(layer_types)}."
                )
        if any(layer_type not in ["linear_attention", "full_attention"] for layer_type in layer_types):
            raise ValueError("Every `layer_types` entry must be either `linear_attention` or `full_attention`.")
        self.layer_types = layer_types.copy()
        self.layernorm_full_attention_alpha = layernorm_full_attention_alpha
        self.layernorm_full_attention_beta = layernorm_full_attention_beta
        self.layernorm_linear_attention_alpha = layernorm_linear_attention_alpha
        self.layernorm_linear_attention_beta = layernorm_linear_attention_beta
        self.layernorm_mlp_alpha = layernorm_mlp_alpha
        self.layernorm_mlp_beta = layernorm_mlp_beta
        self.shared_intermediate_size = shared_intermediate_size
        PretrainedConfig.__init__(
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
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.attention_dropout = attention_dropout
        self.num_experts_per_tok = num_experts_per_tok
        self.num_local_experts = num_local_experts
        self.output_router_logits = output_router_logits
        self.router_aux_loss_coef = router_aux_loss_coef
        self.router_jitter_noise = router_jitter_noise

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        """Build a native config from the released Hub configuration."""
        config_dict = config_dict.copy()
        if config_dict.get("model_type") == "minimax_text_01":
            config_dict.pop("model_type")
            config_dict.pop("auto_map", None)
            config_dict.pop("postnorm", None)
            config_dict.pop("sliding_window", None)
            config_dict.pop("shared_moe_mode", None)
            attn_type_list = config_dict.pop("attn_type_list", None)
            if attn_type_list is not None:
                config_dict["layer_types"] = [
                    "linear_attention" if attn_type == 0 else "full_attention" for attn_type in attn_type_list
                ]
            num_attention_heads = config_dict["num_attention_heads"]
            config_dict.setdefault("num_key_value_heads", num_attention_heads)
            head_dim = config_dict.setdefault("head_dim", config_dict["hidden_size"] // num_attention_heads)
            config_dict.setdefault("rotary_dim", head_dim)
            config_dict["architectures"] = ["MiniMaxForCausalLM"]
        return PretrainedConfig.from_dict.__func__(cls, config_dict, **kwargs)

    @property
    def partial_rotary_factor(self):
        return self.rotary_dim / self.head_dim


def load_balancing_loss_func(
    gate_logits: Union[torch.Tensor, Tuple[torch.Tensor], None],
    num_experts: Optional[int] = None,
    top_k: int = 2,
    attention_mask: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, int]:
    """Compute the Switch Transformer auxiliary load-balancing loss used by MiniMax."""
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0

    compute_device = gate_logits[0].device
    concatenated_gate_logits = torch.cat([layer_gate.to(compute_device) for layer_gate in gate_logits], dim=0)
    routing_weights = F.softmax(concatenated_gate_logits, dim=-1)
    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)
    expert_mask = F.one_hot(selected_experts, num_experts)

    if attention_mask is None:
        tokens_per_expert = torch.mean(expert_mask.float(), dim=0)
        router_prob_per_expert = torch.mean(routing_weights, dim=0)
    else:
        batch_size, sequence_length = attention_mask.shape
        num_hidden_layers = concatenated_gate_logits.shape[0] // (batch_size * sequence_length)
        expert_attention_mask = (
            attention_mask[None, :, :, None, None]
            .expand((num_hidden_layers, batch_size, sequence_length, top_k, num_experts))
            .reshape(-1, top_k, num_experts)
            .to(compute_device)
        )
        tokens_per_expert = torch.sum(expert_mask.float() * expert_attention_mask, dim=0) / torch.sum(
            expert_attention_mask, dim=0
        )
        router_per_expert_attention_mask = (
            attention_mask[None, :, :, None]
            .expand((num_hidden_layers, batch_size, sequence_length, num_experts))
            .reshape(-1, num_experts)
            .to(compute_device)
        )
        router_prob_per_expert = torch.sum(routing_weights * router_per_expert_attention_mask, dim=0) / torch.sum(
            router_per_expert_attention_mask, dim=0
        )

    overall_loss = torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0))
    return overall_loss * num_experts


class MiniMaxCache(DynamicCache):
    """Dynamic KV cache with a constant-size float32 state for each Lightning Attention layer."""

    def __init__(self):
        super().__init__()
        self.linear_states: List[Optional[torch.Tensor]] = []

    def get_linear_state(self, layer_idx: int) -> Optional[torch.Tensor]:
        if layer_idx >= len(self.linear_states):
            return None
        return self.linear_states[layer_idx]

    def update_linear_state(self, layer_idx: int, state: torch.Tensor, num_new_tokens: int):
        if layer_idx == 0:
            self._seen_tokens += num_new_tokens
        while len(self.linear_states) <= layer_idx:
            self.linear_states.append(None)
        self.linear_states[layer_idx] = state

    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        return self._seen_tokens

    def reorder_cache(self, beam_idx: torch.LongTensor):
        super().reorder_cache(beam_idx)
        for layer_idx, state in enumerate(self.linear_states):
            if state is not None:
                self.linear_states[layer_idx] = state.index_select(0, beam_idx.to(state.device))

    def batch_repeat_interleave(self, repeats: int):
        super().batch_repeat_interleave(repeats)
        for layer_idx, state in enumerate(self.linear_states):
            if state is not None:
                self.linear_states[layer_idx] = state.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor):
        super().batch_select_indices(indices)
        for layer_idx, state in enumerate(self.linear_states):
            if state is not None:
                self.linear_states[layer_idx] = state[indices, ...]


class MiniMaxRMSNorm(MistralRMSNorm):
    pass


class MiniMaxRotaryEmbedding(MistralRotaryEmbedding):
    pass


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Apply rotary embeddings to the configured prefix of each head, leaving the suffix unchanged."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    return torch.cat((q_embed, q_pass), dim=-1).to(q.dtype), torch.cat((k_embed, k_pass), dim=-1).to(k.dtype)


class MiniMaxAttention(MistralAttention):
    pass


def apply_mask_to_padding_states(hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor]):
    """Zero values at padded positions before they enter the Lightning Attention recurrence."""
    if attention_mask is not None:
        hidden_states = hidden_states.masked_fill(~attention_mask[:, None, :, None].to(torch.bool), 0)
    return hidden_states


class MiniMaxLightningAttention(nn.Module):
    def __init__(self, config: MiniMaxConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.inner_size = self.num_heads * self.head_dim
        self.act = ACT2FN[config.hidden_act]

        self.qkv_proj = nn.Linear(self.hidden_size, 3 * self.inner_size, bias=False)
        self.output_gate = nn.Linear(self.hidden_size, self.inner_size, bias=False)
        self.norm = MiniMaxRMSNorm(self.inner_size)
        self.out_proj = nn.Linear(self.inner_size, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[MiniMaxCache] = None,
        slope_rate: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, None]:
        batch_size, seq_len, _ = hidden_states.shape
        qkv = self.act(self.qkv_proj(hidden_states))
        qkv = qkv.view(batch_size, seq_len, self.num_heads, 3 * self.head_dim)
        query, key, value = torch.split(qkv, [self.head_dim] * 3, dim=3)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        ratio = torch.exp(-slope_rate)
        past_state = past_key_value.get_linear_state(self.layer_idx) if past_key_value is not None else None
        value = apply_mask_to_padding_states(value, attention_mask)

        if past_state is None:
            slope_rate = slope_rate.to(torch.float32)
            num_blocks = (seq_len + _LIGHTNING_ATTENTION_BLOCK_SIZE - 1) // _LIGHTNING_ATTENTION_BLOCK_SIZE
            array = torch.arange(_LIGHTNING_ATTENTION_BLOCK_SIZE, device=query.device, dtype=query.dtype) + 1
            query_decay = torch.exp(-slope_rate * array.reshape(-1, 1))
            key_decay = torch.exp(-slope_rate * (_LIGHTNING_ATTENTION_BLOCK_SIZE - array.reshape(-1, 1)))
            index = array[:, None] - array[None, :]
            decay_index = slope_rate * index[None, None]
            decay_index = torch.where(index >= 0, -decay_index, float("-inf"))
            diag_decay = torch.exp(decay_index)

            state = torch.zeros(
                batch_size,
                self.num_heads,
                self.head_dim,
                self.head_dim,
                dtype=torch.float32,
                device=query.device,
            )
            output = torch.empty(
                batch_size, self.num_heads, seq_len, self.head_dim, dtype=query.dtype, device=query.device
            )
            for block_idx in range(num_blocks):
                start = block_idx * _LIGHTNING_ATTENTION_BLOCK_SIZE
                end = min(start + _LIGHTNING_ATTENTION_BLOCK_SIZE, seq_len)
                block_length = end - start
                block_query = query[:, :, start:end].contiguous()
                block_key = key[:, :, start:end].contiguous()
                block_value = value[:, :, start:end].contiguous()

                inter_block = torch.matmul(block_query * query_decay[:, :block_length], state).to(torch.float32)
                query_key = torch.matmul(block_query, block_key.transpose(-1, -2)).to(torch.float32)
                query_key = query_key * diag_decay[:, :, :block_length, :block_length]
                intra_block = torch.matmul(query_key, block_value.to(torch.float32))
                output[:, :, start:end] = inter_block + intra_block

                block_decay = torch.exp(-slope_rate * block_length)
                key_contribution = torch.matmul(
                    (block_key * key_decay[:, -block_length:]).transpose(-1, -2).to(block_value.dtype),
                    block_value,
                )
                state = block_decay * state + key_contribution
        else:
            state = past_state
            outputs = []
            for token_idx in range(seq_len):
                state = ratio * state + torch.einsum(
                    "... n d, ... n e -> ... d e",
                    key[:, :, token_idx : token_idx + 1],
                    value[:, :, token_idx : token_idx + 1],
                )
                token_output = torch.einsum(
                    "... n e, ... e d -> ... n d",
                    query[:, :, token_idx : token_idx + 1],
                    state.to(query.dtype),
                )
                outputs.append(token_output)
            output = torch.cat(outputs, dim=-2)

        if past_key_value is not None:
            past_key_value.update_linear_state(self.layer_idx, state, seq_len)

        output = output.transpose(1, 2).reshape(batch_size, seq_len, self.inner_size)
        output = self.norm(output)
        output = F.sigmoid(self.output_gate(hidden_states)) * output
        return self.out_proj(output), None


class MiniMaxMLP(MistralMLP):
    pass


class MiniMaxBlockSparseTop2MLP(MixtralBlockSparseTop2MLP):
    pass


class MiniMaxSparseMoeBlock(MixtralSparseMoeBlock):
    pass


class MiniMaxDecoderLayer(MixtralDecoderLayer):
    def __init__(self, config: MiniMaxConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.self_attn = MiniMaxLightningAttention(config, layer_idx)
            self.layernorm_attention_alpha = config.layernorm_linear_attention_alpha
            self.layernorm_attention_beta = config.layernorm_linear_attention_beta
        else:
            self.self_attn = MiniMaxAttention(config, layer_idx)
            self.layernorm_attention_alpha = config.layernorm_full_attention_alpha
            self.layernorm_attention_beta = config.layernorm_full_attention_beta

        self.layernorm_mlp_alpha = config.layernorm_mlp_alpha
        self.layernorm_mlp_beta = config.layernorm_mlp_beta

        self.shared_moe = config.shared_intermediate_size > 0
        if self.shared_moe:
            # This intentionally uses intermediate_size, as does the released reference implementation.
            self.shared_mlp = MiniMaxMLP(config)
            self.coefficient = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        linear_attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[MiniMaxCache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        slope_rate: Optional[torch.Tensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ):
        output_router_logits = kwargs.pop("output_router_logits", False)
        residual = self.input_layernorm(hidden_states)
        hidden_states = residual

        if self.layer_type == "linear_attention":
            hidden_states, self_attn_weights = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=linear_attention_mask,
                past_key_value=past_key_value,
                slope_rate=slope_rate,
                use_cache=use_cache,
            )
        else:
            hidden_states, self_attn_weights = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        hidden_states = residual * self.layernorm_attention_alpha + hidden_states * self.layernorm_attention_beta

        residual = self.post_attention_layernorm(hidden_states)
        hidden_states = residual

        moe_hidden_states, router_logits = self.block_sparse_moe(hidden_states)
        if self.shared_moe:
            shared_hidden_states = self.shared_mlp(hidden_states)
            coefficient_weight = self.coefficient.weight.float()
            coefficient = hidden_states.to(torch.float32) @ coefficient_weight.T
            coefficient = F.sigmoid(coefficient).to(hidden_states.dtype)
            hidden_states = moe_hidden_states * (1 - coefficient) + shared_hidden_states * coefficient
        else:
            hidden_states = moe_hidden_states

        hidden_states = residual * self.layernorm_mlp_alpha + hidden_states * self.layernorm_mlp_beta
        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if output_router_logits:
            outputs += (router_logits,)
        return outputs


@auto_docstring
class MiniMaxPreTrainedModel(MixtralPreTrainedModel):
    _supports_quantized_cache = False
    _supports_flex_attn = False
    _is_stateful = True


@auto_docstring
class MiniMaxModel(MixtralModel):
    def __init__(self, config: MiniMaxConfig):
        super().__init__(config)
        if self.rotary_emb.inv_freq.numel() * 2 != config.rotary_dim:
            raise ValueError("`rotary_dim` must be an even number of dimensions per attention head.")
        # Keep this table in float32 even when the model is cast to a lower-precision dtype.
        self.slopes = self._build_slope_tensor(config.num_attention_heads)

    @staticmethod
    def _build_slope_tensor(num_attention_heads: int):
        def get_slopes(n):
            def get_slopes_power_of_2(n):
                start = 2 ** (-(2 ** -(math.log2(n) - 3)))
                return [start * start**i for i in range(n)]

            if math.log2(n).is_integer():
                return get_slopes_power_of_2(n)
            closest_power_of_2 = 2 ** math.floor(math.log2(n))
            return (
                get_slopes_power_of_2(closest_power_of_2)
                + get_slopes(2 * closest_power_of_2)[0::2][: n - closest_power_of_2]
            )

        return torch.tensor(get_slopes(num_attention_heads), dtype=torch.float32).reshape(num_attention_heads, 1, 1)

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[MiniMaxCache] = None,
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
        if past_key_values is not None and not isinstance(past_key_values, MiniMaxCache):
            raise ValueError("MiniMax expects `past_key_values` to be a `MiniMaxCache` instance or `None`.")
        if self.gradient_checkpointing and self.training and use_cache:
            logger.warning_once("`use_cache=True` is incompatible with gradient checkpointing. Setting it to False.")
            use_cache = False

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = MiniMaxCache()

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
        )
        linear_attention_mask = attention_mask
        if linear_attention_mask is not None and linear_attention_mask.dim() == 2:
            linear_attention_mask = linear_attention_mask[:, -inputs_embeds.shape[1] :]
        else:
            linear_attention_mask = None

        hidden_states = inputs_embeds
        # The reference applies rotary embeddings in float32, independently of the model dtype.
        position_embeddings = self.rotary_emb(hidden_states.float(), position_ids)
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        all_router_logits = () if output_router_logits else None

        for layer_idx, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            denominator = max(len(self.layers) - 1, 1)
            slope_rate = self.slopes.to(device=hidden_states.device, dtype=torch.float32) * (
                1 - layer_idx / denominator + 1e-5
            )
            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    partial(decoder_layer.__call__, output_router_logits=output_router_logits, **flash_attn_kwargs),
                    hidden_states,
                    causal_mask,
                    linear_attention_mask,
                    position_ids,
                    past_key_values,
                    output_attentions,
                    use_cache,
                    cache_position,
                    position_embeddings,
                    slope_rate,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    linear_attention_mask=linear_attention_mask,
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


class KwargsForCausalLM(FlashAttentionKwargs, LossKwargs): ...


@auto_docstring
class MiniMaxForCausalLM(MixtralForCausalLM):
    def _supports_default_dynamic_cache(self) -> bool:
        # Generation prepares a plain DynamicCache by default; MiniMax needs its hybrid cache instead.
        return False

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        **kwargs,
    ):
        has_explicit_position_ids = kwargs.get("position_ids") is not None
        if cache_position is None:
            past_length = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(past_length, input_ids.shape[1], device=input_ids.device)
        model_inputs = super().prepare_inputs_for_generation(
            input_ids=input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )
        if not has_explicit_position_ids:
            # Unlike GenerationMixin's mask-derived positions, the reference uses absolute, unshifted positions.
            model_inputs["position_ids"] = cache_position.unsqueeze(0)
        return model_inputs

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[MiniMaxCache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        output_router_logits: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[KwargsForCausalLM],
    ) -> MoeCausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the next-token language modeling loss. Tokens with an index of -100 are ignored.

        Example:
        ```python
        >>> from transformers import AutoTokenizer, MiniMaxForCausalLM

        >>> model = MiniMaxForCausalLM.from_pretrained("MiniMaxAI/MiniMax-Text-01", revision="c07865bfdb4d")
        >>> tokenizer = AutoTokenizer.from_pretrained("MiniMaxAI/MiniMax-Text-01", revision="c07865bfdb4d")
        >>> inputs = tokenizer("MiniMax combines", return_tensors="pt")
        >>> generated = model.generate(**inputs, max_new_tokens=30)
        ```
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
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


__all__ = ["MiniMaxConfig", "MiniMaxForCausalLM", "MiniMaxModel", "MiniMaxPreTrainedModel"]
