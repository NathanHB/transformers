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

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ...cache_utils import Cache, DynamicCache, DynamicLayer, StaticLayer
from ...integrations.moe import batched_mm_experts_forward
from ...masking_utils import causal_mask_function, create_causal_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import BaseModelOutputWithPast
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, is_torchdynamo_compiling
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..afmoe.modeling_afmoe import AfmoeRMSNorm
from ..deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config
from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3DecoderLayer,
    DeepseekV3MLP,
    DeepseekV3MoE,
    DeepseekV3NaiveMoe,
    DeepseekV3PreTrainedModel,
    DeepseekV3TopkRouter,
    eager_attention_forward,
    rotate_half,
    yarn_get_mscale,
)
from ..ernie4_5.modeling_ernie4_5 import Ernie4_5RotaryEmbedding
from ..llama.modeling_llama import LlamaForCausalLM, LlamaModel


@auto_docstring(checkpoint="deepseek-ai/DeepSeek-V3.2-Exp")
@strict
class DeepseekV32Config(DeepseekV3Config):
    r"""
    n_group (`int`, *optional*, defaults to 8):
        Number of groups used for routed-expert selection.
    index_n_heads (`int`, *optional*, defaults to 64):
        Number of query heads in the lightning indexer.
    index_head_dim (`int`, *optional*, defaults to 128):
        Head dimension of the lightning indexer.
    index_topk (`int`, *optional*, defaults to 2048):
        Maximum number of keys selected by the indexer for each query.
    mlp_layer_types (`list[str]`, *optional*):
        MLP type of each layer (`"dense"` or `"sparse"`). By default, the first three layers
        are dense and all subsequent layers are sparse.

    ```python
    >>> from transformers import DeepseekV32Config, DeepseekV32Model

    >>> configuration = DeepseekV32Config()
    >>> model = DeepseekV32Model(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "deepseek_v32"
    max_position_embeddings: int = 163840
    q_lora_rank: int = 1536
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 2048
    first_k_dense_replace = AttributeError()
    pretraining_tp = AttributeError()
    rope_interleave = AttributeError()
    mlp_layer_types: list[str] | None = None

    def __post_init__(self, **kwargs):
        for inference_only_key in ("ep_size", "num_nextn_predict_layers", "scoring_func", "topk_method"):
            kwargs.pop(inference_only_key, None)
        first_k_dense = kwargs.pop("first_k_dense_replace", 3)
        moe_layer_freq = kwargs.pop("moe_layer_freq", 1)
        if self.mlp_layer_types is None:
            self.mlp_layer_types = [
                "sparse" if layer_idx >= first_k_dense and layer_idx % moe_layer_freq == 0 else "dense"
                for layer_idx in range(self.num_hidden_layers)
            ]
        super().__post_init__(**kwargs)
        if self._experts_implementation is None:
            self._experts_implementation = "eager"


class DeepseekV32CacheLayer(DynamicLayer):
    """Dynamic KV cache with the latent MLA and lightning-indexer streams."""

    _auxiliary_keys = ("indexer_keys", "compressed_kv", "rope_keys")

    def __init__(self, config: DeepseekV32Config | None = None):
        super().__init__(config)
        self.indexer_keys = None
        self.compressed_kv = None
        self.rope_keys = None

    def _append(self, previous: torch.Tensor | None, new: torch.Tensor) -> torch.Tensor:
        if previous is not None:
            # Assisted decoding may replace or roll back caches between calls.
            # Never retain auxiliary entries beyond the main cache's past length.
            past_length = max(self.get_seq_length() - new.shape[1], 0)
            previous = previous[:, :past_length]
        return new if previous is None else torch.cat([previous, new], dim=1)

    def update_indexer_keys(self, key_states: torch.Tensor) -> torch.Tensor:
        self.indexer_keys = self._append(self.indexer_keys, key_states)
        return self.indexer_keys

    def update_mla_keys(
        self, compressed_kv: torch.Tensor, rope_keys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.compressed_kv = self._append(self.compressed_kv, compressed_kv)
        self.rope_keys = self._append(self.rope_keys, rope_keys)
        return self.compressed_kv, self.rope_keys

    def offload(self):
        super().offload()
        for name in self._auxiliary_keys:
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(self, name, tensor.to("cpu", non_blocking=True))

    def prefetch(self):
        super().prefetch()
        for name in self._auxiliary_keys:
            tensor = getattr(self, name)
            if tensor is not None and tensor.device != self.device:
                setattr(self, name, tensor.to(self.device, non_blocking=True))

    def reset(self):
        super().reset()
        for name in self._auxiliary_keys:
            setattr(self, name, None)

    def reorder_cache(self, beam_idx: torch.LongTensor):
        super().reorder_cache(beam_idx)
        for name in self._auxiliary_keys:
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(self, name, tensor.index_select(0, beam_idx.to(tensor.device)))

    def crop(self, max_length: int):
        if max_length < 0:
            max_length = self.get_seq_length() - abs(max_length)
        super().crop(max_length)
        for name in self._auxiliary_keys:
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(self, name, tensor[:, :max_length])

    def batch_repeat_interleave(self, repeats: int):
        super().batch_repeat_interleave(repeats)
        for name in self._auxiliary_keys:
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(self, name, tensor.repeat_interleave(repeats, dim=0))

    def batch_select_indices(self, indices: torch.Tensor):
        super().batch_select_indices(indices)
        for name in self._auxiliary_keys:
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(self, name, tensor[indices])


class DeepseekV32StaticCacheLayer(StaticLayer):
    """Static MLA/indexer cache whose auxiliary storage has fixed addresses."""

    _auxiliary_keys = ("indexer_keys", "compressed_kv", "rope_keys")

    def __init__(self, max_cache_len: int):
        super().__init__(max_cache_len)
        self.indexer_keys = None
        self.compressed_kv = None
        self.rope_keys = None

    def _update_auxiliary(self, name: str, new: torch.Tensor) -> torch.Tensor:
        tensor = getattr(self, name)
        if tensor is None:
            tensor = new.new_zeros((new.shape[0], self.max_cache_len, new.shape[-1]))
            if not is_torchdynamo_compiling():
                torch._dynamo.mark_static_address(tensor)
            setattr(self, name, tensor)
        past_length = self.cumulative_length - new.shape[1]
        cache_position = torch.arange(new.shape[1], device=new.device) + past_length
        tensor.index_copy_(1, cache_position, new)
        return tensor

    def update_indexer_keys(self, key_states: torch.Tensor) -> torch.Tensor:
        return self._update_auxiliary("indexer_keys", key_states)

    def update_mla_keys(
        self, compressed_kv: torch.Tensor, rope_keys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._update_auxiliary("compressed_kv", compressed_kv), self._update_auxiliary("rope_keys", rope_keys)

    def reset(self):
        super().reset()
        for name in self._auxiliary_keys:
            tensor = getattr(self, name)
            if tensor is not None:
                tensor.zero_()

    def reorder_cache(self, beam_idx: torch.LongTensor):
        super().reorder_cache(beam_idx)
        for name in self._auxiliary_keys:
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(self, name, tensor.index_select(0, beam_idx.to(tensor.device)))


class DeepseekV32RMSNorm(AfmoeRMSNorm):
    def __init__(self, hidden_size, eps: float = 1e-6):
        super().__init__(hidden_size, eps)
        # The reference norms keep their parameters and normalization in FP32.
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))


class DeepseekV32LayerNorm(nn.LayerNorm):
    def __init__(self, hidden_size, eps: float = 1e-6):
        super().__init__(hidden_size, eps=eps, dtype=torch.float32)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(
            hidden_states.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps
        ).to(hidden_states.dtype)


class DeepseekV32Fp32Linear(nn.Linear):
    """Linear layers which are FP32 in the reference even when the other weights are BF16."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False, dtype=torch.float32)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden_states.float(), self.weight.float(), self.bias)


class DeepseekV32RotaryEmbedding(Ernie4_5RotaryEmbedding):
    pass


def apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool,
    unsqueeze_dim: int,
) -> torch.Tensor:
    """Apply the original FP32 rotary computation to interleaved or half-split pairs."""
    input_dtype = x.dtype
    if interleaved:
        *leading_dims, head_dim = x.shape
        x = x.view(*leading_dims, head_dim // 2, 2).transpose(-1, -2).reshape(*leading_dims, head_dim)
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    x = x.float()
    return ((x * cos) + (rotate_half(x) * sin)).to(input_dtype)


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    """Normalized Hadamard transform used by the reference lightning indexer."""
    input_dtype = x.dtype
    dim = x.shape[-1]
    padded_dim = 2 ** math.ceil(math.log2(dim))
    x = F.pad(x.float(), (0, padded_dim - dim))
    block_size = 1
    while block_size < padded_dim:
        x = x.view(*x.shape[:-1], padded_dim // (2 * block_size), 2, block_size)
        first, second = x.unbind(dim=-2)
        x = torch.stack((first + second, first - second), dim=-2).flatten(-3)
        block_size *= 2
    return (x * padded_dim**-0.5)[..., :dim].to(input_dtype)


class DeepseekV32Indexer(nn.Module):
    """Lightning indexer which selects the keys visible to each query."""

    def __init__(self, config: DeepseekV32Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.wq_b = nn.Linear(config.q_lora_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = DeepseekV32LayerNorm(self.head_dim)
        self.weights_proj = DeepseekV32Fp32Linear(config.hidden_size, self.n_heads)
        self.softmax_scale = self.head_dim**-0.5

    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None,
    ) -> torch.LongTensor:
        batch_size, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings

        q = self.wq_b(q_residual).view(batch_size, seq_len, self.n_heads, self.head_dim)
        q_pe, q_nope = torch.split(q, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1)
        # Unlike MLA, indexer RoPE uses non-interleaved pairs and its rotary slice comes first.
        q_pe = apply_rotary_pos_emb(q_pe, cos, sin, interleaved=False, unsqueeze_dim=2)
        q = rotate_activation(torch.cat([q_pe, q_nope], dim=-1))

        k = self.k_norm(self.wk(hidden_states))
        k_pe, k_nope = torch.split(k, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1)
        k_pe = apply_rotary_pos_emb(k_pe.unsqueeze(2), cos, sin, interleaved=False, unsqueeze_dim=2).squeeze(2)
        k = rotate_activation(torch.cat([k_pe, k_nope], dim=-1))

        if past_key_values is not None:
            cache_layer = past_key_values.layers[self.layer_idx]
            if hasattr(cache_layer, "update_indexer_keys"):
                k = cache_layer.update_indexer_keys(k)
            else:
                # Also accept user-created DynamicCache/StaticCache objects whose layers
                # predate this model's registered cache-layer type.
                previous_keys = getattr(cache_layer, "indexer_keys", None)
                k = k if previous_keys is None else torch.cat([previous_keys, k], dim=1)
                cache_layer.indexer_keys = k

        scores = torch.einsum("bshd,btd->bsht", q.float(), k.float())
        weights = self.weights_proj(hidden_states) * (self.n_heads**-0.5 * self.softmax_scale)
        index_scores = (F.relu(scores) * weights.unsqueeze(-1)).sum(dim=2)

        if attention_mask is not None:
            attention_mask = attention_mask[:, 0] if attention_mask.dim() == 4 else attention_mask.unsqueeze(1)
            attention_mask = attention_mask[..., : index_scores.shape[-1]]
            if attention_mask.dtype == torch.bool:
                index_scores = index_scores.masked_fill(~attention_mask, float("-inf"))
            else:
                index_scores = index_scores + attention_mask

        return index_scores.topk(min(self.index_topk, index_scores.shape[-1]), dim=-1).indices


def absorbed_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    """Attention over MLA latents, preserving the reference's separate score terms."""
    latent_dim = module.kv_lora_rank
    attn_weights = torch.matmul(query[..., :latent_dim], key[..., :latent_dim].transpose(2, 3))
    attn_weights = attn_weights + torch.matmul(query[..., latent_dim:], key[..., latent_dim:].transpose(2, 3))
    attn_weights = attn_weights * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = attn_weights.softmax(dim=-1)
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
    return attn_output.transpose(1, 2).contiguous(), attn_weights


class DeepseekV32Attention(DeepseekV3Attention):
    def __init__(self, config: DeepseekV32Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_a_layernorm = DeepseekV32RMSNorm(config.q_lora_rank)
        self.kv_a_layernorm = DeepseekV32RMSNorm(config.kv_lora_rank)
        self.indexer = DeepseekV32Indexer(config, layer_idx)
        # The reference uses `mscale` for the attention softmax correction.
        if config.rope_parameters.get("rope_type", "default") != "default":
            mscale = config.rope_parameters.get("mscale", 0)
            if mscale:
                correction = yarn_get_mscale(config.rope_parameters["factor"], mscale)
                self.scaling = self.qk_head_dim**-0.5 * correction * correction

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_length = hidden_states.shape[:-1]
        cos, sin = position_embeddings

        q_residual = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query_states = self.q_b_proj(q_residual)
        query_states = query_states.view(batch_size, seq_length, -1, self.qk_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(query_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_compressed, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        # No FP8 activation rounding: the normalized latent is used directly.
        k_compressed = self.kv_a_layernorm(k_compressed)
        kv_expanded = self.kv_b_proj(k_compressed).view(
            batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, value_states = torch.split(kv_expanded, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_nope = k_nope.transpose(1, 2)
        value_states = value_states.transpose(1, 2)
        k_pe = k_pe.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        q_pe = apply_rotary_pos_emb(q_pe, cos, sin, interleaved=True, unsqueeze_dim=1)
        k_pe = apply_rotary_pos_emb(k_pe, cos, sin, interleaved=True, unsqueeze_dim=1)
        rope_keys = k_pe.squeeze(1)
        expanded_k_pe = k_pe.expand(-1, k_nope.shape[1], -1, -1)
        query_states = torch.cat([q_nope, q_pe], dim=-1)
        key_states = torch.cat([k_nope, expanded_k_pe], dim=-1)

        latent_kv, latent_rope = k_compressed, rope_keys
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
            cache_layer = past_key_values.layers[self.layer_idx]
            if hasattr(cache_layer, "update_mla_keys"):
                latent_kv, latent_rope = cache_layer.update_mla_keys(k_compressed, rope_keys)
            else:
                previous_kv = getattr(cache_layer, "compressed_kv", None)
                previous_rope = getattr(cache_layer, "rope_keys", None)
                latent_kv = k_compressed if previous_kv is None else torch.cat([previous_kv, k_compressed], dim=1)
                latent_rope = rope_keys if previous_rope is None else torch.cat([previous_rope, rope_keys], dim=1)
                cache_layer.compressed_kv = latent_kv
                cache_layer.rope_keys = latent_rope

        use_absorbed = seq_length == 1
        if use_absorbed:
            wkv_b = self.kv_b_proj.weight.view(self.num_heads, -1, self.kv_lora_rank)
            q_nope = torch.einsum(
                "bshd,hdc->bshc", q_nope.transpose(1, 2), wkv_b[:, : self.qk_nope_head_dim]
            ).transpose(1, 2)
            query_states = torch.cat([q_nope, q_pe], dim=-1)
            key_states = torch.cat([latent_kv.unsqueeze(1), latent_rope.unsqueeze(1)], dim=-1)
            value_states = latent_kv.unsqueeze(1)

        topk_indices = self.indexer(hidden_states, q_residual, position_embeddings, attention_mask, past_key_values)
        total_length = key_states.shape[2]
        index_mask = torch.full(
            (batch_size, seq_length, total_length),
            float("-inf"),
            dtype=query_states.dtype,
            device=query_states.device,
        )
        index_mask.scatter_(-1, topk_indices, 0.0)
        index_mask = index_mask.unsqueeze(1)
        if attention_mask is None:
            combined_mask = index_mask
        else:
            attention_mask = attention_mask[..., :total_length]
            if attention_mask.dtype == torch.bool:
                combined_mask = attention_mask & (index_mask == 0)
            else:
                combined_mask = attention_mask + index_mask

        attention_implementation = "eager" if use_absorbed else self.config._attn_implementation
        attention_fallback = absorbed_attention_forward if use_absorbed else eager_attention_forward
        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            attention_implementation, attention_fallback
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            combined_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        if use_absorbed:
            attn_output = torch.einsum("bshc,hdc->bshd", attn_output, wkv_b[:, -self.v_head_dim :])
        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class DeepseekV32MLP(DeepseekV3MLP):
    def forward(self, x):
        hidden_states = (self.act_fn(self.gate_proj(x).float()) * self.up_proj(x).float()).to(x.dtype)
        return self.down_proj(hidden_states)


class DeepseekV32NaiveMoe(DeepseekV3NaiveMoe):
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if is_torchdynamo_compiling():
            return batched_mm_experts_forward(self, hidden_states, top_k_index, top_k_weights)
        # The reference accumulates routed and shared-expert outputs in FP32.
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = (self.act_fn(gate.float()) * up.float()).to(current_state.dtype)
            current_hidden_states = F.linear(current_hidden_states, self.down_proj[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states)

        return final_hidden_states


class DeepseekV32TopkRouter(DeepseekV3TopkRouter):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.n_routed_experts = config.n_routed_experts
        self.weight = nn.Parameter(torch.empty(self.n_routed_experts, config.hidden_size))
        # The reference stores this as a parameter, but routing is discrete and
        # does not backpropagate through the correction bias.
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(self.n_routed_experts, dtype=torch.float32), requires_grad=False
        )
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.top_k = config.num_experts_per_tok

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.config.hidden_size)
        router_logits = F.linear(hidden_states.float(), self.weight.float())
        original_scores = router_logits.sigmoid()
        scores_for_choice = original_scores + self.e_score_correction_bias
        if self.n_group > 1:
            group_scores = (
                scores_for_choice.view(-1, self.n_group, self.n_routed_experts // self.n_group)
                .topk(2, dim=-1)[0]
                .sum(dim=-1)
            )
            group_idx = group_scores.topk(self.topk_group, dim=-1).indices
            group_mask = torch.ones_like(group_scores, dtype=torch.bool).scatter_(1, group_idx, False)
            scores_for_choice = scores_for_choice.view(-1, self.n_group, self.n_routed_experts // self.n_group)
            scores_for_choice = scores_for_choice.masked_fill(group_mask.unsqueeze(-1), float("-inf")).flatten(1)
        topk_indices = scores_for_choice.topk(self.top_k, dim=-1).indices
        topk_weights = original_scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        return topk_weights * self.routed_scaling_factor, topk_indices


class DeepseekV32MoE(DeepseekV3MoE):
    def __init__(self, config: DeepseekV32Config):
        nn.Module.__init__(self)
        self.config = config
        self.experts = DeepseekV32NaiveMoe(config)
        self.gate = DeepseekV32TopkRouter(config)
        self.shared_experts = DeepseekV32MLP(
            config=config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
        )
        self.n_routed_experts = config.n_routed_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.top_k = config.num_experts_per_tok

    def forward(self, hidden_states):
        residuals = hidden_states
        orig_shape = hidden_states.shape
        topk_weights, topk_indices = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        routed_states = self.experts(hidden_states, topk_indices, topk_weights)
        shared_states = self.shared_experts(hidden_states)
        return (routed_states.float() + shared_states.float()).to(residuals.dtype).view(orig_shape)


class DeepseekV32DecoderLayer(DeepseekV3DecoderLayer):
    def __init__(self, config: DeepseekV32Config, layer_idx: int):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = DeepseekV32Attention(config, layer_idx)
        self.mlp = DeepseekV32MoE(config) if config.mlp_layer_types[layer_idx] == "sparse" else DeepseekV32MLP(config)
        self.input_layernorm = DeepseekV32RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV32RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual_sum: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states
        # The reference's fused residual RMSNorm normalizes the FP32 sum before
        # rounding the residual that is carried into the following block.
        residual_sum = hidden_states if residual_sum is None else residual_sum
        hidden_states = self.input_layernorm(residual_sum).to(residual.dtype)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        residual_sum = residual.float() + hidden_states.float()
        hidden_states = self.post_attention_layernorm(residual_sum).to(residual.dtype)
        hidden_states = self.mlp(hidden_states)
        residual = residual_sum.to(residual.dtype)
        residual_sum = residual.float() + hidden_states.float()
        return residual_sum.to(residual.dtype).clone(), residual_sum


class DeepseekV32PreTrainedModel(DeepseekV3PreTrainedModel):
    _no_split_modules = ["DeepseekV32DecoderLayer"]
    _keys_to_ignore_on_load_unexpected = None
    _keep_in_fp32_modules_strict = [
        "e_score_correction_bias",
        "input_layernorm",
        "post_attention_layernorm",
        "q_a_layernorm",
        "kv_a_layernorm",
        "k_norm",
        "norm",
        "weights_proj",
    ]
    _supports_flash_attn = False
    _supports_flex_attn = False
    _can_record_outputs = {
        "hidden_states": DeepseekV32DecoderLayer,
        "attentions": DeepseekV32Attention,
    }


class DeepseekV32Model(LlamaModel):
    def __init__(self, config: DeepseekV32Config):
        DeepseekV32PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [DeepseekV32DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = DeepseekV32RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = DeepseekV32RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        # The released checkpoint has one additional next-token-prediction layer.
        self._keys_to_ignore_on_load_unexpected = {rf"model\.layers\.{config.num_hidden_layers}\..*"}
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        if past_key_values is not None:
            for cache_layer in past_key_values.layers:
                if type(cache_layer) is DynamicLayer:
                    # Generation utilities may construct a DynamicCache without the
                    # config. Upgrade those layers so auxiliary streams are cropped
                    # and reordered together with the regular K/V tensors.
                    cache_layer.__class__ = DeepseekV32CacheLayer
                elif type(cache_layer) is StaticLayer:
                    cache_layer.__class__ = DeepseekV32StaticCacheLayer
                if type(cache_layer) in (DeepseekV32CacheLayer, DeepseekV32StaticCacheLayer):
                    for name in cache_layer._auxiliary_keys:
                        if not hasattr(cache_layer, name):
                            setattr(cache_layer, name, None)
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        mask_kwargs = {
            "config": self.config,
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "past_key_values": past_key_values,
            "position_ids": position_ids,
        }
        causal_mask = create_causal_mask(**mask_kwargs)
        if causal_mask is None and inputs_embeds.shape[1] > 1:
            # SDPA may normally elide an unpadded causal mask. The indexer needs the
            # same mask, so materialize it without changing its semantics.
            causal_mask = create_causal_mask(**mask_kwargs, or_mask_function=causal_mask_function)

        hidden_states = inputs_embeds
        residual_sum = None
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states, residual_sum = decoder_layer(
                hidden_states,
                residual_sum,
                attention_mask=causal_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )
        hidden_states = self.norm(residual_sum).to(inputs_embeds.dtype)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)


class DeepseekV32ForCausalLM(LlamaForCausalLM):
    _keep_in_fp32_modules_strict = [*DeepseekV32PreTrainedModel._keep_in_fp32_modules_strict, "lm_head"]

    def __init__(self, config: DeepseekV32Config):
        DeepseekV32PreTrainedModel.__init__(self, config)
        self.model = DeepseekV32Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = DeepseekV32Fp32Linear(config.hidden_size, config.vocab_size)
        self._keys_to_ignore_on_load_unexpected = {rf"model\.layers\.{config.num_hidden_layers}\..*"}
        self.post_init()


__all__ = [
    "DeepseekV32Config",
    "DeepseekV32PreTrainedModel",
    "DeepseekV32Model",
    "DeepseekV32ForCausalLM",
]
