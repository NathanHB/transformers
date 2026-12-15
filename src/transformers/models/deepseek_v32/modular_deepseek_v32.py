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

from collections.abc import Callable

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ...cache_utils import Cache, DynamicCache, DynamicLayer
from ...configuration_utils import PreTrainedConfig
from ...masking_utils import eager_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3DecoderLayer,
    DeepseekV3ForCausalLM,
    DeepseekV3MLP,
    DeepseekV3Model,
    DeepseekV3MoE,
    DeepseekV3PreTrainedModel,
    DeepseekV3RMSNorm,
    apply_rotary_pos_emb_interleave,
    eager_attention_forward,
)
from ..glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
from ..glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaIndexer
from ..llama.modeling_llama import apply_rotary_pos_emb
from ..olmo.modeling_olmo import OlmoLayerNorm


@auto_docstring(checkpoint="deepseek-ai/DeepSeek-V3.2-Exp")
@strict
class DeepseekV32Config(GlmMoeDsaConfig):
    r"""
    index_n_heads (`int`, *optional*, defaults to 64):
        Number of heads in the sparse-attention indexer.
    index_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each indexer head.
    index_topk (`int`, *optional*, defaults to 2048):
        Maximum number of keys selected by the indexer for each query.
    n_group (`int`, *optional*, defaults to 8):
        Number of groups used for routed-expert selection.
    first_k_dense_replace (`int`, *optional*, defaults to 3):
        Number of initial dense decoder layers.
    mlp_layer_types (`list[str]`, *optional*):
        Whether each decoder layer uses a `"dense"` MLP or a `"sparse"` mixture of experts. By default, the
        first `first_k_dense_replace` layers are dense and the remaining layers are sparse.

    ```python
    >>> from transformers import DeepseekV32Config, DeepseekV32ForCausalLM

    >>> config = DeepseekV32Config()
    >>> model = DeepseekV32ForCausalLM(config)
    >>> model.config is config
    True
    ```
    """

    model_type = "deepseek_v32"

    vocab_size: int = 129280
    hidden_size: int = 7168
    intermediate_size: int = 18432
    num_hidden_layers: int = 61
    num_attention_heads: int = 128
    num_key_value_heads: int = 128
    q_lora_rank: int = 1536
    qk_nope_head_dim: int = 128
    v_head_dim: int = 128
    n_group: int = 8
    topk_group: int = 4
    first_k_dense_replace: int = 3
    max_position_embeddings: int = 163840
    rms_norm_eps: float = 1e-6
    index_n_heads: int = 64
    index_head_dim: int = 128
    index_topk: int = 2048
    mlp_layer_types: list[str] | None = None
    indexer_types = AttributeError()

    def __post_init__(self, **kwargs):
        if self.mlp_layer_types is None:
            self.mlp_layer_types = [
                "dense" if layer_idx < self.first_k_dense_replace else "sparse"
                for layer_idx in range(self.num_hidden_layers)
            ]
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.qk_rope_head_dim
        PreTrainedConfig.__post_init__(self, **kwargs)
        quantization_config = getattr(self, "quantization_config", None)
        if isinstance(quantization_config, dict):
            quantization_config["dequantize"] = True
        elif quantization_config is not None:
            quantization_config.dequantize = True


class DeepseekV32RMSNorm(DeepseekV3RMSNorm):
    pass


class DeepseekV32MLP(DeepseekV3MLP):
    pass


class DeepseekV32FloatLinear(nn.Linear):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bias = self.bias.float() if self.bias is not None else None
        return F.linear(hidden_states.float(), self.weight.float(), bias)


class DeepseekV32DynamicLayer(DynamicLayer):
    """Dynamic MLA cache layer with the sparse indexer's unexpanded keys."""

    def __init__(self, config=None):
        super().__init__(config)
        self.indexer_keys = None

    def update_indexer(self, key_states: torch.Tensor) -> torch.Tensor:
        if self.indexer_keys is None:
            self.indexer_keys = key_states.new_empty((key_states.shape[0], 0, key_states.shape[-1]))
        self.indexer_keys = torch.cat([self.indexer_keys, key_states], dim=1)
        return self.indexer_keys

    def reset(self):
        super().reset()
        if self.indexer_keys is not None:
            self.indexer_keys.zero_()

    def reorder_cache(self, beam_idx: torch.LongTensor):
        super().reorder_cache(beam_idx)
        if self.indexer_keys is not None:
            self.indexer_keys = self.indexer_keys.index_select(0, beam_idx.to(self.indexer_keys.device))

    def crop(self, max_length: int):
        if max_length < 0:
            max_length = self.get_seq_length() - abs(max_length)
        super().crop(max_length)
        if self.indexer_keys is not None:
            self.indexer_keys = self.indexer_keys[:, :max_length]

    def batch_repeat_interleave(self, repeats: int):
        super().batch_repeat_interleave(repeats)
        if self.indexer_keys is not None:
            self.indexer_keys = self.indexer_keys.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices: torch.Tensor):
        super().batch_select_indices(indices)
        if self.indexer_keys is not None:
            self.indexer_keys = self.indexer_keys[indices]


class DeepseekV32Cache(DynamicCache):
    """Dynamic cache whose layers also retain sparse-indexer keys."""

    def __init__(self, config=None, **kwargs):
        super().__init__(**kwargs)
        self.layer_class_to_replicate = DeepseekV32DynamicLayer


class DeepseekV32IndexerLayerNorm(OlmoLayerNorm):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__(hidden_size)
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        return F.layer_norm(
            hidden_states.float(),
            self.normalized_shape,
            self.weight.float(),
            self.bias.float(),
            self.eps,
        ).to(input_dtype)


class DeepseekV32Indexer(GlmMoeDsaIndexer):
    def __init__(self, config: DeepseekV32Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.k_norm = DeepseekV32IndexerLayerNorm(config.index_head_dim, eps=1e-6)
        self.weights_proj = DeepseekV32FloatLinear(config.hidden_size, config.index_n_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_residual: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
    ) -> torch.LongTensor:
        batch_size, seq_len, _ = hidden_states.shape
        cos, sin = position_embeddings

        query_states = self.wq_b(q_residual).view(batch_size, seq_len, self.n_heads, self.head_dim)
        query_rot, query_pass = torch.split(
            query_states, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1
        )
        key_states = self.k_norm(self.wk(hidden_states))
        key_rot, key_pass = torch.split(
            key_states, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1
        )
        # Unlike MLA, the indexer uses non-interleaved (half-split) rotary pairs.
        query_rot, key_rot = apply_rotary_pos_emb(query_rot, key_rot.unsqueeze(2), cos, sin, unsqueeze_dim=2)
        key_rot = key_rot.squeeze(2)
        query_states = torch.cat([query_rot, query_pass], dim=-1)
        key_states = torch.cat([key_rot, key_pass], dim=-1)

        if past_key_values is not None:
            key_states = past_key_values.layers[self.layer_idx].update_indexer(key_states)

        # FP8 activation quantization is deliberately not used. The reference's Hadamard rotation is
        # orthogonal, so the unquantized inner products are evaluated directly in float32.
        weights = self.weights_proj(hidden_states.float()) * self.n_heads**-0.5
        weights = weights * self.softmax_scale
        index_scores = torch.einsum("bshd,btd->bsht", query_states.float(), key_states.float())
        index_scores = (F.relu(index_scores) * weights.unsqueeze(-1)).sum(dim=2)
        if attention_mask is not None:
            index_scores = index_scores + attention_mask

        topk = min(self.index_topk, key_states.shape[1])
        return index_scores.topk(topk, dim=-1).indices


class DeepseekV32Attention(DeepseekV3Attention):
    def __init__(self, config: DeepseekV32Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.indexer = DeepseekV32Indexer(config, layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)
        key_shape = (batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)
        past_length = past_key_values.get_seq_length(self.layer_idx) if past_key_values is not None else 0

        q_residual = self.q_a_layernorm(self.q_a_proj(hidden_states))
        query_states = self.q_b_proj(q_residual).view(query_shape).transpose(1, 2)
        query_pass, query_rot = torch.split(query_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        compressed_kv, key_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        compressed_kv = self.kv_a_layernorm(compressed_kv)
        key_pass, value_states = (
            self.kv_b_proj(compressed_kv)
            .view(key_shape)
            .transpose(1, 2)
            .split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        )
        key_rot = key_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        cos, sin = position_embeddings
        query_rot, key_rot = apply_rotary_pos_emb_interleave(query_rot, key_rot, cos, sin)
        key_rot = key_rot.expand(*key_pass.shape[:-1], -1)
        query_states = torch.cat([query_pass, query_rot], dim=-1)
        key_states = torch.cat([key_pass, key_rot], dim=-1)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        total_length = key_states.shape[2]
        if attention_mask is None:
            attention_mask = eager_mask(
                batch_size=batch_size,
                q_length=seq_length,
                kv_length=total_length,
                q_offset=past_length,
                dtype=query_states.dtype,
                device=query_states.device,
            )
        elif attention_mask.dtype == torch.bool:
            attention_mask = torch.where(attention_mask, 0.0, float("-inf")).to(query_states.dtype)
        attention_mask = attention_mask[..., :total_length]

        topk_indices = self.indexer(
            hidden_states,
            q_residual,
            position_embeddings,
            attention_mask[:, 0],
            past_key_values,
        )
        index_mask = torch.full(
            (batch_size, seq_length, total_length),
            float("-inf"),
            dtype=query_states.dtype,
            device=query_states.device,
        )
        index_mask.scatter_(-1, topk_indices, 0.0)
        sparse_mask = index_mask.unsqueeze(1) + attention_mask

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            sparse_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class DeepseekV32MoE(DeepseekV3MoE):
    def route_tokens_to_experts(self, router_logits):
        router_logits = router_logits.sigmoid()
        router_logits_for_choice = router_logits + self.gate.e_score_correction_bias
        if self.n_group > 1:
            group_scores = (
                router_logits_for_choice.view(-1, self.n_group, self.n_routed_experts // self.n_group)
                .topk(2, dim=-1)[0]
                .sum(dim=-1)
            )
            group_idx = group_scores.topk(self.topk_group, dim=-1).indices
            group_mask = torch.ones_like(group_scores, dtype=torch.bool)
            group_mask.scatter_(1, group_idx, False)
            scores_for_choice = router_logits_for_choice.view(-1, self.n_group, self.n_routed_experts // self.n_group)
            scores_for_choice = scores_for_choice.masked_fill(group_mask.unsqueeze(-1), float("-inf")).flatten(1)
        else:
            scores_for_choice = router_logits_for_choice
        topk_indices = scores_for_choice.topk(self.top_k, dim=-1).indices
        topk_weights = router_logits.gather(1, topk_indices)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        return topk_indices, topk_weights * self.routed_scaling_factor


class DeepseekV32DecoderLayer(DeepseekV3DecoderLayer):
    def __init__(self, config: DeepseekV32Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = DeepseekV32Attention(config, layer_idx)
        self.mlp = DeepseekV32MoE(config) if config.mlp_layer_types[layer_idx] == "sparse" else DeepseekV32MLP(config)


class DeepseekV32PreTrainedModel(DeepseekV3PreTrainedModel):
    _can_compile_fullgraph = False
    _supports_flash_attn = False
    _supports_flex_attn = False
    _keep_in_fp32_modules = ["indexer.weights_proj", "indexer.k_norm"]


class DeepseekV32Model(DeepseekV3Model):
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
        use_cache = self.config.use_cache if use_cache is None else use_cache
        if use_cache and past_key_values is None:
            past_key_values = DeepseekV32Cache()
        elif use_cache and type(past_key_values) is DynamicCache:
            if not past_key_values.layers or not all(
                isinstance(layer, DeepseekV32DynamicLayer) for layer in past_key_values.layers
            ):
                if any(layer.is_initialized for layer in past_key_values.layers):
                    raise ValueError("DeepseekV32 requires a DeepseekV32Cache for sparse-indexer keys.")
                past_key_values.layers = [DeepseekV32DynamicLayer() for _ in past_key_values.layers]
                past_key_values.layer_class_to_replicate = DeepseekV32DynamicLayer
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )


class DeepseekV32ForCausalLM(DeepseekV3ForCausalLM):
    _keep_in_fp32_modules = ["indexer.weights_proj", "indexer.k_norm", "lm_head"]

    def __init__(self, config):
        super().__init__(config)
        self.lm_head = DeepseekV32FloatLinear(config.hidden_size, config.vocab_size, bias=False)
        self._init_weights(self.lm_head)

    @can_return_tuple
    @auto_docstring(checkpoint="deepseek-ai/DeepSeek-V3.2-Exp")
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
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, DeepseekV32ForCausalLM

        >>> model = DeepseekV32ForCausalLM.from_pretrained("deepseek-ai/DeepSeek-V3.2-Exp")
        >>> tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V3.2-Exp")
        >>> inputs = tokenizer("DeepSeek V3.2 introduces", return_tensors="pt")
        >>> output = model.generate(**inputs, max_new_tokens=20)
        ```
        """
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )


__all__ = [
    "DeepseekV32Config",
    "DeepseekV32PreTrainedModel",
    "DeepseekV32Model",
    "DeepseekV32ForCausalLM",
]
