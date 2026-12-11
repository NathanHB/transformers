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
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache, DynamicLayer, StaticLayer
from ...configuration_utils import PreTrainedConfig
from ...masking_utils import create_causal_mask
from ...modeling_outputs import BaseModelOutputWithPast
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaMLP,
    LlamaRotaryEmbedding,
    eager_attention_forward,
    rotate_half,
)


@auto_docstring(checkpoint="sapientinc/HRM-Text-1B")
@strict
class HrmTextConfig(PreTrainedConfig):
    r"""
    Configuration for HRM-Text, a recurrent hierarchical reasoning language model.

    Args:
        num_hidden_layers (`int`, *optional*, defaults to 16):
            Number of layers in each shared H and L stack, not the total number of recurrent layer executions.
        h_cycles (`int`, *optional*, defaults to 2):
            Number of high-level recurrent cycles.
        l_cycles (`int`, *optional*, defaults to 3):
            Number of low-level cycles in each high-level cycle.
        l_bp_steps (`list[int]`, *optional*):
            Number of final L cycles with backpropagation enabled in each H cycle.
        embedding_scale (`float`, *optional*, defaults to 39.191835884530846):
            Scale applied to token embeddings.
        prefix_lm (`bool`, *optional*, defaults to `True`):
            Whether input-marked prefixes can use bidirectional attention.

    Example:

    ```python
    >>> from transformers import HrmTextConfig, HrmTextForCausalLM

    >>> config = HrmTextConfig()
    >>> model = HrmTextForCausalLM(config)
    ```"""

    model_type = "hrm_text"
    keys_to_ignore_at_inference = ["past_key_values"]

    vocab_size: int = 32768
    hidden_size: int = 1536
    intermediate_size: int = 4096
    num_hidden_layers: int = 16
    num_attention_heads: int = 12
    num_key_value_heads: int | None = None
    head_dim: int | None = None
    h_cycles: int = 2
    l_cycles: int = 3
    l_bp_steps: list[int] | None = None
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-6
    hidden_act: str = "silu"
    attention_bias: bool = False
    mlp_bias: bool = False
    attention_dropout: float = 0.0
    initializer_range: float = 0.025515518153991442
    embedding_scale: float = 39.191835884530846
    prefix_lm: bool = True
    use_cache: bool = True
    pad_token_id: int | None = 0
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None

    def __post_init__(self, **kwargs):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.l_bp_steps is None:
            threshold = self.h_cycles * self.l_cycles - 1
            self.l_bp_steps = [
                max(0, min(self.l_cycles, (i + 1) * self.l_cycles - threshold)) for i in range(self.h_cycles)
            ]
        super().__post_init__(**kwargs)

    @property
    def num_cache_layers(self) -> int:
        """Number of independent KV-cache slots, including every recurrent stack execution."""
        return self.h_cycles * (self.l_cycles + 1) * self.num_hidden_layers

    def validate_architecture(self):
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if len(self.l_bp_steps) != self.h_cycles:
            raise ValueError("l_bp_steps must contain one entry per H cycle")
        if any(steps < 0 or steps > self.l_cycles for steps in self.l_bp_steps):
            raise ValueError("Every l_bp_steps entry must be between zero and l_cycles")
        if self.h_cycles < 1 or self.l_cycles < 1 or self.num_hidden_layers < 1:
            raise ValueError("h_cycles, l_cycles, and num_hidden_layers must all be positive")


class HrmTextRMSNorm(nn.Module):
    """The parameter-free RMS normalization used by HRM-Text."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(hidden_states, (self.hidden_size,), eps=self.eps)


class HrmTextRotaryEmbedding(LlamaRotaryEmbedding):
    def forward(self, x, position_ids):
        # The reference applies RoPE in FP32, even when the model uses a lower-precision dtype.
        return super().forward(x.float(), position_ids)


def apply_rotary_pos_emb(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos + rotate_half(q) * sin).to(q.dtype)
    k_embed = (k * cos + rotate_half(k) * sin).to(k.dtype)
    return q_embed, k_embed


class HrmTextMLP(LlamaMLP):
    def __init__(self, config: HrmTextConfig):
        super().__init__(config)
        self.gate_proj = None
        self.up_proj = None
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)

    def forward(self, x):
        gate, up = self.gate_up_proj(x).chunk(2, dim=-1)
        return self.down_proj(self.act_fn(gate) * up)


class HrmTextAttention(LlamaAttention):
    def __init__(self, config: HrmTextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_proj = None
        self.k_proj = None
        self.v_proj = None
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        projection_heads = 2 * self.num_attention_heads + 2 * self.num_key_value_heads
        self.gqkv_proj = nn.Linear(config.hidden_size, projection_heads * self.head_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        cache_layer_idx: int | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        projections = self.gqkv_proj(hidden_states).view(
            *input_shape, 2 * self.num_attention_heads + 2 * self.num_key_value_heads, self.head_dim
        )
        gate, query_states, key_states, value_states = projections.split(
            (
                self.num_attention_heads,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.num_key_value_heads,
            ),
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


class HrmTextDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: HrmTextConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = HrmTextAttention(config, layer_idx)
        self.mlp = HrmTextMLP(config)
        self.input_layernorm = HrmTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = HrmTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class HrmTextRecurrentStack(nn.Module):
    def __init__(self, config: HrmTextConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [HrmTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = HrmTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_injection: torch.Tensor,
        cache_layer_offset: int,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = hidden_states + input_injection
        for layer_idx, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states,
                cache_layer_idx=cache_layer_offset + layer_idx,
                **kwargs,
            )
        return self.norm(hidden_states)


@auto_docstring
class HrmTextPreTrainedModel(PreTrainedModel):
    config: HrmTextConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["HrmTextDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": HrmTextDecoderLayer,
        "attentions": HrmTextAttention,
    }


@auto_docstring
class HrmTextModel(HrmTextPreTrainedModel):
    def __init__(self, config: HrmTextConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.h_module = HrmTextRecurrentStack(config)
        self.l_module = HrmTextRecurrentStack(config)
        self.rotary_emb = HrmTextRotaryEmbedding(config=config)
        self.recurrent_state = nn.Module()
        self.recurrent_state.register_buffer(
            "z_l_init", torch.empty(config.hidden_size, dtype=torch.float32), persistent=True
        )
        self.post_init()

    @property
    def z_l_init(self) -> torch.Tensor:
        return self.recurrent_state.z_l_init

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, HrmTextModel) and not getattr(module.z_l_init, "_is_hf_initialized", False):
            z_l_init = torch.empty_like(module.z_l_init)
            init.normal_(z_l_init)
            init.copy_(module.z_l_init, z_l_init.fmod(3.0).mul(1.014762601732121))

    @staticmethod
    def _ensure_cache_capacity(past_key_values: Cache, num_layers: int) -> None:
        """Add cache slots for reused recurrent stacks to preallocated standard caches."""
        if past_key_values.layer_class_to_replicate is not None or len(past_key_values.layers) >= num_layers:
            return
        if not past_key_values.layers:
            return
        first_layer = past_key_values.layers[0]
        if isinstance(first_layer, StaticLayer):
            new_layers = [StaticLayer(first_layer.max_cache_len) for _ in range(num_layers - len(past_key_values))]
        elif isinstance(first_layer, DynamicLayer):
            new_layers = [DynamicLayer() for _ in range(num_layers - len(past_key_values))]
        else:
            raise ValueError("This cache type cannot provide independent slots for HRM-Text's recurrent stacks")
        past_key_values.layers.extend(new_layers)

    def _prepare_prefix_blocks(
        self,
        prefix_lm_mask: torch.Tensor | None,
        prefix_lens: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        batch_size: int,
        query_length: int,
        past_length: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if not self.config.prefix_lm or (prefix_lm_mask is None and prefix_lens is None):
            return None
        if prefix_lm_mask is not None and prefix_lens is not None:
            raise ValueError("Specify only one of prefix_lm_mask and prefix_lens")

        total_length = past_length + query_length
        if prefix_lens is not None:
            prefix_lens = torch.as_tensor(prefix_lens, device=device).reshape(-1)
            if prefix_lens.shape[0] == 1 and batch_size > 1:
                prefix_lens = prefix_lens.expand(batch_size)
            if prefix_lens.shape[0] != batch_size:
                raise ValueError("prefix_lens must contain one length per batch element")
            if attention_mask is not None:
                valid_positions = attention_mask.to(device=device).long().cumsum(-1)
                prefix_lm_mask = (
                    attention_mask.to(device=device, dtype=torch.bool)
                    & (valid_positions > 0)
                    & (valid_positions <= prefix_lens[:, None])
                )
            else:
                prefix_lm_mask = torch.arange(total_length, device=device)[None, :] < prefix_lens[:, None]
        else:
            prefix_lm_mask = prefix_lm_mask.to(device=device, dtype=torch.bool)
            if prefix_lm_mask.ndim != 2 or prefix_lm_mask.shape[0] not in (1, batch_size):
                raise ValueError("prefix_lm_mask must have shape (batch_size, sequence_length)")
            if prefix_lm_mask.shape[0] == 1 and batch_size > 1:
                prefix_lm_mask = prefix_lm_mask.expand(batch_size, -1)
            if past_length > 0 and prefix_lm_mask.shape[1] == query_length:
                prefix_lm_mask = F.pad(prefix_lm_mask, (past_length, 0), value=False)
            elif prefix_lm_mask.shape[1] < total_length:
                prefix_lm_mask = F.pad(prefix_lm_mask, (0, total_length - prefix_lm_mask.shape[1]), value=False)

        # A single non-negative block per sequence makes prefix queries bidirectional. All other tokens remain causal.
        return prefix_lm_mask.long() - 1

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
        prefix_lm_mask: torch.Tensor | None = None,
        prefix_lens: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        r"""
        Args:
            prefix_lm_mask (`torch.Tensor`, *optional*):
                Boolean mask marking tokens that attend bidirectionally within each sequence's prefix. If omitted,
                attention is causal everywhere. With a cache, pass either the current tokens' mask or the full mask.
            prefix_lens (`torch.Tensor`, *optional*):
                Number of non-padding prefix tokens per sequence. This is an alternative to `prefix_lm_mask` matching
                the original implementation's inputs.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        hidden_states = self.config.embedding_scale * inputs_embeds

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        if past_key_values is not None:
            self._ensure_cache_capacity(past_key_values, self.config.num_cache_layers)
        past_length = past_key_values.get_seq_length() if past_key_values is not None else 0
        batch_size, query_length = hidden_states.shape[:2]
        if position_ids is None:
            position_ids = torch.arange(query_length, device=hidden_states.device) + past_length
            position_ids = position_ids.unsqueeze(0)

        prefix_blocks = self._prepare_prefix_blocks(
            prefix_lm_mask,
            prefix_lens,
            attention_mask,
            batch_size,
            query_length,
            past_length,
            hidden_states.device,
        )
        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
            block_sequence_ids=prefix_blocks,
        )
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        layer_kwargs = {
            "attention_mask": causal_mask,
            "position_ids": position_ids,
            "position_embeddings": position_embeddings,
            "past_key_values": past_key_values,
            "use_cache": use_cache,
            **kwargs,
        }

        z_h = hidden_states
        z_l = self.z_l_init.to(dtype=z_h.dtype)
        num_layers = self.config.num_hidden_layers
        grad_enabled = torch.is_grad_enabled()
        for h_cycle in range(self.config.h_cycles):
            for l_cycle in range(self.config.l_cycles):
                # L caches occupy the first l_cycles slots in each H iteration.
                cache_offset = (h_cycle * (self.config.l_cycles + 1) + l_cycle) * num_layers
                l_bp_start = self.config.l_cycles - self.config.l_bp_steps[h_cycle]
                with torch.set_grad_enabled(grad_enabled and l_cycle >= l_bp_start):
                    z_l = self.l_module(
                        z_l,
                        z_h,
                        cache_layer_offset=cache_offset,
                        **layer_kwargs,
                    )
            cache_offset = (h_cycle * (self.config.l_cycles + 1) + self.config.l_cycles) * num_layers
            z_h = self.h_module(z_h, z_l, cache_layer_offset=cache_offset, **layer_kwargs)

        return BaseModelOutputWithPast(last_hidden_state=z_h, past_key_values=past_key_values)


class HrmTextForCausalLM(LlamaForCausalLM, HrmTextPreTrainedModel):
    def __init__(self, config: HrmTextConfig):
        HrmTextPreTrainedModel.__init__(self, config)
        self.model = HrmTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        if "input_ids" in model_kwargs and model_kwargs["input_ids"].shape[1] > 0:
            inputs_tensor = model_kwargs["input_ids"]
        position_ids = torch.arange(inputs_tensor.shape[1], dtype=torch.long, device=inputs_tensor.device)
        return position_ids.unsqueeze(0).expand(inputs_tensor.shape[0], -1)


__all__ = ["HrmTextConfig", "HrmTextPreTrainedModel", "HrmTextModel", "HrmTextForCausalLM"]
