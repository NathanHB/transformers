# Copyright 2025 Xiaomi Corporation and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch MiMo-V2-Flash model."""

from collections.abc import Callable
from typing import Optional

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...integrations import use_experts_implementation
from ...masking_utils import create_causal_mask, create_sliding_window_causal_mask
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS, RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ..deepseek_v3.modeling_deepseek_v3 import DeepseekV3TopkRouter
from ..gemma3.modeling_gemma3 import Gemma3RotaryEmbedding
from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaForCausalLM,
    LlamaModel,
    LlamaRMSNorm,
    apply_rotary_pos_emb,
    repeat_kv,
)
from ..mellum.modeling_mellum import MellumDecoderLayer
from ..olmo3.modeling_olmo3 import Olmo3PreTrainedModel
from ..qwen2_moe.modeling_qwen2_moe import Qwen2MoeExperts, Qwen2MoeMLP
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock


@auto_docstring(checkpoint="XiaomiMiMo/MiMo-V2-Flash")
@strict
class MiMoV2FlashConfig(PreTrainedConfig):
    r"""
    attention_value_scale (`float`, *optional*, defaults to 0.707):
        Multiplicative scale applied to value states before they enter attention and the cache.
    add_swa_attention_sink_bias (`bool`, *optional*, defaults to `True`):
        Whether sliding-window attention layers have a learned attention-sink logit.
    add_full_attention_sink_bias (`bool`, *optional*, defaults to `False`):
        Whether full-attention layers have a learned attention-sink logit.
    swa_num_attention_heads (`int`, *optional*, defaults to 64):
        Number of query heads in sliding-window attention layers.
    swa_num_key_value_heads (`int`, *optional*, defaults to 8):
        Number of key/value heads in sliding-window attention layers.
    swa_head_dim (`int`, *optional*, defaults to 192):
        Query/key head dimension in sliding-window attention layers.
    swa_v_head_dim (`int`, *optional*, defaults to 128):
        Value head dimension in sliding-window attention layers.
    mlp_layer_types (`list[str]`, *optional*):
        Whether each layer uses a dense MLP or routed experts. Defaults to one dense layer followed by sparse layers.
    scoring_func (`str`, *optional*, defaults to `"sigmoid"`):
        Scoring function used by the expert router.
    n_group (`int`, *optional*, defaults to 1):
        Number of expert groups used during top-k routing.
    topk_method (`str`, *optional*, defaults to `"noaux_tc"`):
        Auxiliary-loss-free top-k routing method.

    ```python
    >>> from transformers import MiMoV2FlashConfig, MiMoV2FlashModel

    >>> configuration = MiMoV2FlashConfig()
    >>> model = MiMoV2FlashModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "mimo_v2_flash"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {"num_local_experts": "num_experts"}

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.experts.gate_up_proj": "packed_colwise",
        "layers.*.mlp.experts.down_proj": "rowwise",
        "layers.*.mlp.experts": "moe_tp_experts",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }
    base_model_ep_plan = {
        "layers.*.mlp.gate": "ep_router",
        "layers.*.mlp.experts.gate_up_proj": "grouped_gemm",
        "layers.*.mlp.experts.down_proj": "grouped_gemm",
        "layers.*.mlp.experts": "moe_tp_experts",
    }

    vocab_size: int = 152576
    hidden_size: int = 4096
    intermediate_size: int = 16384
    num_hidden_layers: int = 48
    num_attention_heads: int = 64
    num_key_value_heads: int | None = 4
    hidden_act: str = "silu"
    max_position_embeddings: int = 262144
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    attention_value_scale: float = 0.707
    head_dim: int = 192
    v_head_dim: int = 128
    swa_num_attention_heads: int = 64
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 192
    swa_v_head_dim: int = 128
    add_swa_attention_sink_bias: bool = True
    add_full_attention_sink_bias: bool = False
    sliding_window: int | None = 128
    layer_types: list[str] | None = None
    mlp_layer_types: list[str] | None = None
    moe_intermediate_size: int = 2048
    num_experts: int = 256
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    scoring_func: str = "sigmoid"
    n_group: int = 1
    topk_group: int = 1
    topk_method: str = "noaux_tc"
    routed_scaling_factor: float | None = None
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None

    def __post_init__(self, **kwargs):
        self.rms_norm_eps = kwargs.pop("layernorm_epsilon", self.rms_norm_eps)
        self.num_experts = kwargs.pop("n_routed_experts", self.num_experts)
        kwargs.pop("n_shared_experts", None)
        kwargs.pop("auto_map", None)
        kwargs.pop("hybrid_block_size", None)
        hybrid_layer_pattern = kwargs.pop("hybrid_layer_pattern", None)
        moe_layer_freq = kwargs.pop("moe_layer_freq", None)

        if self.layer_types is None:
            if hybrid_layer_pattern is not None:
                self.layer_types = [
                    "sliding_attention" if pattern == 1 else "full_attention" for pattern in hybrid_layer_pattern
                ]
            else:
                self.layer_types = [
                    "full_attention" if layer_idx % 6 == 0 else "sliding_attention"
                    for layer_idx in range(self.num_hidden_layers)
                ]
        if self.mlp_layer_types is None:
            if moe_layer_freq is not None:
                self.mlp_layer_types = ["sparse" if frequency else "dense" for frequency in moe_layer_freq]
            else:
                self.mlp_layer_types = ["dense"] + ["sparse"] * (self.num_hidden_layers - 1)

        # These duplicate the released `sliding_window` and are not read by the model.
        kwargs.pop("sliding_window_size", None)
        kwargs.pop("attention_chunk_size", None)

        PreTrainedConfig.__post_init__(
            self, **kwargs, ignore_keys_at_rope_validation={"full_attention", "sliding_attention"}
        )

    def convert_rope_params_to_dict(self, **kwargs):
        rope_theta = kwargs.pop("rope_theta", 5_000_000.0)
        swa_rope_theta = kwargs.pop("swa_rope_theta", 10_000.0)
        partial_rotary_factor = kwargs.pop("partial_rotary_factor", 0.334)
        kwargs.pop("rope_scaling", None)
        if self.rope_parameters is None:
            kwargs["rope_parameters"] = {
                "full_attention": {
                    "rope_type": "default",
                    "rope_theta": rope_theta,
                    "partial_rotary_factor": partial_rotary_factor,
                },
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": swa_rope_theta,
                    "partial_rotary_factor": partial_rotary_factor,
                },
            }
        return kwargs


class MiMoV2FlashRMSNorm(LlamaRMSNorm):
    pass


class MiMoV2FlashRotaryEmbedding(Gemma3RotaryEmbedding):
    def __init__(self, config: MiMoV2FlashConfig):
        super().__init__(config)

    @staticmethod
    def compute_default_rope_parameters(
        config: MiMoV2FlashConfig | None = None,
        device: Optional["torch.device"] = None,
        seq_len: int | None = None,
        layer_type: str | None = None,
    ) -> tuple["torch.Tensor", float]:
        rope_params = config.rope_parameters[layer_type]
        base = rope_params["rope_theta"]
        partial_rotary_factor = rope_params.get("partial_rotary_factor", 1.0)
        head_dim = config.swa_head_dim if layer_type == "sliding_attention" else config.head_dim
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0


class MiMoV2FlashMLP(Qwen2MoeMLP):
    pass


class MiMoV2FlashTopkRouter(DeepseekV3TopkRouter):
    def __init__(self, config: MiMoV2FlashConfig):
        super().__init__(config)
        del self.e_score_correction_bias
        self.e_score_correction_bias = nn.Parameter(torch.empty(config.num_experts))
        self.routed_scaling_factor = config.routed_scaling_factor if config.routed_scaling_factor is not None else 1.0
        # The original does not renormalize a single selected expert.
        self.norm_topk_prob = config.norm_topk_prob and self.top_k > 1
        self.scoring_func = config.scoring_func
        self.topk_method = config.topk_method

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.scoring_func != "sigmoid":
            raise NotImplementedError(f"Unsupported MoE scoring function: {self.scoring_func}")
        if self.topk_method != "noaux_tc":
            raise NotImplementedError(f"Unsupported MoE top-k method: {self.topk_method}")
        return super().forward(hidden_states)


@use_experts_implementation
class MiMoV2FlashExperts(Qwen2MoeExperts):
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        # Router weights are float32 in the original, which also makes the expert accumulation float32.
        final_hidden_states = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(current_hidden_states, self.down_proj[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states)

        return final_hidden_states.type(hidden_states.dtype)


class MiMoV2FlashSparseMoeBlock(Qwen3MoeSparseMoeBlock):
    def __init__(self, config: MiMoV2FlashConfig):
        super().__init__(config)
        self.gate = MiMoV2FlashTopkRouter(config)
        self.experts = MiMoV2FlashExperts(config)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sinks: torch.Tensor | None = None,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask[:, :, :, : key_states.shape[-2]]

    if sinks is not None:
        sinks = sinks.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
        attn_weights = torch.cat([attn_weights, sinks], dim=-1)

    attn_weights = attn_weights - attn_weights.max(dim=-1, keepdim=True).values
    probs = F.softmax(attn_weights, dim=-1, dtype=attn_weights.dtype)
    if sinks is not None:
        probs = probs[..., :-1]

    attn_weights = F.dropout(probs, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    return attn_output.transpose(1, 2).contiguous(), attn_weights


class MiMoV2FlashAttention(LlamaAttention):
    def __init__(self, config: MiMoV2FlashConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.layer_type = config.layer_types[layer_idx]
        is_swa = self.layer_type == "sliding_attention"
        self.sliding_window = config.sliding_window if is_swa else None
        if is_swa:
            self.head_dim = config.swa_head_dim
            self.v_head_dim = config.swa_v_head_dim
            self.num_attention_heads = config.swa_num_attention_heads
            self.num_key_value_heads = config.swa_num_key_value_heads
        else:
            self.head_dim = config.head_dim
            self.v_head_dim = config.v_head_dim
            self.num_attention_heads = config.num_attention_heads
            self.num_key_value_heads = config.num_key_value_heads

        self.rope_dim = int(self.head_dim * config.rope_parameters[self.layer_type].get("partial_rotary_factor", 1.0))
        del self.num_key_value_groups
        del self.scaling
        del self.q_proj
        del self.k_proj
        del self.v_proj
        del self.o_proj
        num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.num_key_value_groups = num_key_value_groups
        self.attention_dropout = config.attention_dropout
        self.scaling = float(self.head_dim) ** -0.5
        self.is_causal = True

        q_hidden_size = self.num_attention_heads * self.head_dim
        k_hidden_size = self.num_key_value_heads * self.head_dim
        v_hidden_size = self.num_key_value_heads * self.v_head_dim
        o_hidden_size = self.num_attention_heads * self.v_head_dim
        self.q_proj = nn.Linear(config.hidden_size, q_hidden_size, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, k_hidden_size, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, v_hidden_size, bias=config.attention_bias)
        self.o_proj = nn.Linear(o_hidden_size, config.hidden_size, bias=False)

        has_sink = (config.add_swa_attention_sink_bias and is_swa) or (
            config.add_full_attention_sink_bias and not is_swa
        )
        self.attention_sink_bias = (
            nn.Parameter(torch.empty(config.num_attention_heads), requires_grad=False) if has_sink else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        qk_hidden_shape = (*input_shape, -1, self.head_dim)
        v_hidden_shape = (*input_shape, -1, self.v_head_dim)

        query_states = self.q_proj(hidden_states).view(qk_hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(qk_hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(v_hidden_shape).transpose(1, 2)
        value_states = value_states * self.config.attention_value_scale

        cos, sin = position_embeddings
        query_rope, query_nope = query_states.split([self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
        key_rope, key_nope = key_states.split([self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
        query_rope, key_rope = apply_rotary_pos_emb(query_rope, key_rope, cos, sin)
        query_states = torch.cat([query_rope, query_nope], dim=-1)
        key_states = torch.cat([key_rope, key_nope], dim=-1)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sinks=self.attention_sink_bias,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class MiMoV2FlashDecoderLayer(MellumDecoderLayer):
    pass


@auto_docstring
class MiMoV2FlashPreTrainedModel(Olmo3PreTrainedModel):
    config: MiMoV2FlashConfig
    _supports_flash_attn = False
    _supports_flex_attn = False
    _keys_to_ignore_on_load_unexpected = [
        r"^model\.mtp\.",
        r"weight_scale_inv$",
        r"(?:gate_up|down|up)_proj_scale_inv$",
    ]

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, MiMoV2FlashTopkRouter):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, MiMoV2FlashExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, MiMoV2FlashAttention) and module.attention_sink_bias is not None:
            init.zeros_(module.attention_sink_bias)
        elif isinstance(module, MiMoV2FlashRotaryEmbedding):
            for layer_type in module.layer_types:
                rope_init_fn = module.compute_default_rope_parameters
                if module.rope_type[layer_type] != "default":
                    rope_init_fn = ROPE_INIT_FUNCTIONS[module.rope_type[layer_type]]
                curr_inv_freq, _ = rope_init_fn(module.config, layer_type=layer_type)
                init.copy_(getattr(module, f"{layer_type}_inv_freq"), curr_inv_freq)
                init.copy_(getattr(module, f"{layer_type}_original_inv_freq"), curr_inv_freq)


class MiMoV2FlashModel(LlamaModel):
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
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            mask_creation_functions = {
                "full_attention": lambda: create_causal_mask(**mask_kwargs),
                "sliding_attention": lambda: create_sliding_window_causal_mask(**mask_kwargs),
            }
            causal_mask_mapping = {
                layer_type: mask_creation_functions[layer_type]() for layer_type in set(self.config.layer_types)
            }

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.rotary_emb(hidden_states, position_ids, layer_type)
            for layer_type in set(self.config.layer_types)
        }
        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            layer_type = self.config.layer_types[layer_idx]
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[layer_type],
                position_embeddings=position_embeddings[layer_type],
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class MiMoV2FlashForCausalLM(LlamaForCausalLM):
    def forward(
        self,
        **super_kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the causal language modeling loss. Indices should be in `[0, config.vocab_size]`
            or -100; tokens set to -100 are ignored.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, MiMoV2FlashForCausalLM

        >>> model = MiMoV2FlashForCausalLM.from_pretrained("XiaomiMiMo/MiMo-V2-Flash")
        >>> tokenizer = AutoTokenizer.from_pretrained("XiaomiMiMo/MiMo-V2-Flash")
        >>> inputs = tokenizer("The capital of France is", return_tensors="pt")
        >>> generated = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        >>> tokenizer.decode(generated[0], skip_special_tokens=True)
        ```
        """
        return super().forward(**super_kwargs)


__all__ = [
    "MiMoV2FlashConfig",
    "MiMoV2FlashPreTrainedModel",
    "MiMoV2FlashModel",
    "MiMoV2FlashForCausalLM",
]
