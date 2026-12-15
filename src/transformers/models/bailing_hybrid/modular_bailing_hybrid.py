# Copyright 2026 Ant Group and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch Bailing Hybrid model."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import ClassVar

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...integrations import use_kernelized_func
from ...integrations.accelerate import force_accelerate_hooks
from ...masking_utils import create_causal_mask, create_recurrent_attention_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3Experts,
    DeepseekV3ForCausalLM,
    DeepseekV3MLP,
    DeepseekV3MoE,
    DeepseekV3TopkRouter,
    apply_rotary_pos_emb_interleave,
)
from ..glm5_next.modeling_glm5_next import (
    Glm5NextTextForgetGate,
    Glm5NextTextLinearAttention,
    Glm5NextTextRMSNormGated,
    chunk_kimi_delta_attention,
    recurrent_kimi_delta_attention,
)
from ..kimi_linear.modeling_kimi_linear import KimiLinearDecoderLayer, KimiLinearModel, KimiLinearPreTrainedModel
from ..llama.modeling_llama import LlamaRMSNorm, eager_attention_forward
from ..mixtral.modeling_mixtral import MixtralDecoderLayer
from ..qwen3_next.modeling_qwen3_next import (
    Qwen3NextRotaryEmbedding,
    apply_mask_to_padding_states,
    causal_conv1d_update,
)


@auto_docstring(checkpoint="inclusionAI/Ling-3.0-flash")
@strict
class BailingHybridConfig(PreTrainedConfig):
    r"""
    layer_types (`list[str]`, *optional*):
        Per-layer attention schedule, containing `"linear_attention"` or `"full_attention"`.
    mlp_layer_types (`list[str]`, *optional*):
        Per-layer feed-forward schedule, containing `"dense"` or `"sparse"`.
    linear_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each head in the linear attention layers.
    linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
        Kernel size of the short convolutions in the linear attention layers.
    linear_lower_bound (`float`, *optional*, defaults to -5.0):
        Lower bound of the linear-attention forget gate.
    n_group (`int`, *optional*, defaults to 8):
        Number of groups used by the routed-expert scorer.
    num_mtp_layers (`int`, *optional*, defaults to 1):
        Number of multi-token-prediction layers stored after the main decoder layers.
    mtp_loss_scaling_factor (`float`, *optional*, defaults to 0.0):
        Scaling factor applied to each multi-token-prediction loss.

    ```python
    >>> from transformers import BailingHybridConfig, BailingHybridModel

    >>> config = BailingHybridConfig()
    >>> model = BailingHybridModel(config)
    ```"""

    model_type = "bailing_hybrid"
    keys_to_ignore_at_inference = ["past_key_values"]
    default_theta = 6_000_000.0
    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.kv_a_proj_with_mqa": "mla_kv_a_proj",
        "layers.*.self_attn.kv_b_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.self_attn.dense": "rowwise",
        "layers.*.mlp.experts.gate_up_proj": "packed_colwise",
        "layers.*.mlp.experts.down_proj": "rowwise",
        "layers.*.mlp.experts": "moe_tp_experts",
        "layers.*.mlp.shared_experts.gate_proj": "colwise",
        "layers.*.mlp.shared_experts.up_proj": "colwise",
        "layers.*.mlp.shared_experts.down_proj": "rowwise",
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
        "layers.*.mlp.experts.gate_up_proj": "grouped_gemm",
        "layers.*.mlp.experts.down_proj": "grouped_gemm",
        "layers.*.mlp.experts": "ep_dispatch_experts",
    }

    vocab_size: int = 157184
    hidden_size: int = 2560
    intermediate_size: int = 6144
    num_hidden_layers: int = 42
    num_attention_heads: int = 32
    num_key_value_heads: int | None = 32
    hidden_act: str = "silu"
    max_position_embeddings: int = 262144
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    pad_token_id: int | None = 156892
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = 156895
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None
    attention_bias: bool = False
    attention_dropout: float | int | None = 0.0
    output_router_logits: bool = False

    num_local_experts: int = 512
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    n_group: int = 8
    topk_group: int = 4
    moe_intermediate_size: int = 768
    shared_expert_intermediate_size: int = 768
    routed_scaling_factor: float = 2.5
    norm_topk_prob: ClassVar[bool] = True

    kv_lora_rank: int = 512
    q_lora_rank: ClassVar[int | None] = None
    qk_rope_head_dim: int = 64
    qk_nope_head_dim: int = 128
    v_head_dim: int = 128

    layer_types: list[str] | None = None
    mlp_layer_types: list[str] | None = None
    linear_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    linear_lower_bound: float = -5.0

    num_mtp_layers: int = 1
    mtp_loss_scaling_factor: float | int = 0.0

    def __post_init__(self, **kwargs):
        # The release stores schedules and a few dimensions under vendor names. Derive the native config without
        # retaining those duplicate fields. Unused training/remote-code switches are deliberately not model config.
        self.num_local_experts = kwargs.pop("num_experts", self.num_local_experts)
        self.n_shared_experts = kwargs.pop("num_shared_experts", self.n_shared_experts)
        self.num_mtp_layers = kwargs.pop("num_nextn_predict_layers", self.num_mtp_layers)
        self.shared_expert_intermediate_size = kwargs.pop(
            "moe_shared_expert_intermediate_size", self.shared_expert_intermediate_size
        )
        self.attention_bias = kwargs.pop("use_qkv_bias", self.attention_bias)
        if self.layer_types is None:
            self.linear_head_dim = kwargs.pop("head_dim", self.linear_head_dim)
        else:
            # Native configs serialize the derived MLA `head_dim`; it is not the vendor's linear-attention dimension.
            kwargs.pop("head_dim", None)
        self.linear_conv_kernel_dim = kwargs.pop("short_conv_kernel_size", self.linear_conv_kernel_dim)
        self.linear_lower_bound = kwargs.pop("kda_lower_bound", self.linear_lower_bound)
        self.linear_num_heads = self.num_attention_heads

        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        # The release's partial_rotary_factor=0.5 selects qk_rope_head_dim from the linear-attention head_dim.
        self.head_dim = self.linear_head_dim

        layer_group_size = kwargs.pop("layer_group_size", 6)
        if self.layer_types is None:
            last_full_group = self.num_hidden_layers // layer_group_size * layer_group_size
            self.layer_types = [
                "full_attention"
                if (layer_idx + 1) % layer_group_size == 0 or layer_idx >= last_full_group
                else "linear_attention"
                for layer_idx in range(self.num_hidden_layers)
            ]
        first_k_dense_replace = kwargs.pop("first_k_dense_replace", 2)
        if self.mlp_layer_types is None:
            self.mlp_layer_types = [
                "dense" if layer_idx < first_k_dense_replace else "sparse"
                for layer_idx in range(self.num_hidden_layers)
            ]

        for key in (
            "auto_map",
            "embedding_dropout",
            "expert_swiglu_limit_list",
            "gated_attention_proj_granularity_type",
            "group_norm_size",
            "kda_safe_gate",
            "linear_silu",
            "max_window_layers",
            "moe_router_enable_expert_bias",
            "mtp_use_kda",
            "no_kda_lora",
            "num_kv_heads_for_linear_attn",
            "output_dropout",
            "norm_topk_prob",
            "q_lora_rank",
            "qk_head_dim",
            "rope_interleave",
            "rotary_dim",
            "router_dtype",
            "scale_router_input",
            "score_function",
            "scoring_func",
            "seq_aux",
            "share_expert_swiglu_limit_list",
            "topk_method",
            "up_proj_norm",
            "use_bias",
            "use_kda_lora",
            "use_mla_nope",
            "use_nGPT",
            "use_qk_norm",
            "value_norm",
        ):
            kwargs.pop(key, None)
        super().__post_init__(**kwargs)


class BailingHybridRMSNorm(LlamaRMSNorm):
    pass


class BailingHybridRotaryEmbedding(Qwen3NextRotaryEmbedding):
    pass


class BailingHybridMLP(DeepseekV3MLP):
    pass


class BailingHybridExperts(DeepseekV3Experts):
    pass


class BailingHybridTopkRouter(DeepseekV3TopkRouter):
    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))
        scores = router_logits.sigmoid()
        scores_for_choice = scores + self.e_score_correction_bias
        group_scores = (
            scores_for_choice.view(-1, self.num_group, self.num_experts // self.num_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.num_group, self.num_experts // self.num_group)
            .reshape(-1, self.num_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        # The released router returns experts in descending score order.
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1)[1]
        topk_weights = scores.gather(1, topk_indices)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weights = topk_weights * self.routed_scaling_factor
        return router_logits, topk_weights, topk_indices


class BailingHybridMoE(DeepseekV3MoE):
    def __init__(self, config: BailingHybridConfig):
        super().__init__(config)
        self.shared_experts = BailingHybridMLP(
            config=config,
            intermediate_size=config.shared_expert_intermediate_size * config.n_shared_experts,
        )


class BailingHybridAttention(DeepseekV3Attention):
    def __init__(self, config: BailingHybridConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        del self.o_proj
        self.dense = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=config.attention_bias)
        self.g_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)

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

        q_states = self.q_proj(hidden_states)
        q_states = q_states.view(query_shape).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        kv_nope, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_nope = self.kv_a_layernorm(kv_nope).view(batch_size, 1, seq_length, self.kv_lora_rank)
        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)

        if past_key_values is not None:
            kv_nope, k_rot = past_key_values.update(kv_nope, k_rot, self.layer_idx)

        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states, value_states = self.expand_kv(kv_nope, k_rot)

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

        gate = torch.sigmoid(self.g_proj(hidden_states).float()).type_as(hidden_states)
        attn_output = attn_output * gate[..., None]
        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        return self.dense(attn_output), attn_weights


class BailingHybridForgetGate(Glm5NextTextForgetGate):
    def __init__(self, config: BailingHybridConfig):
        super().__init__(config)
        self.f_a_proj = nn.Identity()
        self.f_b_proj = nn.Linear(config.hidden_size, self.qkv_dim, bias=False)


class BailingHybridRMSNormGated(Glm5NextTextRMSNormGated):
    pass


class BailingHybridShortConvolution(nn.Conv1d):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bias = self.bias.float() if self.bias is not None else None
        return super()._conv_forward(hidden_states, self.weight.float(), bias)


@use_kernelized_func([chunk_kimi_delta_attention, recurrent_kimi_delta_attention, causal_conv1d_update])
class BailingHybridDeltaAttention(Glm5NextTextLinearAttention):
    def __init__(self, config: BailingHybridConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.forget_gate = BailingHybridForgetGate(config)
        del self.g_a_proj
        del self.g_b_proj
        self.g_proj = nn.Linear(config.hidden_size, self.qkv_dim, bias=False)
        self.o_norm = BailingHybridRMSNormGated(self.head_dim, eps=self.layer_norm_epsilon)
        self.conv1d = BailingHybridShortConvolution(
            self.conv_dim,
            self.conv_dim,
            self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
            padding=self.conv_kernel_size - 1,
        )

    @force_accelerate_hooks("conv1d")
    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len = hidden_states.shape[:2]
        hidden_shape = (batch_size, seq_len, -1, self.head_dim)
        mixed_qkv = torch.cat(
            [self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)], dim=-1
        ).transpose(1, 2)

        use_precomputed_states = cache_params is not None and cache_params.has_previous_state(self.layer_idx)
        if use_precomputed_states:
            conv_state = cache_params.layers[self.layer_idx].conv_states[0]
            recurrent_state = cache_params.layers[self.layer_idx].recurrent_states[0]

        if use_precomputed_states and seq_len == 1:
            mixed_qkv = causal_conv1d_update(
                mixed_qkv.float(),
                conv_state,
                weight=self.conv1d.weight.squeeze(1).float(),
                bias=self.conv1d.bias,
                activation=None,
            )
        else:
            if cache_params is not None:
                mixed_qkv = cache_params.update_conv_state(
                    mixed_qkv, self.layer_idx, conv_kernel_size=self.conv_kernel_size
                )
            mixed_qkv = self.conv1d(mixed_qkv.float())[:, :, : mixed_qkv.shape[-1]]
            mixed_qkv = mixed_qkv[:, :, -seq_len:]

        mixed_qkv = ACT2FN[self.activation](mixed_qkv.float()).to(hidden_states.dtype)
        query, key, value = torch.split(mixed_qkv.transpose(1, 2), [self.qkv_dim] * 3, dim=-1)
        query = query.view(hidden_shape)
        key = key.view(hidden_shape)
        value = value.view(hidden_shape)
        g = self.forget_gate(hidden_states)
        beta = self.b_proj(hidden_states).float().sigmoid()

        # This is the released implementation's mode switch, including for cache-free forwards.
        if seq_len <= 64:
            core_attn_out, last_recurrent_state = recurrent_kimi_delta_attention(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state if use_precomputed_states else None,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
                **kwargs,
            )
        else:
            core_attn_out, last_recurrent_state = chunk_kimi_delta_attention(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state if use_precomputed_states else None,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
                **kwargs,
            )

        if cache_params is not None:
            cache_params.update_recurrent_state(last_recurrent_state.to(torch.float32), self.layer_idx)
        gate = self.g_proj(hidden_states).view(hidden_shape)
        output = self.o_norm(core_attn_out, gate).reshape(batch_size, seq_len, -1)
        return self.o_proj(output)


class BailingHybridDecoderLayer(KimiLinearDecoderLayer):
    def __init__(self, config: BailingHybridConfig, layer_idx: int):
        super().__init__(config, min(layer_idx, config.num_hidden_layers - 1))
        self.block_type = config.layer_types[layer_idx] if layer_idx < config.num_hidden_layers else "full_attention"
        self.self_attn = (
            BailingHybridAttention(config, layer_idx)
            if layer_idx >= config.num_hidden_layers or config.layer_types[layer_idx] == "full_attention"
            else BailingHybridDeltaAttention(config, layer_idx)
        )
        self.mlp = (
            BailingHybridMLP(config, intermediate_size=config.intermediate_size)
            if layer_idx < config.num_hidden_layers and config.mlp_layer_types[layer_idx] == "dense"
            else BailingHybridMoE(config)
        )
        self.input_layernorm = BailingHybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = BailingHybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class BailingHybridMTPLayer(MixtralDecoderLayer):
    def __init__(self, config: BailingHybridConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.block_type = "full_attention"
        self.self_attn = BailingHybridAttention(config, layer_idx)
        self.mlp = BailingHybridMoE(config)
        self.input_layernorm = BailingHybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = BailingHybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.enorm = BailingHybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = BailingHybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.final_layernorm = BailingHybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = nn.Linear(config.hidden_size * 2, config.hidden_size, bias=False)

    def forward(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        input_embeds = self.enorm(input_embeds)
        hidden_states = self.hnorm(hidden_states)
        hidden_states = self.eh_proj(torch.cat([input_embeds, hidden_states], dim=-1))
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=None,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return self.final_layernorm(residual + hidden_states)


@auto_docstring(custom_intro="Bailing Hybrid base-model outputs, including optional multi-token-prediction states.")
@dataclass
class BailingHybridModelOutputWithPast(MoeModelOutputWithPast):
    """Bailing Hybrid base-model outputs.

    Args:
        last_hidden_state (`torch.FloatTensor`, *optional*):
            Hidden states from the final main-decoder normalization layer.
        mtp_hidden_states (`list(torch.FloatTensor)`, *optional*):
            Hidden states produced by the multi-token-prediction layers.
    """

    mtp_hidden_states: list[torch.FloatTensor] | None = None


@auto_docstring(custom_intro="Bailing Hybrid causal-language-model outputs, including optional MTP losses and logits.")
@dataclass
class BailingHybridCausalLMOutputWithPast(MoeCausalLMOutputWithPast):
    """Bailing Hybrid causal-language-model outputs.

    Args:
        loss (`torch.FloatTensor`, *optional*):
            Language-modeling loss, including the configured MTP contribution when labels are provided.
        logits (`torch.FloatTensor`, *optional*):
            Prediction scores from the main language-modeling head.
        mtp_loss (`list(torch.FloatTensor)`, *optional*):
            Losses from the multi-token-prediction layers.
        mtp_logits (`list(torch.FloatTensor)`, *optional*):
            Logits from the multi-token-prediction layers.
    """

    mtp_loss: list[torch.FloatTensor] | None = None
    mtp_logits: list[torch.FloatTensor] | None = None


def append_mtp_hidden_states(func):
    @wraps(func)
    def wrapper(self, *args, **kwargs):
        outputs = func(self, *args, **kwargs)
        if (
            isinstance(outputs, BailingHybridModelOutputWithPast)
            and outputs.hidden_states is not None
            and outputs.mtp_hidden_states is not None
        ):
            outputs.hidden_states = (*outputs.hidden_states, *outputs.mtp_hidden_states)
        return outputs

    return wrapper


@auto_docstring
class BailingHybridPreTrainedModel(KimiLinearPreTrainedModel):
    config: BailingHybridConfig
    _no_split_modules = ["BailingHybridDecoderLayer", "BailingHybridMTPLayer"]
    _keep_in_fp32_modules_strict = ["A_log", "dt_bias", "e_score_correction_bias"]

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, BailingHybridForgetGate):
            init.copy_(module.A_log, init.uniform_(module.A_log, a=1.0, b=16.0).log())
            init.uniform_(module.dt_bias, a=math.log(1e-3), b=math.log(1e-1))
            dt = module.dt_bias.exp().clamp_min(1e-4)
            init.copy_(module.dt_bias, dt + torch.log(-torch.expm1(-dt)))
        elif isinstance(module, BailingHybridExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, BailingHybridTopkRouter):
            init.kaiming_uniform_(module.weight, a=math.sqrt(5))
            init.zeros_(module.e_score_correction_bias)


@auto_docstring
class BailingHybridModel(KimiLinearModel):
    def __init__(self, config: BailingHybridConfig):
        super().__init__(config)
        self.layers = nn.ModuleList(
            [BailingHybridDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
            + [
                BailingHybridMTPLayer(config, config.num_hidden_layers + layer_idx)
                for layer_idx in range(config.num_mtp_layers)
            ]
        )
        self.rotary_emb = BailingHybridRotaryEmbedding(config=config)

    @append_mtp_hidden_states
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
        run_mtp: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BailingHybridModelOutputWithPast:
        r"""
        Args:
            run_mtp (`bool`, *optional*, defaults to `False`):
                Whether to run the multi-token-prediction layers after the main decoder.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if run_mtp and input_ids is None:
            raise ValueError("Multi-token prediction requires input_ids")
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
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer_idx, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[layer_idx]],
                position_embeddings=position_embeddings,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        main_hidden_states = hidden_states

        mtp_hidden_states = None
        if run_mtp and self.config.num_mtp_layers > 0:
            shifted_input_ids = torch.roll(input_ids, shifts=-1, dims=-1)
            shifted_input_ids[:, -1] = 0
            shifted_embeds = self.embed_tokens(shifted_input_ids)
            mtp_hidden_states = []
            for decoder_layer in self.layers[self.config.num_hidden_layers :]:
                hidden_states = decoder_layer(
                    shifted_embeds,
                    hidden_states,
                    attention_mask=causal_mask_mapping["full_attention"],
                    position_embeddings=position_embeddings,
                    **kwargs,
                )
                mtp_hidden_states.append(hidden_states)

        return BailingHybridModelOutputWithPast(
            last_hidden_state=main_hidden_states,
            past_key_values=past_key_values if use_cache else None,
            mtp_hidden_states=mtp_hidden_states,
        )


class BailingHybridForCausalLM(DeepseekV3ForCausalLM):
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
        output_router_logits: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BailingHybridCausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, BailingHybridForCausalLM

        >>> model = BailingHybridForCausalLM.from_pretrained("inclusionAI/Ling-3.0-flash", device_map="auto")
        >>> tokenizer = AutoTokenizer.from_pretrained("inclusionAI/Ling-3.0-flash")
        >>> inputs = tokenizer("The future of efficient language models is", return_tensors="pt").to(model.device)
        >>> generated = model.generate(**inputs, max_new_tokens=20)
        >>> print(tokenizer.decode(generated[0], skip_special_tokens=True))
        ```
        """
        run_mtp = labels is not None and self.config.num_mtp_layers > 0
        if output_router_logits is not None:
            kwargs["output_router_logits"] = output_router_logits
        outputs: BailingHybridModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            run_mtp=run_mtp,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :]).float()
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        mtp_loss = None
        mtp_logits = None
        if run_mtp:
            mtp_loss = []
            mtp_logits = []
            shifted_labels = labels.clone()
            for mtp_hidden_state in outputs.mtp_hidden_states:
                logits_mtp = self.lm_head(mtp_hidden_state).float()
                mtp_logits.append(logits_mtp)
                shifted_labels = torch.roll(shifted_labels, shifts=-1, dims=-1)
                shifted_labels[:, -1] = -100
                loss_mtp = self.loss_function(
                    logits=logits_mtp,
                    labels=shifted_labels,
                    vocab_size=self.config.vocab_size,
                    **kwargs,
                )
                mtp_loss.append(loss_mtp)
                loss = loss + self.config.mtp_loss_scaling_factor * loss_mtp

        return BailingHybridCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            mtp_loss=mtp_loss,
            mtp_logits=mtp_logits,
        )


__all__ = [
    "BailingHybridConfig",
    "BailingHybridPreTrainedModel",
    "BailingHybridModel",
    "BailingHybridForCausalLM",
]
