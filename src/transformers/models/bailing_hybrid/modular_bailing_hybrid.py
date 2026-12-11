# Copyright 2026 InclusionAI and The HuggingFace Inc. team. All rights reserved.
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
from typing import ClassVar

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...integrations import use_kernel_func_from_hub_with_fallback, use_kernelized_func
from ...integrations.accelerate import force_accelerate_hooks
from ...masking_utils import create_causal_mask, create_recurrent_attention_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...modeling_rope_utils import RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3DecoderLayer,
    DeepseekV3Experts,
    DeepseekV3ForCausalLM,
    DeepseekV3MLP,
    DeepseekV3MoE,
    DeepseekV3PreTrainedModel,
    DeepseekV3RMSNorm,
    DeepseekV3RotaryEmbedding,
    DeepseekV3TopkRouter,
    apply_rotary_pos_emb,
    apply_rotary_pos_emb_interleave,
    eager_attention_forward,
)
from ..glm5_next.modeling_glm5_next import Glm5NextTextForgetGate, Glm5NextTextLinearAttention
from ..qwen3_next.modeling_qwen3_next import (
    Qwen3NextRMSNormGated,
    apply_mask_to_padding_states,
    causal_conv1d_fn,
    causal_conv1d_update,
)


@auto_docstring(checkpoint="inclusionAI/Ling-3.0-flash")
@strict
class BailingHybridConfig(PreTrainedConfig):
    r"""
    linear_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each key, query, and value head in the Kimi delta attention layers.
    linear_lower_bound (`float`, *optional*, defaults to -5.0):
        Lower bound applied to the per-channel log decay. If `None`, softplus decay is used instead.
    gated_attention_proj_granularity_type (`str`, *optional*, defaults to `"head_wise"`):
        Granularity of the sigmoid gate applied to full-attention outputs. Can be `"head_wise"`, `"element_wise"`, or
        `None` to disable the gate.
    rope_interleave (`bool`, *optional*, defaults to `True`):
        Whether full-attention rotary weights use the interleaved layout.
    n_group (`int`, *optional*, defaults to 8):
        Number of groups used by the grouped expert router.
    first_k_dense_replace (`int`, *optional*, defaults to 2):
        Number of initial decoder layers that use a dense MLP instead of routed experts.
    linear_num_heads (`int`, *optional*):
        Number of Kimi delta attention heads. It is derived from `num_attention_heads`.
    linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
        Kernel size of the causal depthwise convolutions in linear-attention layers.
    num_mtp_layers (`int`, *optional*, defaults to 1):
        Number of multi-token-prediction layers stored after the base decoder layers.
    mtp_loss_scaling_factor (`float`, *optional*, defaults to 0.0):
        Scaling factor applied to each multi-token-prediction loss.

    ```python
    >>> from transformers import BailingHybridConfig, BailingHybridModel

    >>> configuration = BailingHybridConfig()
    >>> model = BailingHybridModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "bailing_hybrid"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {"num_local_experts": "n_routed_experts"}
    default_theta = 6_000_000.0

    base_model_tp_plan = {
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
    num_key_value_heads: int = 32
    hidden_act: str = "silu"
    max_position_embeddings: int = 262144
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None
    rope_interleave: bool = True
    attention_bias: bool = False
    attention_dropout: float = 0.0

    n_routed_experts: int = 512
    num_experts_per_tok: int = 8
    n_group: int = 8
    topk_group: int = 4
    moe_intermediate_size: int = 768
    shared_expert_intermediate_size: int = 768
    first_k_dense_replace: int = 2
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.5
    output_router_logits: bool = False

    kv_lora_rank: int = 512
    q_lora_rank: int | None = None
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    qk_nope_head_dim: int = 128
    gated_attention_proj_granularity_type: str | None = "head_wise"

    layer_types: list[str] | None = None
    linear_num_heads: int | None = None
    linear_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    linear_lower_bound: float | None = -5.0

    num_mtp_layers: int = 1
    mtp_loss_scaling_factor: float | int = 0.0

    pad_token_id: int | None = 156892
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = 156895

    _released_unused_fields: ClassVar[set[str]] = {
        "auto_map",
        "embedding_dropout",
        "expert_swiglu_limit_list",
        "group_norm_size",
        "kda_safe_gate",
        "linear_silu",
        "max_window_layers",
        "moe_router_enable_expert_bias",
        "mtp_use_kda",
        "no_kda_lora",
        "num_kv_heads_for_linear_attn",
        "output_dropout",
        "qk_head_dim",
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
    }

    def __post_init__(self, **kwargs):
        # Read the released remote-code config without retaining its renamed or unused fields.
        released_fields = {
            "num_experts": "n_routed_experts",
            "use_qkv_bias": "attention_bias",
            "head_dim": "linear_head_dim",
            "short_conv_kernel_size": "linear_conv_kernel_dim",
            "kda_lower_bound": "linear_lower_bound",
            "num_nextn_predict_layers": "num_mtp_layers",
        }
        for old_name, new_name in released_fields.items():
            if (value := kwargs.pop(old_name, None)) is not None:
                setattr(self, new_name, value)
        num_shared_experts = kwargs.pop("num_shared_experts", 1)
        full_attention_interval = kwargs.pop("full_attention_interval", kwargs.pop("layer_group_size", 6))
        if (value := kwargs.pop("moe_shared_expert_intermediate_size", None)) is not None:
            self.shared_expert_intermediate_size = value * num_shared_experts

        # The original rotary module always uses the full qk_rope_head_dim, independently of these released fields.
        kwargs.pop("partial_rotary_factor", None)
        self.linear_num_heads = self.num_attention_heads
        if self.layer_types is None:
            trailing_full_attention_start = self.num_hidden_layers // full_attention_interval * full_attention_interval
            self.layer_types = [
                "full_attention"
                if (layer_idx + 1) % full_attention_interval == 0 or layer_idx >= trailing_full_attention_start
                else "linear_attention"
                for layer_idx in range(self.num_hidden_layers)
            ]

        for key in self._released_unused_fields:
            kwargs.pop(key, None)
        super().__post_init__(**kwargs)

    @property
    def head_dim(self) -> int:
        """Rotary head width; the released `head_dim` field maps to `linear_head_dim` instead."""
        return self.qk_rope_head_dim

    @head_dim.setter
    def head_dim(self, value: int) -> None:
        self.qk_rope_head_dim = value


@auto_docstring
@dataclass
class BailingHybridModelOutputWithPast(MoeModelOutputWithPast):
    """Base model output with optional multi-token-prediction states.

    Args:
        mtp_hidden_states (`tuple(torch.FloatTensor)`, *optional*):
            Final hidden state from each multi-token-prediction layer.
    """

    mtp_hidden_states: tuple[torch.FloatTensor, ...] | None = None


@auto_docstring
@dataclass
class BailingHybridCausalLMOutputWithPast(MoeCausalLMOutputWithPast):
    """Causal language model output with optional multi-token-prediction outputs.

    Args:
        loss (`torch.FloatTensor`, *optional*):
            Language modeling loss, including the configured multi-token-prediction contribution.
        logits (`torch.FloatTensor`):
            Prediction scores for each vocabulary token.
        mtp_loss (`list(torch.FloatTensor)`, *optional*):
            Loss computed by each multi-token-prediction layer.
        mtp_logits (`list(torch.FloatTensor)`, *optional*):
            Logits computed by each multi-token-prediction layer.
    """

    mtp_loss: list[torch.FloatTensor] | None = None
    mtp_logits: list[torch.FloatTensor] | None = None


class BailingHybridRMSNorm(DeepseekV3RMSNorm):
    pass


class BailingHybridRotaryEmbedding(DeepseekV3RotaryEmbedding):
    pass


class BailingHybridMLP(DeepseekV3MLP):
    pass


class BailingHybridTopkRouter(DeepseekV3TopkRouter):
    pass


class BailingHybridExperts(DeepseekV3Experts):
    pass


class BailingHybridMoE(DeepseekV3MoE):
    def __init__(self, config: BailingHybridConfig):
        super().__init__(config)
        self.shared_experts = BailingHybridMLP(config=config, intermediate_size=config.shared_expert_intermediate_size)


class BailingHybridAttention(DeepseekV3Attention):
    def __init__(self, config: BailingHybridConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_a_layernorm = (
            BailingHybridRMSNorm(self.q_lora_rank, eps=config.rms_norm_eps) if self.q_lora_rank is not None else None
        )
        self.kv_a_layernorm = BailingHybridRMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.dense = nn.Linear(self.num_heads * self.v_head_dim, config.hidden_size, bias=config.attention_bias)
        del self.o_proj
        self.gated_attention_proj_granularity_type = config.gated_attention_proj_granularity_type
        if self.gated_attention_proj_granularity_type is None:
            self.g_proj = None
        elif self.gated_attention_proj_granularity_type == "head_wise":
            self.g_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        elif self.gated_attention_proj_granularity_type == "element_wise":
            self.g_proj = nn.Linear(config.hidden_size, self.num_heads * self.v_head_dim, bias=False)
        else:
            raise ValueError(
                "gated_attention_proj_granularity_type must be 'head_wise', 'element_wise', or None, got "
                f"{self.gated_attention_proj_granularity_type!r}"
            )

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

        if self.q_lora_rank is None:
            q_states = self.q_proj(hidden_states)
        else:
            q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q_states = q_states.view(query_shape).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        kv_nope, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_nope = self.kv_a_layernorm(kv_nope).view(batch_size, 1, seq_length, self.kv_lora_rank)
        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        cos, sin = position_embeddings
        if self.config.rope_interleave:
            q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
        else:
            q_rot, k_rot = apply_rotary_pos_emb(q_rot, k_rot, cos, sin)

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

        if self.g_proj is not None:
            gate = self.g_proj(hidden_states)
            gate = F.sigmoid(gate.float()).type_as(hidden_states)
            if self.gated_attention_proj_granularity_type == "head_wise":
                attn_output = attn_output * gate[:, :, :, None]
            else:
                attn_output = attn_output * gate.view(batch_size, seq_length, self.num_heads, self.v_head_dim)

        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        return self.dense(attn_output), attn_weights


class BailingHybridRMSNormGated(Qwen3NextRMSNormGated):
    def __init__(self, hidden_size: int, eps: float = 1e-6, **kwargs) -> None:
        super().__init__(hidden_size, eps, **kwargs)
        self.activation = "sigmoid"

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight.to(torch.float32) * hidden_states
        hidden_states = hidden_states * ACT2FN[self.activation](gate.to(torch.float32))
        return hidden_states.to(input_dtype)


def l2norm(x: torch.FloatTensor, dim: int = -1, eps: float = 1e-6):
    """L2 normalization with the epsilon placement used by the original FLA kernels."""
    return x / torch.sqrt((x * x).sum(dim=dim, keepdim=True) + eps)


@use_kernel_func_from_hub_with_fallback("fused_recurrent_kda", "fla")
def recurrent_kimi_delta_attention(
    query,
    key,
    value,
    g,
    beta,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    initial_dtype = query.dtype
    query, key, value, g, beta = [x.to(torch.float32) for x in (query, key, value, g, beta)]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    batch_size, sequence_length, num_heads, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    query = query * (query.shape[-1] ** -0.5)
    core_attn_out = torch.zeros(
        batch_size, sequence_length, num_heads, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_i = query[:, i]
        k_i = key[:, i]
        v_i = value[:, i]
        g_i = g[:, i][..., None].exp()
        b_i = beta[:, i][..., None]
        last_recurrent_state = last_recurrent_state * g_i
        kv_mem = (last_recurrent_state * k_i[..., None]).sum(dim=-2)
        delta = (v_i - kv_mem) * b_i
        last_recurrent_state = last_recurrent_state + k_i.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, i] = (last_recurrent_state * q_i.unsqueeze(-1)).sum(dim=-2)

    return core_attn_out.to(initial_dtype), last_recurrent_state if output_final_state else None


@use_kernel_func_from_hub_with_fallback("chunk_kda", "fla")
def chunk_kimi_delta_attention(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    initial_dtype = query.dtype
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = query.shape[-1] ** -0.5
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    total_sequence_length = sequence_length + pad_size

    query = F.pad(query, (0, 0, 0, pad_size)) * scale
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    g = F.pad(g, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, value, g, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, g, k_beta, v_beta)
    ]
    g = g.cumsum(dim=-2)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    strict_mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)
    decay_mask = (g.unsqueeze(-2) - g.unsqueeze(-3)).masked_fill(strict_mask[..., None], float("-inf")).exp().float()
    attn = -(k_beta.unsqueeze(-2) * key.unsqueeze(-3) * decay_mask).sum(dim=-1).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)

    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp())
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)

    for i in range(total_sequence_length // chunk_size):
        q_i = query[:, :, i]
        k_i = key[:, :, i]
        v_i = value[:, :, i]
        g_i = g[:, :, i]
        attn_inter = (q_i * g_i.exp()) @ last_recurrent_state
        attn_intra = (
            (q_i.unsqueeze(-2) * k_i.unsqueeze(-3) * decay_mask[:, :, i]).sum(dim=-1).masked_fill(strict_mask, 0)
        )
        v_new = v_i - k_cumdecay[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn_intra @ v_new
        last_recurrent_state = (
            last_recurrent_state * g_i[:, :, -1].exp().unsqueeze(-1)
            + (k_i * (g_i[:, :, -1:] - g_i).exp()).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(batch_size, num_heads, -1, v_head_dim)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    return core_attn_out.transpose(1, 2).contiguous().to(initial_dtype), last_recurrent_state


class BailingHybridForgetGate(Glm5NextTextForgetGate):
    def __init__(self, config: BailingHybridConfig):
        super().__init__(config)
        del self.f_a_proj
        del self.f_b_proj
        self.f_proj = nn.Linear(config.hidden_size, self.qkv_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_shape = (*hidden_states.shape[:2], -1, self.head_dim)
        forget_gate = self.f_proj(hidden_states)
        g = (forget_gate.float() + self.dt_bias.float().view(1, 1, -1)).view(hidden_shape)
        decay_rate = self.A_log.float().view(1, 1, self.num_heads, 1).exp()
        if self.safe_gate_lower_bound is not None:
            return self.safe_gate_lower_bound * torch.sigmoid(decay_rate * g)
        return -decay_rate * F.softplus(g)


@use_kernelized_func(
    [chunk_kimi_delta_attention, recurrent_kimi_delta_attention, causal_conv1d_fn, causal_conv1d_update]
)
class BailingHybridLinearAttention(Glm5NextTextLinearAttention):
    def __init__(self, config: BailingHybridConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        del self.conv1d
        convolution_kwargs = {
            "bias": False,
            "kernel_size": self.conv_kernel_size,
            "padding": self.conv_kernel_size - 1,
        }
        self.q_conv1d = nn.Conv1d(self.qkv_dim, self.qkv_dim, groups=self.qkv_dim, **convolution_kwargs)
        self.k_conv1d = nn.Conv1d(self.qkv_dim, self.qkv_dim, groups=self.qkv_dim, **convolution_kwargs)
        self.v_conv1d = nn.Conv1d(self.qkv_dim, self.qkv_dim, groups=self.qkv_dim, **convolution_kwargs)
        self.forget_gate = BailingHybridForgetGate(config)
        del self.g_a_proj
        del self.g_b_proj
        self.g_proj = nn.Linear(config.hidden_size, self.qkv_dim, bias=False)
        self.o_norm = BailingHybridRMSNormGated(self.head_dim, eps=config.rms_norm_eps)

    @force_accelerate_hooks(["q_conv1d", "k_conv1d", "v_conv1d"])
    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, None]:
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len = hidden_states.shape[:2]
        hidden_shape = (batch_size, seq_len, -1, self.head_dim)
        use_precomputed_states = past_key_values is not None and past_key_values.has_previous_state(self.layer_idx)

        mixed_qkv = torch.cat(
            [self.q_proj(hidden_states), self.k_proj(hidden_states), self.v_proj(hidden_states)], dim=-1
        ).transpose(1, 2)
        if use_precomputed_states:
            conv_state = past_key_values.layers[self.layer_idx].conv_states[0]
            recurrent_state = past_key_values.layers[self.layer_idx].recurrent_states[0]
        else:
            recurrent_state = None

        conv_weight = torch.cat([self.q_conv1d.weight, self.k_conv1d.weight, self.v_conv1d.weight], dim=0).squeeze(1)
        if use_precomputed_states and seq_len == 1 and not past_key_values.layers[self.layer_idx].record_past:
            mixed_qkv = causal_conv1d_update(
                mixed_qkv,
                conv_state,
                weight=conv_weight,
                bias=None,
                activation=self.activation,
            )
        else:
            if past_key_values is not None:
                mixed_qkv = past_key_values.update_conv_state(
                    mixed_qkv, self.layer_idx, conv_kernel_size=self.conv_kernel_size
                )
            mixed_qkv = causal_conv1d_fn(
                mixed_qkv,
                weight=conv_weight,
                bias=None,
                activation=self.activation,
                **kwargs,
            )
            mixed_qkv = mixed_qkv[:, :, -seq_len:]

        query, key, value = torch.split(mixed_qkv.transpose(1, 2), [self.qkv_dim] * 3, dim=-1)
        query = query.view(hidden_shape)
        key = key.view(hidden_shape)
        value = value.view(hidden_shape)
        g = self.forget_gate(hidden_states)
        beta = torch.sigmoid(self.b_proj(hidden_states).float())

        # The released implementation uses its recurrent kernel through length 64 and chunk_kda above it.
        if seq_len <= 64:
            core_attn_out, last_recurrent_state = recurrent_kimi_delta_attention(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=past_key_values is not None,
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
                initial_state=recurrent_state,
                output_final_state=past_key_values is not None,
                use_qk_l2norm_in_kernel=True,
                **kwargs,
            )

        if past_key_values is not None:
            past_key_values.update_recurrent_state(last_recurrent_state.to(torch.float32), self.layer_idx)
        gate = self.g_proj(hidden_states).view(hidden_shape)
        output = self.o_norm(core_attn_out, gate).reshape(batch_size, seq_len, -1)
        return self.o_proj(output), None


class BailingHybridDecoderLayer(DeepseekV3DecoderLayer):
    def __init__(self, config: BailingHybridConfig, layer_idx: int):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.layer_type = config.layer_types[layer_idx]
        self.self_attn = (
            BailingHybridAttention(config, layer_idx)
            if self.layer_type == "full_attention"
            else BailingHybridLinearAttention(config, layer_idx)
        )
        self.mlp = BailingHybridMoE(config) if layer_idx >= config.first_k_dense_replace else BailingHybridMLP(config)
        self.input_layernorm = BailingHybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = BailingHybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class BailingHybridMTPLayer(BailingHybridDecoderLayer):
    def __init__(self, config: BailingHybridConfig, layer_idx: int):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.layer_type = "full_attention"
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
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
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
            position_ids=position_ids,
            past_key_values=past_key_values,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return self.final_layernorm(residual + hidden_states)


class BailingHybridPreTrainedModel(DeepseekV3PreTrainedModel):
    config: BailingHybridConfig
    _no_split_modules = ["BailingHybridDecoderLayer", "BailingHybridMTPLayer"]
    _is_stateful = True
    _can_record_outputs = {
        "hidden_states": BailingHybridDecoderLayer,
        "attentions": BailingHybridAttention,
        "router_logits": OutputRecorder(BailingHybridTopkRouter, index=0),
    }
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "A_log", "dt_bias"]
    _keys_to_ignore_on_load_unexpected = []

    @torch.no_grad()
    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, BailingHybridTopkRouter):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, BailingHybridExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, BailingHybridForgetGate):
            init.copy_(module.A_log, torch.empty_like(module.A_log).uniform_(1.0, 16.0).log_())
            init.uniform_(module.dt_bias, a=math.log(1e-3), b=math.log(1e-1))
            dt = module.dt_bias.exp().clamp_min(1e-4)
            init.copy_(module.dt_bias, dt + torch.log(-torch.expm1(-dt)))
        elif isinstance(module, BailingHybridRMSNormGated):
            init.ones_(module.weight)


@auto_docstring
class BailingHybridModel(BailingHybridPreTrainedModel):
    def __init__(self, config: BailingHybridConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [
                BailingHybridDecoderLayer(config, layer_idx)
                if layer_idx < config.num_hidden_layers
                else BailingHybridMTPLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers + config.num_mtp_layers)
            ]
        )
        self.norm = BailingHybridRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = BailingHybridRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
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
        run_mtp: bool = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BailingHybridModelOutputWithPast:
        r"""
        Args:
            run_mtp (`bool`, *optional*, defaults to `False`):
                Whether to run the multi-token-prediction layers after the base decoder.
        """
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
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        main_hidden_states = hidden_states

        mtp_hidden_states = None
        if run_mtp and self.config.num_mtp_layers > 0:
            if input_ids is None:
                raise ValueError("MTP requires input_ids rather than inputs_embeds")
            mtp_hidden_states = []
            for decoder_layer in self.layers[self.config.num_hidden_layers :]:
                input_ids = torch.roll(input_ids, shifts=-1, dims=-1)
                input_ids[:, -1] = 0
                mtp_inputs_embeds = self.embed_tokens(input_ids)
                hidden_states = decoder_layer(
                    mtp_inputs_embeds,
                    hidden_states,
                    attention_mask=causal_mask_mapping["full_attention"],
                    position_embeddings=position_embeddings,
                    position_ids=position_ids,
                    past_key_values=None,
                    use_cache=False,
                    **kwargs,
                )
                mtp_hidden_states.append(hidden_states)

        return BailingHybridModelOutputWithPast(
            last_hidden_state=main_hidden_states,
            past_key_values=past_key_values,
            mtp_hidden_states=mtp_hidden_states,
        )


class BailingHybridForCausalLM(DeepseekV3ForCausalLM):
    @can_return_tuple
    @auto_docstring(checkpoint="inclusionAI/Ling-3.0-flash")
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
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        run_mtp = labels is not None and self.config.num_mtp_layers > 0
        outputs: BailingHybridModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            run_mtp=run_mtp,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :]).float()
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        all_mtp_logits = None
        all_mtp_loss = None
        if run_mtp:
            all_mtp_logits = []
            all_mtp_loss = []
            shifted_labels = labels.clone()
            for mtp_hidden_states in outputs.mtp_hidden_states:
                mtp_logits = self.lm_head(mtp_hidden_states).float()
                all_mtp_logits.append(mtp_logits)
                shifted_labels = torch.roll(shifted_labels, shifts=-1, dims=-1)
                shifted_labels[:, -1] = -100
                mtp_loss = self.loss_function(
                    logits=mtp_logits,
                    labels=shifted_labels,
                    vocab_size=self.config.vocab_size,
                    **kwargs,
                )
                all_mtp_loss.append(mtp_loss)
                loss = loss + self.config.mtp_loss_scaling_factor * mtp_loss

        return BailingHybridCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            mtp_loss=all_mtp_loss,
            mtp_logits=all_mtp_logits,
        )


__all__ = [
    "BailingHybridConfig",
    "BailingHybridPreTrainedModel",
    "BailingHybridModel",
    "BailingHybridForCausalLM",
]
