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
"""PyTorch Kimi Linear model."""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...integrations import use_kernelized_func
from ...integrations.accelerate import force_accelerate_hooks
from ...masking_utils import create_causal_mask, create_recurrent_attention_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import BaseModelOutputWithPast
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import OutputRecorder, capture_outputs
from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3DecoderLayer,
    DeepseekV3MoE,
    DeepseekV3TopkRouter,
)
from ..helium.modeling_helium import HeliumRMSNorm
from ..llama.modeling_llama import (
    LlamaForCausalLM,
    LlamaModel,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    eager_attention_forward,
)
from ..qwen2_moe.modeling_qwen2_moe import Qwen2MoeExperts, Qwen2MoeMLP
from ..qwen3_next.modeling_qwen3_next import (
    apply_mask_to_padding_states,
    causal_conv1d_fn,
    causal_conv1d_update,
)
from .configuration_kimi_linear import KimiLinearConfig


class KimiLinearRMSNorm(LlamaRMSNorm):
    pass


class KimiLinearRMSNormGated(HeliumRMSNorm):
    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight.float() * hidden_states
        hidden_states = hidden_states * torch.sigmoid(gate.float())
        return hidden_states.to(input_dtype)


class KimiLinearMLP(Qwen2MoeMLP):
    pass


class KimiLinearTopkRouter(DeepseekV3TopkRouter):
    def __init__(self, config: KimiLinearConfig):
        super().__init__(config)
        # This is a trained parameter in the released checkpoint, rather than an inference-only buffer.
        self.e_score_correction_bias = nn.Parameter(torch.empty(self.num_experts))
        self.moe_router_activation_func = config.moe_router_activation_func

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.hidden_dim)
        router_logits = F.linear(hidden_states.float(), self.weight.float())
        if self.moe_router_activation_func == "sigmoid":
            scores = router_logits.sigmoid()
        else:
            scores = router_logits.softmax(dim=1)

        # The released implementation adds the correction bias to a view of `scores` in-place. Consequently,
        # it affects both selection and selected weights. Using an out-of-place sum preserves those values and autograd.
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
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
        # Zero masking is intentional: correction biases can be negative, and the original does not use -inf here.
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weights = scores_for_choice.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights = topk_weights / denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return router_logits, topk_weights, topk_indices


class KimiLinearExperts(Qwen2MoeExperts):
    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        # The original sums all selected expert outputs in float32 before casting back to the model dtype.
        final_hidden_states = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = F.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = F.linear(current_hidden_states, self.down_proj[expert_idx])
            current_hidden_states = current_hidden_states.to(top_k_weights.dtype)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states)

        return final_hidden_states.to(hidden_states.dtype)


class KimiLinearMoE(DeepseekV3MoE):
    pass


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """FLA's L2 normalization, including its output-dtype behavior."""
    input_dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x.to(input_dtype)


def recurrent_kimi_delta_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Token-by-token Kimi delta attention, matching FLA's fused-recurrent reference."""
    initial_dtype = query.dtype
    query, key, value, g, beta = (x.float() for x in (query, key, value, g, beta))
    if use_qk_l2norm_in_kernel:
        # The recurrent FLA kernel normalizes after loading and converting to float32.
        query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
        key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)

    batch_size, sequence_length, num_heads, key_dim = key.shape
    value_dim = value.shape[-1]
    query = query * (key_dim**-0.5)
    if initial_state is None:
        last_recurrent_state = torch.zeros(
            batch_size, num_heads, key_dim, value_dim, dtype=torch.float32, device=value.device
        )
    else:
        last_recurrent_state = initial_state.float()
    core_attn_out = torch.zeros_like(value)

    for i in range(sequence_length):
        q_i, k_i, v_i = query[:, i], key[:, i], value[:, i]
        g_i, b_i = g[:, i], beta[:, i]
        last_recurrent_state = last_recurrent_state * g_i[..., None].exp()
        kv_mem = (last_recurrent_state * k_i[..., None]).sum(dim=-2)
        delta = (v_i - kv_mem) * b_i[..., None]
        last_recurrent_state = last_recurrent_state + k_i.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, i] = (last_recurrent_state * q_i.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    return core_attn_out.to(initial_dtype), last_recurrent_state


def chunk_kimi_delta_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked Kimi delta attention with per-channel key decay."""
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        # chunk_kda calls FLA's standalone L2 norm first, whose output has the input dtype.
        query = l2norm(query)
        key = l2norm(key)

    query, key, value, beta, g = (x.transpose(1, 2).contiguous().float() for x in (query, key, value, beta, g))
    batch_size, num_heads, sequence_length, key_dim = key.shape
    value_dim = value.shape[-1]
    query = query * (key_dim**-0.5)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    total_sequence_length = sequence_length + pad_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    g = F.pad(g, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, value, g, k_beta, v_beta = (
        x.reshape(batch_size, num_heads, -1, chunk_size, x.shape[-1]) for x in (query, key, value, g, k_beta, v_beta)
    )
    g = g.cumsum(dim=-2)

    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)
    decay_mask = (g.unsqueeze(-2) - g.unsqueeze(-3)).exp()
    attn = -(k_beta.unsqueeze(-2) * key.unsqueeze(-3) * decay_mask).sum(dim=-1).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)

    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp())

    if initial_state is None:
        last_recurrent_state = torch.zeros(
            batch_size, num_heads, key_dim, value_dim, dtype=torch.float32, device=value.device
        )
    else:
        last_recurrent_state = initial_state.float()
    core_attn_out = torch.zeros_like(value)

    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)
    for i in range(total_sequence_length // chunk_size):
        q_i, k_i, v_i, g_i = query[:, :, i], key[:, :, i], value[:, :, i], g[:, :, i]
        attn_inter = (q_i * g_i.exp()) @ last_recurrent_state
        attn_intra = (q_i.unsqueeze(-2) * k_i.unsqueeze(-3) * decay_mask[:, :, i]).sum(dim=-1)
        attn_intra = attn_intra.masked_fill(mask, 0)
        v_new = v_i - k_cumdecay[:, :, i] @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn_intra @ v_new
        last_recurrent_state = (
            last_recurrent_state * g_i[:, :, -1].exp().unsqueeze(-1)
            + (k_i * (g_i[:, :, -1:] - g_i).exp()).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(batch_size, num_heads, total_sequence_length, value_dim)
    core_attn_out = core_attn_out[:, :, :sequence_length]
    return core_attn_out.transpose(1, 2).contiguous().to(initial_dtype), last_recurrent_state


@use_kernelized_func([causal_conv1d_fn, causal_conv1d_update])
class KimiLinearDeltaAttention(nn.Module):
    def __init__(self, config: KimiLinearConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.head_dim = config.linear_head_dim
        self.num_heads = config.linear_num_heads
        self.projection_size = self.head_dim * self.num_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]

        self.q_proj = nn.Linear(self.hidden_size, self.projection_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.projection_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.projection_size, bias=False)
        convolution_kwargs = {
            "kernel_size": self.conv_kernel_size,
            "groups": self.projection_size,
            "bias": False,
            "padding": self.conv_kernel_size - 1,
        }
        self.q_conv1d = nn.Conv1d(self.projection_size, self.projection_size, **convolution_kwargs)
        self.k_conv1d = nn.Conv1d(self.projection_size, self.projection_size, **convolution_kwargs)
        self.v_conv1d = nn.Conv1d(self.projection_size, self.projection_size, **convolution_kwargs)

        self.A_log = nn.Parameter(torch.log(torch.empty(1, 1, self.num_heads, 1).uniform_(1, 16)))
        self.f_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.f_b_proj = nn.Linear(self.head_dim, self.projection_size, bias=False)
        self.dt_bias = nn.Parameter(torch.empty(self.projection_size))
        self.b_proj = nn.Linear(self.hidden_size, self.num_heads, bias=False)
        self.g_a_proj = nn.Linear(self.hidden_size, self.head_dim, bias=False)
        self.g_b_proj = nn.Linear(self.head_dim, self.projection_size, bias=False)
        self.o_norm = KimiLinearRMSNormGated(self.head_dim, eps=config.rms_norm_eps)
        self.o_proj = nn.Linear(self.projection_size, self.hidden_size, bias=False)

    def _convolution(
        self,
        projected_states: torch.Tensor,
        convolution: nn.Conv1d,
        state_idx: int,
        cache_params: Cache | None,
        use_precomputed_states: bool,
        **kwargs,
    ) -> torch.Tensor:
        seq_len = projected_states.shape[1]
        projected_states = projected_states.transpose(1, 2)
        if use_precomputed_states and seq_len == 1 and not cache_params.layers[self.layer_idx].record_past:
            conv_state = cache_params.layers[self.layer_idx].conv_states[state_idx]
            output = causal_conv1d_update(
                projected_states,
                conv_state,
                convolution.weight.squeeze(1),
                convolution.bias,
                activation="silu",
            )
        else:
            if cache_params is not None:
                projected_states = cache_params.update_conv_state(
                    projected_states,
                    self.layer_idx,
                    state_idx=state_idx,
                    conv_kernel_size=self.conv_kernel_size,
                )
            output = causal_conv1d_fn(
                projected_states,
                convolution.weight.squeeze(1),
                convolution.bias,
                activation="silu",
                **kwargs,
            )
            if cache_params is not None:
                output = output[:, :, -seq_len:]
        return output.transpose(1, 2)

    @force_accelerate_hooks(["q_conv1d", "k_conv1d", "v_conv1d"])
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, None]:
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len = hidden_states.shape[:2]
        use_precomputed_states = past_key_values is not None and past_key_values.has_previous_state(self.layer_idx)
        query = self._convolution(
            self.q_proj(hidden_states), self.q_conv1d, 0, past_key_values, use_precomputed_states, **kwargs
        )
        key = self._convolution(
            self.k_proj(hidden_states), self.k_conv1d, 1, past_key_values, use_precomputed_states, **kwargs
        )
        value = self._convolution(
            self.v_proj(hidden_states), self.v_conv1d, 2, past_key_values, use_precomputed_states, **kwargs
        )
        hidden_shape = (batch_size, seq_len, self.num_heads, self.head_dim)
        query, key, value = (x.view(hidden_shape) for x in (query, key, value))

        forget_gate = self.f_b_proj(self.f_a_proj(hidden_states))
        forget_gate = (forget_gate.float() + self.dt_bias.float()).view(hidden_shape)
        g = -self.A_log.float().exp() * F.softplus(forget_gate)
        beta = self.b_proj(hidden_states).float().sigmoid()
        recurrent_state = (
            past_key_values.layers[self.layer_idx].recurrent_states[0] if use_precomputed_states else None
        )

        # This threshold is part of the released model: even initial prefills of at most 64 tokens use recurrence.
        attention_function = recurrent_kimi_delta_attention if seq_len <= 64 else chunk_kimi_delta_attention
        core_attn_out, last_recurrent_state = attention_function(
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
            past_key_values.update_recurrent_state(last_recurrent_state, self.layer_idx)

        gate = self.g_b_proj(self.g_a_proj(hidden_states)).view(hidden_shape)
        output = self.o_norm(core_attn_out, gate).reshape(batch_size, seq_len, -1)
        return self.o_proj(output), None


class KimiLinearAttention(DeepseekV3Attention):
    def __init__(self, config: KimiLinearConfig, layer_idx: int):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.attention_dropout = config.attention_dropout
        self.scaling = self.qk_head_dim**-0.5
        self.is_causal = True
        self.layer_type = config.layer_types[layer_idx]

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.qk_head_dim, bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        # Unlike the other norms, the released MLA constructor uses the RMSNorm default epsilon here.
        self.kv_a_layernorm = KimiLinearRMSNorm(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: Cache | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)
        query_states = self.q_proj(hidden_states).view(query_shape).transpose(1, 2)
        q_pass, q_rot = torch.split(query_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        query_states = torch.cat((q_pass, q_rot), dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        kv_nope, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv_nope = self.kv_a_layernorm(kv_nope).view(batch_size, 1, seq_length, self.kv_lora_rank)
        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
        key_states, value_states = self.expand_kv(kv_nope, k_rot)

        # The released model caches the expanded keys and values, not the compressed MLA latents.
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
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )
        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class KimiLinearDecoderLayer(DeepseekV3DecoderLayer):
    def __init__(self, config: KimiLinearConfig, layer_idx: int):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.layer_type = config.layer_types[layer_idx]
        if self.layer_type == "linear_attention":
            self.self_attn = KimiLinearDeltaAttention(config, layer_idx)
        else:
            self.self_attn = KimiLinearAttention(config, layer_idx)

        # CODEPATH: Kimi-Linear-48B-A3B-Instruct uses a dense MLP in layer 0 and MoE in every later layer.
        if layer_idx >= config.first_k_dense_replace and layer_idx % config.moe_layer_freq == 0:
            self.block_sparse_moe = KimiLinearMoE(config)
        else:
            self.mlp = KimiLinearMLP(config)
        self.input_layernorm = KimiLinearRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = KimiLinearRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        if hasattr(self, "block_sparse_moe"):
            hidden_states = self.block_sparse_moe(hidden_states)
        else:
            hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class KimiLinearPreTrainedModel(LlamaPreTrainedModel):
    config: KimiLinearConfig
    _no_split_modules = ["KimiLinearDecoderLayer"]
    _is_stateful = True
    _keep_in_fp32_modules_strict = ["A_log", "dt_bias", "e_score_correction_bias"]
    _can_record_outputs = {
        "hidden_states": KimiLinearDecoderLayer,
        "attentions": KimiLinearAttention,
        "router_logits": OutputRecorder(KimiLinearTopkRouter, index=0),
    }

    @torch.no_grad()
    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, KimiLinearTopkRouter):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, KimiLinearExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, KimiLinearDeltaAttention):
            init.copy_(module.A_log, torch.empty_like(module.A_log).uniform_(1, 16).log_())
            init.zeros_(module.dt_bias)


class KimiLinearModel(LlamaModel):
    def __init__(self, config: KimiLinearConfig):
        KimiLinearPreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [KimiLinearDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = KimiLinearRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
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
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        hidden_states = inputs_embeds
        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)


class KimiLinearForCausalLM(LlamaForCausalLM):
    pass


__all__ = ["KimiLinearForCausalLM", "KimiLinearModel", "KimiLinearPreTrainedModel"]
