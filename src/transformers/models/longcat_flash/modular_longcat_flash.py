# coding=utf-8
# Copyright 2025 Meituan and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch LongCat-Flash model."""

from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PretrainedConfig, layer_type_validation
from ...masking_utils import create_causal_mask
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_rope_utils import rope_config_validation
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import check_model_inputs
from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3MLP,
    DeepseekV3RMSNorm,
    DeepseekV3RotaryEmbedding,
    apply_rotary_pos_emb_interleave,
    eager_attention_forward,
)
from ..llama.modeling_llama import LlamaForCausalLM, LlamaModel, LlamaPreTrainedModel


class LongcatFlashConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`LongcatFlashModel`]. It is used to instantiate a
    LongCat-Flash model according to the specified arguments, defining the model architecture. Instantiating a
    configuration with the defaults will yield a configuration for
    [meituan-longcat/LongCat-Flash-Chat](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat).

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 131072):
            Vocabulary size of the LongCat-Flash model.
        hidden_size (`int`, *optional*, defaults to 6144):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 12288):
            Dimension of the dense MLP representations.
        moe_intermediate_size (`int`, *optional*, defaults to 2048):
            Dimension of each routed expert's MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 28):
            Number of decoder blocks. Each block contains two attention sublayers.
        num_attention_heads (`int`, *optional*, defaults to 64):
            Number of attention heads for each attention sublayer.
        num_key_value_heads (`int`, *optional*):
            Number of key-value heads. Defaults to `num_attention_heads`.
        n_routed_experts (`int`, *optional*, defaults to 512):
            Number of routed experts in each MoE module.
        routed_scaling_factor (`float`, *optional*, defaults to 6.0):
            Scaling factor applied to routed expert weights.
        kv_lora_rank (`int`, *optional*, defaults to 512):
            Rank of the key-value low-rank projection.
        q_lora_rank (`int`, *optional*, defaults to 1536):
            Rank of the query low-rank projection.
        qk_rope_head_dim (`int`, *optional*, defaults to 64):
            Dimension of the query/key head components using rotary position embeddings.
        v_head_dim (`int`, *optional*, defaults to 128):
            Dimension of each value head.
        qk_nope_head_dim (`int`, *optional*, defaults to 128):
            Dimension of the query/key head components without rotary position embeddings.
        mla_scale_q_lora (`bool`, *optional*, defaults to `True`):
            Whether to scale the query low-rank projection output.
        mla_scale_kv_lora (`bool`, *optional*, defaults to `True`):
            Whether to scale the key-value low-rank projection output.
        num_experts_per_tok (`int`, *optional*, defaults to 12):
            Number of experts selected for each token, including identity experts.
        norm_topk_prob (`bool`, *optional*, defaults to `False`):
            Whether to normalize the selected expert probabilities.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            Non-linear activation function in the MLPs.
        max_position_embeddings (`int`, *optional*, defaults to 131072):
            Maximum sequence length supported by the model.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            Epsilon used by the hidden-state RMS normalization layers.
        initializer_range (`float`, *optional*, defaults to 0.006):
            Standard deviation used to initialize weight matrices.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return past key/value states.
        pad_token_id (`int`, *optional*):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 1):
            Beginning-of-sequence token id.
        eos_token_id (`int`, *optional*, defaults to 2):
            End-of-sequence token id.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie input and output word embeddings.
        rope_theta (`float`, *optional*, defaults to 10000000.0):
            Base period of the rotary position embeddings.
        rope_scaling (`Dict`, *optional*):
            Configuration for scaling rotary position embeddings.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use biases in the attention projections.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout probability for attention probabilities.
        attention_method (`str`, *optional*, defaults to `"MLA"`):
            Attention method used by the attention sublayers. Only `"MLA"` is supported.
        router_bias (`bool`, *optional*, defaults to `False`):
            Whether the router classifier has a bias parameter.
        zero_expert_num (`int`, *optional*, defaults to 256):
            Number of identity experts appended to the routed experts. `None` disables identity experts.
        zero_expert_type (`str`, *optional*, defaults to `"identity"`):
            Type of the additional zero-weight-free experts. Only `"identity"` is supported.
        layer_types (`list[str]`, *optional*):
            Attention type for every attention sublayer. By default, all `2 * num_hidden_layers` entries are
            `"full_attention"`.

    ```python
    >>> from transformers import LongcatFlashConfig, LongcatFlashModel

    >>> configuration = LongcatFlashConfig()
    >>> model = LongcatFlashModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "longcat_flash"
    keys_to_ignore_at_inference = ["past_key_values"]
    base_model_tp_plan = {
        "layers.*.self_attn.*.q_a_proj": "colwise",
        "layers.*.self_attn.*.q_b_proj": "colwise",
        "layers.*.self_attn.*.kv_a_proj_with_mqa": "colwise",
        "layers.*.self_attn.*.kv_b_proj": "colwise",
        "layers.*.self_attn.*.o_proj": "rowwise",
        "layers.*.mlp.experts.*.gate_proj": "local_colwise",
        "layers.*.mlp.experts.*.up_proj": "local_colwise",
        "layers.*.mlp.experts.*.down_proj": "local_rowwise",
        "layers.*.mlp.experts.*": "local",
        "layers.*.mlps.*.gate_proj": "local_colwise",
        "layers.*.mlps.*.up_proj": "local_colwise",
        "layers.*.mlps.*.down_proj": "local_rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size=131072,
        hidden_size=6144,
        intermediate_size=12288,
        moe_intermediate_size=2048,
        num_hidden_layers=28,
        num_attention_heads=64,
        num_key_value_heads=None,
        n_routed_experts=512,
        routed_scaling_factor=6.0,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=64,
        v_head_dim=128,
        qk_nope_head_dim=128,
        mla_scale_q_lora=True,
        mla_scale_kv_lora=True,
        num_experts_per_tok=12,
        norm_topk_prob=False,
        hidden_act="silu",
        max_position_embeddings=131072,
        rms_norm_eps=1e-5,
        initializer_range=0.006,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        rope_theta=10000000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        attention_method="MLA",
        router_bias=False,
        zero_expert_num=256,
        zero_expert_type="identity",
        layer_types=None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_attention_heads if num_key_value_heads is None else num_key_value_heads
        self.n_routed_experts = n_routed_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.head_dim = qk_rope_head_dim
        self.mla_scale_q_lora = mla_scale_q_lora
        self.mla_scale_kv_lora = mla_scale_kv_lora
        self.num_experts_per_tok = num_experts_per_tok
        self.norm_topk_prob = norm_topk_prob
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.attention_method = attention_method
        self.router_bias = router_bias
        self.zero_expert_num = zero_expert_num
        self.zero_expert_type = zero_expert_type

        if self.attention_method != "MLA":
            raise ValueError('attention_method should be "MLA"')
        if self.rope_scaling is not None and "type" in self.rope_scaling:
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]
        rope_config_validation(self)

        self.layer_types = layer_types
        if self.layer_types is None:
            self.layer_types = ["full_attention"] * (2 * self.num_hidden_layers)
        layer_type_validation(self.layer_types, 2 * self.num_hidden_layers)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["LongcatFlashConfig"]


class LongcatFlashRMSNorm(DeepseekV3RMSNorm):
    pass


class LongcatFlashRotaryEmbedding(DeepseekV3RotaryEmbedding):
    pass


class LongcatFlashMLP(DeepseekV3MLP):
    pass


class LongcatFlashRouterClassifier(nn.Linear):
    def forward(self, hidden_states):
        return F.linear(hidden_states.type(torch.float32), self.weight.type(torch.float32))


class LongcatFlashTopkRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = (
            config.n_routed_experts
            if config.zero_expert_num is None
            else config.n_routed_experts + config.zero_expert_num
        )
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        self.router_bias = config.router_bias

        self.classifier = LongcatFlashRouterClassifier(
            config.hidden_size, self.n_routed_experts, bias=self.router_bias
        )
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_routed_experts, dtype=torch.float32))

    @torch.no_grad()
    def get_topk_indices(self, scores):
        scores_for_choice = scores.view(-1, self.n_routed_experts) + self.e_score_correction_bias.unsqueeze(0)
        topk_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]
        return topk_indices

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.config.hidden_size)
        router_logits = self.classifier(hidden_states)
        scores = router_logits.softmax(dim=-1)
        topk_indices = self.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
        if self.norm_topk_prob:
            denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            topk_weights /= denominator
        topk_weights = topk_weights * self.routed_scaling_factor
        return topk_indices, topk_weights


class LongcatFlashMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.experts = nn.ModuleList(
            [
                LongcatFlashMLP(config, intermediate_size=config.moe_intermediate_size)
                for _ in range(config.n_routed_experts)
            ]
        )
        self.router = LongcatFlashTopkRouter(config)
        self.zero_expert_num = config.zero_expert_num
        self.zero_expert_type = config.zero_expert_type

    def moe(self, hidden_states: torch.Tensor, topk_indices: torch.Tensor, topk_weights: torch.Tensor):
        final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
        total_experts = len(self.experts) if self.zero_expert_num is None else len(self.experts) + self.zero_expert_num

        expert_mask = F.one_hot(topk_indices, num_classes=total_experts)
        expert_mask = expert_mask.permute(2, 0, 1)

        for expert_idx in range(total_experts):
            expert = self.experts[expert_idx] if expert_idx < len(self.experts) else None
            mask = expert_mask[expert_idx]
            token_indices, weight_indices = torch.where(mask)

            if token_indices.numel() > 0:
                expert_weights = topk_weights[token_indices, weight_indices]
                expert_input = hidden_states[token_indices]

                if self.zero_expert_num is None or expert_idx < len(self.experts):
                    expert_output = expert(expert_input)
                elif self.zero_expert_type == "identity":
                    expert_output = expert_input
                else:
                    raise ValueError("Unknown zero expert type")

                weighted_output = expert_output * expert_weights.unsqueeze(-1)
                final_hidden_states.index_add_(0, token_indices, weighted_output)

        return final_hidden_states.type(hidden_states.dtype)

    def forward(self, hidden_states):
        orig_shape = hidden_states.shape
        topk_indices, topk_weights = self.router(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        hidden_states = self.moe(hidden_states, topk_indices, topk_weights).view(*orig_shape)
        return hidden_states


class LongcatFlashMLA(nn.Module):
    """Multi-head latent attention with scaled low-rank projections."""

    def __init__(self, config: LongcatFlashConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.v_head_dim = config.v_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_head_dim = config.qk_head_dim
        self.is_causal = True

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.qk_head_dim, bias=False)
        else:
            self.q_a_proj = nn.Linear(config.hidden_size, config.q_lora_rank, bias=config.attention_bias)
            self.q_a_layernorm = LongcatFlashRMSNorm(config.q_lora_rank)
            self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(
            config.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = LongcatFlashRMSNorm(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )

        self.mla_scale_q_lora = (
            (config.hidden_size / config.q_lora_rank) ** 0.5
            if config.mla_scale_q_lora and config.q_lora_rank is not None
            else None
        )
        self.mla_scale_kv_lora = (
            (config.hidden_size / config.kv_lora_rank) ** 0.5 if config.mla_scale_kv_lora else None
        )
        self.scaling = self.qk_head_dim ** (-0.5)

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, seq_length = hidden_states.shape[:-1]
        query_shape = (batch_size, seq_length, -1, self.qk_head_dim)
        key_shape = (batch_size, seq_length, -1, self.qk_nope_head_dim + self.v_head_dim)

        if self.q_lora_rank is None:
            q_states = self.q_proj(hidden_states)
        else:
            q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q_states = q_states.view(query_shape).transpose(1, 2)
        q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        if self.mla_scale_q_lora is not None:
            q_pass = q_pass * self.mla_scale_q_lora
            q_rot = q_rot * self.mla_scale_q_lora

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        k_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pass = self.kv_a_layernorm(k_pass)

        if self.mla_scale_kv_lora is not None:
            k_pass = k_pass * self.mla_scale_kv_lora

        k_pass = self.kv_b_proj(k_pass).view(key_shape).transpose(1, 2)
        k_pass, value_states = torch.split(k_pass, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)

        cos, sin = position_embeddings
        q_rot, k_rot = apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
        k_rot = k_rot.expand(*k_pass.shape[:-1], -1)

        query_states = torch.cat((q_pass, q_rot), dim=-1)
        key_states = torch.cat((k_pass, k_rot), dim=-1)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        if self.config._attn_implementation == "flash_attention_2" and self.qk_head_dim != self.v_head_dim:
            value_states = F.pad(value_states, [0, self.qk_head_dim - self.v_head_dim])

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
            **kwargs,
        )

        if self.config._attn_implementation == "flash_attention_2" and self.qk_head_dim != self.v_head_dim:
            attn_output = attn_output[:, :, :, : self.v_head_dim]

        attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


def create_attention_block(class_name, *args, **kwargs):
    attention_mapping = {"MLA": LongcatFlashMLA}
    chosen_class = attention_mapping.get(class_name)
    if not chosen_class:
        raise ValueError(f"No class found for name: {class_name}")
    return chosen_class(*args, **kwargs)


class LongcatFlashDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LongcatFlashConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.mlp = LongcatFlashMoE(config)

        attention_types = config.layer_types[layer_idx * 2 : (layer_idx + 1) * 2]
        if attention_types != ["full_attention", "full_attention"]:
            raise ValueError("LongCat-Flash only supports full attention sublayers")
        self.self_attn = nn.ModuleList(
            [
                create_attention_block(config.attention_method, config=config, layer_idx=layer_idx * 2 + i)
                for i in range(2)
            ]
        )
        self.mlps = nn.ModuleList(
            [LongcatFlashMLP(config, intermediate_size=config.intermediate_size) for _ in range(2)]
        )
        self.input_layernorm = nn.ModuleList(
            [LongcatFlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps) for _ in range(2)]
        )
        self.post_attention_layernorm = nn.ModuleList(
            [LongcatFlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps) for _ in range(2)]
        )

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        for i in range(2):
            residual = hidden_states
            hidden_states = self.input_layernorm[i](hidden_states)
            hidden_states, _ = self.self_attn[i](
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = residual + hidden_states

            residual = hidden_states
            hidden_states = self.post_attention_layernorm[i](hidden_states)
            if i == 0:
                shortcut_mlp_output = self.mlp(hidden_states)
            hidden_states = self.mlps[i](hidden_states)
            hidden_states = residual + hidden_states
            if i == 1:
                hidden_states = hidden_states + shortcut_mlp_output

        return hidden_states


class LongcatFlashPreTrainedModel(LlamaPreTrainedModel):
    _can_compile_fullgraph = False
    _can_record_outputs = {
        "hidden_states": LongcatFlashDecoderLayer,
        "attentions": LongcatFlashMLA,
    }


class LongcatFlashModel(LlamaModel):
    _keys_to_ignore_on_load_unexpected = [r"model\.mtp.*"]

    @check_model_inputs
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if isinstance(attention_mask, dict):
            causal_mask = attention_mask["full_attention"]
        else:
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
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)


class LongcatFlashForCausalLM(LlamaForCausalLM):
    _keys_to_ignore_on_load_unexpected = [r"model\.mtp.*"]

    def forward(
        self,
        **super_kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, LongcatFlashForCausalLM

        >>> model = LongcatFlashForCausalLM.from_pretrained("/path/to/LongCat-Flash-Chat-native")
        >>> tokenizer = AutoTokenizer.from_pretrained("meituan-longcat/LongCat-Flash-Chat")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?"
        ```"""
        return super().forward(**super_kwargs)


__all__ = [
    "LongcatFlashConfig",
    "LongcatFlashPreTrainedModel",
    "LongcatFlashModel",
    "LongcatFlashForCausalLM",
]
