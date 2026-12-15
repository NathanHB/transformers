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

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from ...cache_utils import Cache
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import CausalLMOutputWithPast
from ...processing_utils import Unpack
from ...utils import TransformersKwargs
from ...utils.deprecation import deprecate_kwarg
from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3ForCausalLM,
    DeepseekV3MLP,
    DeepseekV3Model,
    DeepseekV3RMSNorm,
    DeepseekV3RotaryEmbedding,
)
from ..llama.modeling_llama import LlamaPreTrainedModel
from .configuration_longcat_flash import LongcatFlashConfig


class LongcatFlashRMSNorm(DeepseekV3RMSNorm):
    pass


class LongcatFlashRotaryEmbedding(DeepseekV3RotaryEmbedding):
    pass


class LongcatFlashMLP(DeepseekV3MLP):
    pass


class LongcatFlashRouterClassifier(nn.Linear):
    def forward(self, hidden_states):
        return F.linear(hidden_states.float(), self.weight.float())


class LongcatFlashTopkRouter(nn.Module):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts + config.zero_expert_num
        self.routed_scaling_factor = config.routed_scaling_factor
        self.router_bias = config.router_bias

        self.classifier = LongcatFlashRouterClassifier(
            config.hidden_size, self.n_routed_experts, bias=self.router_bias
        )
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_routed_experts))

    @torch.no_grad()
    def get_topk_indices(self, scores):
        scores_for_choice = scores.view(-1, self.n_routed_experts) + self.e_score_correction_bias.unsqueeze(0)
        return torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]

    def forward(self, hidden_states):
        hidden_states = hidden_states.view(-1, self.config.hidden_size)
        router_logits = self.classifier(hidden_states)
        scores = router_logits.softmax(dim=-1)
        topk_indices = self.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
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

    def moe(self, hidden_states, topk_indices, topk_weights):
        final_hidden_states = torch.zeros_like(hidden_states, dtype=topk_weights.dtype)
        total_experts = len(self.experts) + self.zero_expert_num

        expert_mask = F.one_hot(topk_indices, num_classes=total_experts).permute(2, 0, 1)
        for expert_idx in range(total_experts):
            expert = self.experts[expert_idx] if expert_idx < len(self.experts) else None
            token_indices, weight_indices = torch.where(expert_mask[expert_idx])

            if token_indices.numel() > 0:
                expert_weights = topk_weights[token_indices, weight_indices]
                expert_input = hidden_states[token_indices]
                if expert_idx < len(self.experts):
                    expert_output = expert(expert_input)
                elif self.zero_expert_type == "identity":
                    expert_output = expert_input
                else:
                    raise ValueError(f"Unknown zero expert type: {self.zero_expert_type}")

                weighted_output = expert_output * expert_weights.unsqueeze(-1)
                final_hidden_states.index_add_(0, token_indices, weighted_output)

        return final_hidden_states.type(hidden_states.dtype)

    def forward(self, hidden_states):
        orig_shape = hidden_states.shape
        topk_indices, topk_weights = self.router(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        return self.moe(hidden_states, topk_indices, topk_weights).view(*orig_shape)


class LongcatFlashScaledLinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=False, *, scale):
        super().__init__(in_features, out_features, bias=bias)
        self.scale = scale

    def forward(self, hidden_states):
        return super().forward(hidden_states) * self.scale


class LongcatFlashScaledRMSNorm(LongcatFlashRMSNorm):
    def __init__(self, hidden_size, scale, eps=1e-6):
        super().__init__(hidden_size, eps=eps)
        self.scale = scale

    def forward(self, hidden_states):
        return super().forward(hidden_states) * self.scale


class LongcatFlashMLA(DeepseekV3Attention):
    def __init__(self, config: LongcatFlashConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_b_proj = LongcatFlashScaledLinear(
            config.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            bias=False,
            scale=(config.hidden_size / self.q_lora_rank) ** 0.5,
        )
        self.kv_a_layernorm = LongcatFlashScaledRMSNorm(
            self.kv_lora_rank, scale=(config.hidden_size / self.kv_lora_rank) ** 0.5
        )


class LongcatFlashDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LongcatFlashConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.mlp = LongcatFlashMoE(config)
        self.self_attn = nn.ModuleList([LongcatFlashMLA(config=config, layer_idx=layer_idx * 2 + i) for i in range(2)])
        self.mlps = nn.ModuleList([LongcatFlashMLP(config) for _ in range(2)])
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
    ) -> torch.FloatTensor:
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
    config: LongcatFlashConfig
    _can_compile_fullgraph = False
    _can_record_outputs = {
        "hidden_states": LongcatFlashDecoderLayer,
        "attentions": LongcatFlashMLA,
    }


class LongcatFlashModel(DeepseekV3Model):
    _keys_to_ignore_on_load_unexpected = [r"model\.mtp.*"]


class LongcatFlashForCausalLM(DeepseekV3ForCausalLM):
    _keys_to_ignore_on_load_unexpected = [r"model\.mtp.*"]

    def forward(self, **super_kwargs: Unpack[TransformersKwargs]) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, LongcatFlashForCausalLM

        >>> model = LongcatFlashForCausalLM.from_pretrained("meituan-longcat/LongCat-Flash-Chat")
        >>> tokenizer = AutoTokenizer.from_pretrained("meituan-longcat/LongCat-Flash-Chat")
        >>> inputs = tokenizer("LongCat-Flash is a mixture-of-experts model.", return_tensors="pt")
        >>> generate_ids = model.generate(**inputs, max_new_tokens=30)
        ```
        """
        return super().forward(**super_kwargs)


__all__ = ["LongcatFlashPreTrainedModel", "LongcatFlashModel", "LongcatFlashForCausalLM"]
