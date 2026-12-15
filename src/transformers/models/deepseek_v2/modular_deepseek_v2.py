# coding=utf-8
# Copyright 2025 DeepSeek-AI and The HuggingFace Inc. team. All rights reserved.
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

import copy
from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from ...cache_utils import Cache
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS
from ...processing_utils import Unpack
from ...utils import TransformersKwargs
from ..deepseek_v3.modeling_deepseek_v3 import (
    DeepseekV3Attention,
    DeepseekV3MLP,
    DeepseekV3MoE,
    DeepseekV3PreTrainedModel,
)
from ..llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)
from .configuration_deepseek_v2 import DeepseekV2Config


class DeepseekV2RMSNorm(LlamaRMSNorm):
    pass


class DeepseekV2RotaryEmbedding(LlamaRotaryEmbedding):
    def __init__(self, config: DeepseekV2Config, device=None):
        super().__init__()
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = self.rope_init_fn(config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

        if self.rope_type == "yarn" and "original_max_position_embeddings" in config.rope_scaling:
            rope_config = copy.copy(config)
            rope_config.max_position_embeddings = int(
                config.rope_scaling["factor"] * config.rope_scaling["original_max_position_embeddings"]
            )
            inv_freq, self.attention_scaling = self.rope_init_fn(rope_config, device)
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.original_inv_freq = self.inv_freq


class DeepseekV2MLP(DeepseekV3MLP):
    pass


class AddAuxiliaryLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, loss):
        ctx.dtype = loss.dtype
        ctx.required_aux_loss = loss.requires_grad
        return x

    @staticmethod
    def backward(ctx, grad_output):
        grad_loss = None
        if ctx.required_aux_loss:
            grad_loss = torch.ones(1, dtype=ctx.dtype, device=grad_output.device)
        return grad_output, grad_loss


class DeepseekV2TopkRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.scoring_func = config.scoring_func
        self.alpha = config.aux_loss_alpha
        self.seq_aux = config.seq_aux
        self.topk_method = config.topk_method
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, config.hidden_size)))
        self.aux_loss = None

    def forward(self, hidden_states):
        batch_size, sequence_length, hidden_size = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_size)
        router_logits = F.linear(hidden_states.float(), self.weight.float())
        if self.scoring_func == "softmax":
            scores = router_logits.softmax(dim=-1, dtype=torch.float32)
        else:
            raise NotImplementedError(f"Unsupported scoring function for MoE gating: {self.scoring_func}")

        if self.topk_method == "gready":
            topk_weights, topk_indices = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        elif self.topk_method == "group_limited_greedy":
            group_scores = scores.view(-1, self.n_group, self.n_routed_experts // self.n_group).max(dim=-1).values
            group_indices = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
            group_mask = torch.zeros_like(group_scores)
            group_mask.scatter_(1, group_indices, 1)
            score_mask = (
                group_mask.unsqueeze(-1)
                .expand(-1, self.n_group, self.n_routed_experts // self.n_group)
                .reshape(-1, self.n_routed_experts)
            )
            masked_scores = scores.masked_fill(~score_mask.bool(), 0.0)
            topk_weights, topk_indices = torch.topk(masked_scores, k=self.top_k, dim=-1, sorted=False)
        else:
            raise ValueError(f"Unsupported top-k method for MoE gating: {self.topk_method}")

        if self.top_k > 1 and self.norm_topk_prob:
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
        else:
            topk_weights = topk_weights * self.routed_scaling_factor

        self.aux_loss = None
        if self.training and self.alpha > 0.0:
            topk_indices_for_aux_loss = topk_indices.view(batch_size, -1)
            if self.seq_aux:
                scores_for_sequence = scores.view(batch_size, sequence_length, -1)
                expert_counts = torch.zeros(
                    batch_size, self.n_routed_experts, device=hidden_states.device, dtype=scores.dtype
                )
                expert_counts.scatter_add_(
                    1,
                    topk_indices_for_aux_loss,
                    torch.ones(
                        batch_size,
                        sequence_length * self.top_k,
                        device=hidden_states.device,
                        dtype=scores.dtype,
                    ),
                ).div_(sequence_length * self.top_k / self.n_routed_experts)
                self.aux_loss = (expert_counts * scores_for_sequence.mean(dim=1)).sum(dim=1).mean() * self.alpha
            else:
                expert_mask = F.one_hot(topk_indices_for_aux_loss.view(-1), num_classes=self.n_routed_experts)
                expert_counts = expert_mask.float().mean(0)
                probabilities = scores.mean(0)
                self.aux_loss = (probabilities * expert_counts * self.n_routed_experts).sum() * self.alpha

        return topk_indices, topk_weights


class DeepseekV2MoE(DeepseekV3MoE):
    def moe(self, hidden_states, topk_indices, topk_weights):
        """Dispatches each token to its selected experts and combines the expert outputs."""
        if self.training:
            flat_topk_indices = topk_indices.view(-1)
            repeated_hidden_states = hidden_states.repeat_interleave(self.config.num_experts_per_tok, dim=0)
            output = torch.empty_like(repeated_hidden_states)
            for expert_idx, expert in enumerate(self.experts):
                mask = flat_topk_indices == expert_idx
                output[mask] = expert(repeated_hidden_states[mask])
            output = (output.view(*topk_weights.shape, -1) * topk_weights.unsqueeze(-1)).sum(dim=1)
            output = output.type(hidden_states.dtype)
        else:
            output = self.moe_infer(hidden_states, topk_indices, topk_weights)
        if self.gate.aux_loss is not None:
            output = AddAuxiliaryLoss.apply(output, self.gate.aux_loss)
        return output

    @torch.no_grad()
    def moe_infer(self, hidden_states, topk_indices, topk_weights):
        expert_counts = topk_indices.new_zeros((topk_indices.shape[0], len(self.experts)))
        expert_counts.scatter_(1, topk_indices, 1)
        tokens_per_expert = expert_counts.sum(dim=0)
        sorted_indices = topk_indices.view(-1).argsort()
        sorted_tokens = hidden_states[sorted_indices // topk_indices.shape[1]]

        outputs = []
        start_idx = 0
        for expert_idx, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + num_tokens
            if num_tokens == 0:
                continue
            outputs.append(self.experts[expert_idx](sorted_tokens[start_idx:end_idx]))
            start_idx = end_idx

        concatenated_outputs = torch.cat(outputs, dim=0) if outputs else sorted_tokens.new_empty(0)
        output = torch.empty_like(concatenated_outputs)
        output[sorted_indices] = concatenated_outputs
        return (
            output.view(*topk_indices.shape, -1)
            .type(topk_weights.dtype)
            .mul_(topk_weights.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(output.dtype)
        )


class DeepseekV2Attention(DeepseekV3Attention):
    pass


class DeepseekV2DecoderLayer(LlamaDecoderLayer, nn.Module):
    def __init__(self, config: DeepseekV2Config, layer_idx: int):
        nn.Module().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = DeepseekV2Attention(config=config, layer_idx=layer_idx)
        self.mlp = (
            DeepseekV2MoE(config)
            if (
                config.n_routed_experts is not None
                and layer_idx >= config.first_k_dense_replace
                and layer_idx % config.moe_layer_freq == 0
            )
            else DeepseekV2MLP(config)
        )
        self.input_layernorm = DeepseekV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class DeepseekV2PreTrainedModel(DeepseekV3PreTrainedModel):
    _supports_static_cache = False


class DeepseekV2Model(LlamaModel):
    pass


class DeepseekV2ForCausalLM(LlamaForCausalLM):
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring). Tokens with indices set to `-100` are ignored
            (masked), the loss is only computed for the tokens with labels in `[0, ..., config.vocab_size]`.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, DeepseekV2ForCausalLM

        >>> model = DeepseekV2ForCausalLM.from_pretrained("deepseek-ai/DeepSeek-V2")
        >>> tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V2")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True)[0]
        ```"""
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :]).float()

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = [
    "DeepseekV2PreTrainedModel",
    "DeepseekV2Model",
    "DeepseekV2ForCausalLM",
]
