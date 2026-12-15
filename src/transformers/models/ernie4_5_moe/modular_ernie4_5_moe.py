# coding=utf-8
# Copyright 2025 Baidu, Inc. and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch ERNIE 4.5 MoE model."""

from dataclasses import dataclass
from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from ...cache_utils import Cache, DynamicCache
from ...masking_utils import create_causal_mask
from ...modeling_outputs import MoeCausalLMOutputWithPast, MoeModelOutputWithPast
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, logging
from ...utils.generic import OutputRecorder
from ..deepseek_v2.modeling_deepseek_v2 import DeepseekV2MLP
from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)
from .configuration_ernie4_5_moe import Ernie4_5_MoEConfig


logger = logging.get_logger(__name__)

_CHECKPOINT_FOR_DOC = "baidu/ERNIE-4.5-21B-A3B-PT"


@dataclass
class Ernie4_5_MoEModelOutputWithPast(MoeModelOutputWithPast):
    """Base model output with past key values, router logits, and multi-token prediction states.

    Args:
        mtp_outputs (`list[torch.FloatTensor]`, *optional*):
            Normalized hidden states produced by the multi-token prediction blocks during training.
    """

    mtp_outputs: Optional[list[torch.FloatTensor]] = None


class Ernie4_5_MoERMSNorm(LlamaRMSNorm):
    pass


class Ernie4_5_MoEMLP(DeepseekV2MLP):
    def __init__(self, config, hidden_size=None, intermediate_size=None):
        super().__init__(config, hidden_size, intermediate_size)
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.use_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.use_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.use_bias)


def rotate_half(x):
    """Rotate interleaved pairs of hidden dimensions."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).reshape(x.shape)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Apply ERNIE's interleaved rotary embeddings in float32."""
    orig_dtype = q.dtype
    sin_pos = torch.stack([sin, sin], dim=-1).reshape(*sin.shape[:-1], -1).unsqueeze(unsqueeze_dim)
    cos_pos = torch.stack([cos, cos], dim=-1).reshape(*cos.shape[:-1], -1).unsqueeze(unsqueeze_dim)
    q_embed = (q.float() * cos_pos) + (rotate_half(q).float() * sin_pos)
    k_embed = (k.float() * cos_pos) + (rotate_half(k).float() * sin_pos)
    return q_embed.to(orig_dtype), k_embed.to(orig_dtype)


class Ernie4_5_MoERotaryEmbedding(LlamaRotaryEmbedding):
    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, None, :].float().to(x.device)
        position_ids_expanded = position_ids[..., None].float()
        freqs = inv_freq_expanded * position_ids_expanded
        cos = torch.cos(freqs) * self.attention_scaling
        sin = torch.sin(freqs) * self.attention_scaling
        return cos, sin


class Ernie4_5_MoEAttention(LlamaAttention):
    def __init__(self, config: Ernie4_5_MoEConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.attention_dropout = config.attention_probs_dropout_prob
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.use_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.use_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.use_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.use_bias)


class Ernie4_5_MoEMoeStatics(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(1, config.moe_num_experts, dtype=torch.float32), requires_grad=False
        )

    def forward(self, routing_probs):
        return routing_probs + self.e_score_correction_bias


class Ernie4_5_MoEMoE(nn.Module):
    """Full-capacity MoE routing with optional correction-biased expert selection."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.moe_num_experts, bias=False, dtype=torch.float32)
        self.experts = nn.ModuleList(
            [
                Ernie4_5_MoEMLP(config, intermediate_size=config.moe_intermediate_size)
                for _ in range(config.moe_num_experts)
            ]
        )
        self.shared_experts = (
            Ernie4_5_MoEMLP(config, intermediate_size=config.moe_intermediate_size * config.moe_num_shared_experts)
            if config.moe_num_shared_experts > 0
            else None
        )
        self.moe_statics = Ernie4_5_MoEMoeStatics(config) if config.moe_use_aux_free else None

    def moe(self, hidden_states, topk_indices, topk_weights):
        expert_outputs = hidden_states.new_zeros((*topk_indices.shape, hidden_states.shape[-1]))
        expert_mask = F.one_hot(topk_indices, num_classes=len(self.experts)).permute(2, 0, 1)
        for expert_idx, expert in enumerate(self.experts):
            token_indices, weight_indices = torch.where(expert_mask[expert_idx])
            if token_indices.numel() > 0:
                expert_outputs[token_indices, weight_indices] = expert(hidden_states[token_indices])
        return torch.matmul(topk_weights.unsqueeze(1), expert_outputs).squeeze(1)

    def forward(self, hidden_states):
        orig_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, orig_shape[-1])
        router_logits = self.gate(hidden_states.float())
        if self.config.moe_gate_act == "softmax":
            routing_probs = F.softmax(router_logits, dim=-1)
        else:
            routing_probs = F.sigmoid(router_logits)

        if self.moe_statics is not None:
            _, selected_experts = torch.topk(self.moe_statics(routing_probs), self.config.moe_k, dim=-1)
            routing_weights = torch.gather(routing_probs, dim=-1, index=selected_experts)
        else:
            routing_weights, selected_experts = torch.topk(routing_probs, self.config.moe_k, dim=-1)

        routing_weights = routing_weights / torch.clamp(routing_weights.sum(dim=-1, keepdim=True), min=1e-12)
        routing_weights = routing_weights.to(hidden_states.dtype)
        residuals = hidden_states
        hidden_states = self.moe(hidden_states, selected_experts, routing_weights)
        if self.shared_experts is not None:
            hidden_states = hidden_states + self.shared_experts(residuals)
        return hidden_states.reshape(orig_shape), router_logits


class Ernie4_5_MoEDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: Ernie4_5_MoEConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.config = config
        self.self_attn = Ernie4_5_MoEAttention(config, layer_idx)
        if (
            config.use_moe
            and (layer_idx + 1) % config.moe_layer_interval == 0
            and config.moe_layer_start_index <= layer_idx <= config.moe_layer_end_index
        ):
            self.mlp = Ernie4_5_MoEMoE(config)
        else:
            self.mlp = Ernie4_5_MoEMLP(config)
        self.input_layernorm = Ernie4_5_MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Ernie4_5_MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.FloatTensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = F.dropout(hidden_states, p=self.config.hidden_dropout_prob, training=self.training) + residual

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        hidden_states = F.dropout(hidden_states, p=self.config.hidden_dropout_prob, training=self.training) + residual
        return hidden_states


class Ernie4_5_MoEPreTrainedModel(LlamaPreTrainedModel):
    config: Ernie4_5_MoEConfig
    _supports_static_cache = False
    _can_record_outputs = {
        "router_logits": OutputRecorder(Ernie4_5_MoEMoE, index=1),
        "hidden_states": Ernie4_5_MoEDecoderLayer,
        "attentions": Ernie4_5_MoEAttention,
    }

    def post_init(self):
        self._keep_in_fp32_modules_strict = []
        if any(isinstance(module, Ernie4_5_MoEMoE) for module in self.modules()):
            self._keep_in_fp32_modules_strict.append("gate")
        if any(isinstance(module, Ernie4_5_MoEMoeStatics) for module in self.modules()):
            self._keep_in_fp32_modules_strict.append("moe_statics")
        PreTrainedModel.post_init(self)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Ernie4_5_MoEMoeStatics):
            module.e_score_correction_bias.data.zero_()


class Ernie4_5_MoEModel(LlamaModel):
    def __init__(self, config: Ernie4_5_MoEConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Ernie4_5_MoEDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Ernie4_5_MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Ernie4_5_MoERotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        if config.num_nextn_predict_layers > 0:
            self.mtp_block = nn.ModuleList(
                [Ernie4_5_MoEDecoderLayer(config, layer_idx) for layer_idx in range(config.num_nextn_predict_layers)]
            )
            self.mtp_emb_norm = nn.ModuleList(
                [
                    Ernie4_5_MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                    for _ in range(config.num_nextn_predict_layers)
                ]
            )
            self.mtp_hidden_norm = nn.ModuleList(
                [
                    Ernie4_5_MoERMSNorm(config.hidden_size, eps=config.rms_norm_eps)
                    for _ in range(config.num_nextn_predict_layers)
                ]
            )
            self.mtp_linear_proj = nn.ModuleList(
                [
                    nn.Linear(config.hidden_size * 2, config.hidden_size, bias=config.use_bias)
                    for _ in range(config.num_nextn_predict_layers)
                ]
            )
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> Ernie4_5_MoEModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        inputs_embeds = inputs_embeds.to(self.embed_tokens.weight.dtype)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        num_mtp_layers = self.config.num_nextn_predict_layers if self.training else 0
        if num_mtp_layers > 0:
            position_ids = position_ids[:, :-num_mtp_layers]
            cache_position = cache_position[:-num_mtp_layers]
            inputs_embeds_extra = inputs_embeds[:, -num_mtp_layers:]
            inputs_embeds = inputs_embeds[:, :-num_mtp_layers]
            inputs_embeds_ori = inputs_embeds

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
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        mtp_outputs = []
        if num_mtp_layers > 0:
            mtp_outputs.append(hidden_states)
            for depth in range(num_mtp_layers):
                inputs_embeds_cur_depth = torch.cat(
                    [inputs_embeds_ori[:, depth + 1 :], inputs_embeds_extra[:, : depth + 1]], dim=1
                )
                inputs_embeds_cur_depth = self.mtp_linear_proj[depth](
                    torch.cat(
                        [
                            self.mtp_emb_norm[depth](inputs_embeds_cur_depth),
                            self.mtp_hidden_norm[depth](hidden_states),
                        ],
                        dim=-1,
                    )
                )
                hidden_states = self.mtp_block[depth](
                    inputs_embeds_cur_depth,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    use_cache=use_cache,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )
                mtp_outputs.append(hidden_states)
            mtp_outputs = [self.norm(mtp_hidden_states) for mtp_hidden_states in mtp_outputs]
            hidden_states, mtp_outputs = mtp_outputs[0], mtp_outputs[1:]
        else:
            hidden_states = self.norm(hidden_states)

        return Ernie4_5_MoEModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            mtp_outputs=mtp_outputs,
        )


class Ernie4_5_MoEForCausalLM(LlamaForCausalLM):
    def __init__(self, config):
        super().__init__(config)
        self.model = Ernie4_5_MoEModel(config)
        self.vocab_size = config.vocab_size
        self.tie_word_embeddings = config.tie_word_embeddings
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=config.weight_share_add_bias and config.use_bias
        )
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_router_logits: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeCausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100 (see `input_ids` docstring).

        Example:

        ```python
        >>> import torch
        >>> from transformers import Ernie4_5_MoEForCausalLM

        >>> model = Ernie4_5_MoEForCausalLM.from_pretrained("baidu/ERNIE-4.5-21B-A3B-PT")
        >>> input_ids = torch.tensor([[1, 306, 4658, 278]])
        >>> generate_ids = model.generate(input_ids, max_new_tokens=30, do_sample=False)
        ```"""
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_router_logits=output_router_logits,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices])

        loss = None
        if labels is not None:
            num_mtp_layers = self.config.num_nextn_predict_layers if self.training else 0
            main_labels = labels[:, : logits.shape[1]] if num_mtp_layers > 0 else labels
            loss = self.loss_function(logits=logits, labels=main_labels, vocab_size=self.config.vocab_size, **kwargs)
            if num_mtp_layers > 0:
                mtp_losses = []
                for depth, mtp_hidden_states in enumerate(outputs.mtp_outputs):
                    mtp_logits = self.lm_head(mtp_hidden_states)
                    mtp_labels = labels[:, depth + 1 : depth + 1 + mtp_logits.shape[1]]
                    mtp_losses.append(
                        self.loss_function(
                            logits=mtp_logits, labels=mtp_labels, vocab_size=self.config.vocab_size, **kwargs
                        )
                    )
                mtp_loss = self.config.multi_token_pred_lambda * sum(mtp_losses) / len(mtp_losses)
                loss = loss + mtp_loss - mtp_loss.detach()

        return MoeCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )


__all__ = [
    "Ernie4_5_MoEForCausalLM",
    "Ernie4_5_MoEModel",
    "Ernie4_5_MoEPreTrainedModel",
]
