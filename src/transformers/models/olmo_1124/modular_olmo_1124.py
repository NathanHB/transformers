# coding=utf-8
# Copyright 2024 Allen Institute for AI and The HuggingFace Inc. team. All rights reserved.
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
from typing import List, Optional, Tuple, Union

import torch

from ...cache_utils import Cache
from ...modeling_outputs import CausalLMOutputWithPast
from ..llama.modeling_llama import LlamaDecoderLayer, LlamaModel, LlamaPreTrainedModel
from ..olmo.modeling_olmo import OlmoForCausalLM
from ..olmoe.modeling_olmoe import (
    OlmoeAttention,
    OlmoeFlashAttention2,
    OlmoeMLP,
    OlmoeRMSNorm,
    OlmoeRotaryEmbedding,
    OlmoeSdpaAttention,
)
from .configuration_olmo_1124 import Olmo1124Config


class Olmo1124RMSNorm(OlmoeRMSNorm):
    pass


class Olmo1124RotaryEmbedding(OlmoeRotaryEmbedding):
    @torch.no_grad()
    def forward(self, x, position_ids):
        if "dynamic" in self.rope_type:
            self._dynamic_frequency_update(position_ids, device=x.device)

        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        cos = cos * self.attention_scaling
        sin = sin * self.attention_scaling
        return cos, sin


def rotate_half(x):
    """Rotate the two halves of each attention head."""
    batch_size, num_heads, seq_len, head_dim = x.size()
    x = x.view(batch_size, num_heads, seq_len, 2, head_dim // 2)
    x1, x2 = x.unbind(dim=-2)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Apply full-precision rotary embeddings and restore the input dtype afterwards."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    input_dtype = q.dtype
    q = q.float()
    k = k.float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(input_dtype), k_embed.to(input_dtype)


class Olmo1124MLP(OlmoeMLP):
    pass


class Olmo1124Attention(OlmoeAttention):
    pass


class Olmo1124FlashAttention2(OlmoeFlashAttention2):
    pass


class Olmo1124SdpaAttention(OlmoeSdpaAttention):
    pass


OLMO1124_ATTENTION_CLASSES = {
    "eager": Olmo1124Attention,
    "flash_attention_2": Olmo1124FlashAttention2,
    "sdpa": Olmo1124SdpaAttention,
}


class Olmo1124DecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: Olmo1124Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = OLMO1124_ATTENTION_CLASSES[config._attn_implementation](config=config, layer_idx=layer_idx)
        self.mlp = Olmo1124MLP(config)
        self.input_layernorm = Olmo1124RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Olmo1124RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:
        residual = hidden_states
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)
        return outputs


class Olmo1124PreTrainedModel(LlamaPreTrainedModel):
    pass


class Olmo1124Model(LlamaModel):
    def __init__(self, config: Olmo1124Config):
        super().__init__(config)
        self.layers = torch.nn.ModuleList(
            [Olmo1124DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Olmo1124RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Olmo1124RotaryEmbedding(config=config)
        self.post_init()


class Olmo1124ForCausalLM(OlmoForCausalLM):
    def __init__(self, config: Olmo1124Config):
        super().__init__(config)
        self.model = Olmo1124Model(config)
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
        logits_to_keep: int = 0,
        **loss_kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""Compute causal language-model logits, optionally only for the final positions.

        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the causal language-modeling loss. Values of `-100` are ignored.
            num_logits_to_keep (`int`, *optional*, defaults to `0`):
                Compute logits only for this many final positions. A value of `0` computes all positions.
            logits_to_keep (`int`, *optional*, defaults to `0`):
                Alias for `num_logits_to_keep`.

        Returns:
            [`~modeling_outputs.CausalLMOutputWithPast`] or a tuple containing logits and optional decoder outputs.
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        if logits_to_keep != 0:
            num_logits_to_keep = logits_to_keep

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            cache_position=cache_position,
        )
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, self.vocab_size, **loss_kwargs)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


__all__ = ["Olmo1124PreTrainedModel", "Olmo1124Model", "Olmo1124ForCausalLM"]
