# coding=utf-8
# Copyright 2024 THUDM and The HuggingFace Inc. team. All rights reserved.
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
from torch import nn

from ...cache_utils import Cache
from ...generation import GenerationMixin
from ...modeling_outputs import CausalLMOutputWithPast
from ..gemma.configuration_gemma import GemmaConfig
from ..gemma.modeling_gemma import GemmaRotaryEmbedding
from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaFlashAttention2,
    LlamaForCausalLM,
    LlamaModel,
    LlamaRMSNorm,
    LlamaSdpaAttention,
)


class GlmConfig(GemmaConfig):
    r"""
    This is the configuration class to store the configuration of a [`GlmModel`]. Instantiating a configuration with
    the defaults yields the configuration of [THUDM/glm-4-9b-chat](https://huggingface.co/THUDM/glm-4-9b-chat).

    Args:
        vocab_size (`int`, *optional*, defaults to 151552):
            Vocabulary size of the GLM model.
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 13696):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 40):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*, defaults to 2):
            Number of key and value heads used for grouped-query attention.
        head_dim (`int`, *optional*, defaults to 128):
            Dimension of each attention head.
        hidden_act (`str`, *optional*, defaults to `"silu"`):
            Activation function used by the SwiGLU feed-forward layers.
        max_position_embeddings (`int`, *optional*, defaults to 131072):
            Maximum sequence length supported by the model.
        rms_norm_eps (`float`, *optional*, defaults to 1.5625e-07):
            Epsilon used by the RMS normalization layers.
        rope_theta (`float`, *optional*, defaults to 5000000.0):
            Base period of the rotary position embeddings.
        partial_rotary_factor (`float`, *optional*, defaults to 0.5):
            Fraction of each attention head dimension to which rotary embeddings are applied.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout ratio for the attention probabilities.
        attention_bias (`bool`, *optional*, defaults to `True`):
            Whether to use biases in the query, key, and value projections. The output projection is always bias-free.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weight matrices.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return key/value states for incremental decoding.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie the input and output embeddings.
        pad_token_id (`int`, *optional*, defaults to 151329):
            Padding token id.
        bos_token_id (`int`, *optional*):
            Beginning-of-sequence token id.
        eos_token_id (`int` or `List[int]`, *optional*, defaults to `[151329, 151336, 151338]`):
            End-of-sequence token ids.
    """

    model_type = "glm"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=151552,
        hidden_size=4096,
        intermediate_size=13696,
        num_hidden_layers=40,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=131072,
        rms_norm_eps=1.5625e-07,
        rope_theta=5000000.0,
        partial_rotary_factor=0.5,
        attention_dropout=0.0,
        attention_bias=True,
        initializer_range=0.02,
        use_cache=True,
        tie_word_embeddings=False,
        pad_token_id=151329,
        bos_token_id=None,
        eos_token_id=[151329, 151336, 151338],
        **kwargs,
    ):
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            hidden_act=hidden_act,
            hidden_activation=None,
            max_position_embeddings=max_position_embeddings,
            initializer_range=initializer_range,
            rms_norm_eps=rms_norm_eps,
            use_cache=use_cache,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            rope_theta=rope_theta,
            attention_bias=attention_bias,
            attention_dropout=attention_dropout,
            **kwargs,
        )
        self.partial_rotary_factor = partial_rotary_factor
        self.pretraining_tp = 1
        self.mlp_bias = False
        del self.hidden_activation


class GlmRMSNorm(LlamaRMSNorm):
    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


class GlmRotaryEmbedding(GemmaRotaryEmbedding):
    pass


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Apply interleaved rotary embeddings to the leading dimensions of queries and keys."""
    rotary_dim = cos.shape[-1]
    cos = cos[..., : rotary_dim // 2].unsqueeze(unsqueeze_dim)
    sin = sin[..., : rotary_dim // 2].unsqueeze(unsqueeze_dim)

    def rotate(x):
        x, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
        x = x.reshape(*x.shape[:-1], rotary_dim // 2, 2)
        x = torch.stack(
            (
                x[..., 0] * cos - x[..., 1] * sin,
                x[..., 1] * cos + x[..., 0] * sin,
            ),
            dim=-1,
        ).flatten(-2)
        return torch.cat((x, x_pass), dim=-1)

    return rotate(q), rotate(k)


class GlmAttention(LlamaAttention):
    def __init__(self, config: GlmConfig, layer_idx: Optional[int] = None):
        super().__init__(config, layer_idx)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.rotary_emb = GlmRotaryEmbedding(
            int(self.head_dim * config.partial_rotary_factor),
            max_position_embeddings=self.max_position_embeddings,
            base=self.rope_theta,
        )


class GlmSdpaAttention(LlamaSdpaAttention, GlmAttention):
    pass


class GlmFlashAttention2(LlamaFlashAttention2, GlmAttention):
    pass


GLM_ATTENTION_CLASSES = {
    "eager": GlmAttention,
    "sdpa": GlmSdpaAttention,
    "flash_attention_2": GlmFlashAttention2,
}


class GlmDecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: GlmConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = GLM_ATTENTION_CLASSES[config._attn_implementation](config=config, layer_idx=layer_idx)
        self.self_attn.rotary_emb = None
        self.input_layernorm = GlmRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GlmRMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class GlmModel(LlamaModel):
    def __init__(self, config: GlmConfig):
        super().__init__(config)
        self.layers = nn.ModuleList(
            [GlmDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = GlmRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = GlmRotaryEmbedding(
            int(config.head_dim * config.partial_rotary_factor),
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )
        self.post_init()


class GlmForCausalLM(LlamaForCausalLM):
    def __init__(self, config: GlmConfig):
        super().__init__(config)
        self.model = GlmModel(config)
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Union[Cache, List[torch.FloatTensor]]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
        logits_to_keep: Optional[int] = None,
        **loss_kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the causal language modeling loss. Indices should be in `[0, config.vocab_size]`
                or -100. Tokens with indices set to -100 are ignored.
            num_logits_to_keep (`int`, *optional*):
                Calculate logits for the last `num_logits_to_keep` tokens. If `0`, calculate logits for all tokens.
            logits_to_keep (`int`, *optional*):
                Alias for `num_logits_to_keep`.

        Returns:
        """
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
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
        if logits_to_keep is not None:
            num_logits_to_keep = logits_to_keep
        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **loss_kwargs)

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

    def prepare_inputs_for_generation(self, input_ids, position_ids=None, **kwargs):
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        return GenerationMixin.prepare_inputs_for_generation(self, input_ids, position_ids=position_ids, **kwargs)


__all__ = ["GlmConfig", "GlmModel", "GlmForCausalLM"]
