# Copyright 2026 OpenBMB and the HuggingFace Inc. team. All rights reserved.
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

import math

import torch
from huggingface_hub.dataclasses import strict

from ...cache_utils import Cache, DynamicCache
from ...masking_utils import create_causal_mask
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_rope_utils import RopeParameters
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..deepseek_v3.modeling_deepseek_v3 import DeepseekV3Attention
from ..llama.configuration_llama import LlamaConfig
from ..llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaForSequenceClassification,
    LlamaMLP,
    LlamaModel,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    rotate_half,
)


@auto_docstring(checkpoint="openbmb/MiniCPM3-4B")
@strict
class MiniCPM3Config(LlamaConfig):
    r"""
    q_lora_rank (`int`, *optional*, defaults to 768):
        Rank of the query low-rank projection.
    kv_lora_rank (`int`, *optional*, defaults to 256):
        Rank of the compressed key-value representation.
    qk_nope_head_dim (`int`, *optional*, defaults to 64):
        Dimension of the non-rotary query and key heads.
    qk_rope_head_dim (`int`, *optional*, defaults to 32):
        Dimension of the rotary query and key heads.
    qk_head_dim (`int`, *optional*):
        Combined dimension of the non-rotary and rotary heads. This is derived from the two head dimensions.
    rope_interleave (`bool`, *optional*, defaults to `False`):
        Whether to use interleaved rotary pairs. MiniCPM3 rotates split halves instead.
    scale_emb (`float`, *optional*, defaults to 12):
        Scaling factor applied to the token embeddings.
    dim_model_base (`int`, *optional*, defaults to 256):
        Base hidden dimension used to scale the language-model logits.
    scale_depth (`float`, *optional*, defaults to 1.4):
        Scaling factor applied to each residual branch.

    Example:

    ```python
    >>> from transformers import MiniCPM3Config, MiniCPM3ForCausalLM
    >>> configuration = MiniCPM3Config()
    >>> model = MiniCPM3ForCausalLM(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "minicpm3"
    keys_to_ignore_at_inference = ["past_key_values"]

    base_model_tp_plan = {
        "layers.*.self_attn.q_b_proj": "colwise",
        "layers.*.self_attn.kv_a_proj_with_mqa": "mla_kv_a_proj",
        "layers.*.self_attn.kv_b_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }

    vocab_size: int = 73448
    hidden_size: int = 2560
    intermediate_size: int = 6400
    num_hidden_layers: int = 62
    num_attention_heads: int = 40
    num_key_value_heads: int | None = None
    hidden_act: str = "silu"
    max_position_embeddings: int = 32768
    initializer_range: float = 0.1
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    pad_token_id: int | None = None
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    tie_word_embeddings: bool = True
    rope_parameters: RopeParameters | dict | None = None
    attention_bias: bool = False
    attention_dropout: float | None = 0.0
    mlp_bias: bool = False
    qk_nope_head_dim: int = 64
    qk_rope_head_dim: int = 32
    qk_head_dim: int | None = None
    rope_interleave: bool = False
    pretraining_tp = AttributeError()
    q_lora_rank: int = 768
    kv_lora_rank: int = 256
    v_head_dim: int | None = None
    scale_emb: int | float = 12
    dim_model_base: int = 256
    scale_depth: float = 1.4

    def __post_init__(self, **kwargs):
        # The remote checkpoint stores derived dimensions whose values can be stale after resizing.
        self.head_dim = self.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = self.hidden_size // self.num_attention_heads
        if self.rope_parameters is None:
            self.rope_parameters = {
                "rope_type": "longrope",
                "rope_theta": 10000.0,
                "short_factor": [
                    1.0591234137867171,
                    1.1241891283591912,
                    1.2596935748670968,
                    1.5380380402321725,
                    2.093982484148734,
                    3.1446935121267696,
                    4.937952647693647,
                    7.524541999994549,
                    10.475458000005451,
                    13.062047352306353,
                    14.85530648787323,
                    15.906017515851266,
                    16.461961959767827,
                    16.740306425132907,
                    16.87581087164081,
                    16.940876586213285,
                ],
                "long_factor": [
                    1.0591234137867171,
                    1.1241891283591912,
                    1.2596935748670968,
                    1.5380380402321725,
                    2.093982484148734,
                    3.1446935121267696,
                    4.937952647693647,
                    7.524541999994549,
                    10.475458000005451,
                    13.062047352306353,
                    14.85530648787323,
                    15.906017515851266,
                    16.461961959767827,
                    16.740306425132907,
                    16.87581087164081,
                    16.940876586213285,
                ],
                "original_max_position_embeddings": 32768,
                "factor": 1.0,
            }
        super().__post_init__(**kwargs)
        if self.rope_parameters.get("rope_type") == "longrope":
            self.rope_parameters.pop("type", None)
            self.rope_parameters.setdefault(
                "factor",
                self.max_position_embeddings / self.rope_parameters["original_max_position_embeddings"],
            )


class MiniCPM3RMSNorm(LlamaRMSNorm):
    pass


class MiniCPM3RotaryEmbedding(LlamaRotaryEmbedding):
    pass


class MiniCPM3MLP(LlamaMLP):
    pass


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    orig_dtype = k.dtype
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_fp32 = q.to(dtype=torch.float32, device=q.device)
    k_fp32 = k.to(dtype=torch.float32, device=k.device)
    q_embed = (q_fp32 * cos) + (rotate_half(q_fp32) * sin)
    k_embed = (k_fp32 * cos) + (rotate_half(k_fp32) * sin)
    return q_embed.to(dtype=orig_dtype), k_embed.to(dtype=orig_dtype)


class MiniCPM3Attention(DeepseekV3Attention):
    pass


class MiniCPM3DecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: MiniCPM3Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = MiniCPM3Attention(config=config, layer_idx=layer_idx)
        self.mlp = MiniCPM3MLP(config)
        self.input_layernorm = MiniCPM3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = MiniCPM3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.scale_depth = config.scale_depth
        self.num_hidden_layers = config.num_hidden_layers

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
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
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states * (self.scale_depth / math.sqrt(self.num_hidden_layers))

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states * (self.scale_depth / math.sqrt(self.num_hidden_layers))
        return hidden_states


@auto_docstring
class MiniCPM3PreTrainedModel(LlamaPreTrainedModel):
    pass


@auto_docstring
class MiniCPM3Model(LlamaModel):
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
            inputs_embeds = self.embed_tokens(input_ids) * self.config.scale_emb

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


@auto_docstring
class MiniCPM3ForCausalLM(LlamaForCausalLM):
    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, inputs_embeds=None, **kwargs):
        model_inputs = super().prepare_inputs_for_generation(
            input_ids=input_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        # Continuation embeddings stand in for token IDs and therefore need the same embedding scaling.
        if (
            inputs_embeds is not None
            and past_key_values is not None
            and past_key_values.get_seq_length() > 0
            and model_inputs.get("inputs_embeds") is not None
        ):
            model_inputs["inputs_embeds"] = model_inputs["inputs_embeds"] * self.config.scale_emb
        return model_inputs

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
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, MiniCPM3ForCausalLM
        >>> tokenizer = AutoTokenizer.from_pretrained("openbmb/MiniCPM3-4B")
        >>> model = MiniCPM3ForCausalLM.from_pretrained("openbmb/MiniCPM3-4B")
        >>> inputs = tokenizer("MiniCPM3 is", return_tensors="pt")
        >>> output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        >>> tokenizer.decode(output[0], skip_special_tokens=True)
        ```
        """
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(
            hidden_states[:, slice_indices, :] / (self.config.hidden_size / self.config.dim_model_base)
        )
        logits = logits.float()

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


class MiniCPM3ForSequenceClassification(LlamaForSequenceClassification):
    pass


__all__ = [
    "MiniCPM3Config",
    "MiniCPM3PreTrainedModel",
    "MiniCPM3Model",
    "MiniCPM3ForCausalLM",
    "MiniCPM3ForSequenceClassification",
]
