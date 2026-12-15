# Copyright 2025 NXAI and The HuggingFace Team. All rights reserved.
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

from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from ...cache_utils import Cache, CacheLayerMixin
from ...configuration_utils import PretrainedConfig
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple
from ...utils.generic import check_model_inputs
from ..cohere.modeling_cohere import CohereLayerNorm
from ..gemma2.modeling_gemma2 import Gemma2ForCausalLM
from ..llama.modeling_llama import LlamaDecoderLayer, LlamaMLP, LlamaModel, LlamaPreTrainedModel, LlamaRMSNorm


class xLSTMConfig(PretrainedConfig):
    r"""
    Configuration for the xLSTM-7B architecture, such as [NX-AI/xLSTM-7b](https://huggingface.co/NX-AI/xLSTM-7b).

    Args:
        vocab_size (`int`, *optional*, defaults to 50304):
            Vocabulary size of the model.
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the embeddings and hidden states.
        intermediate_size (`int`, *optional*, defaults to 10944):
            Dimension of the feed-forward layers.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of mLSTM blocks.
        num_attention_heads (`int`, *optional*, defaults to 8):
            Number of heads in each mLSTM layer.
        qk_dim_factor (`float`, *optional*, defaults to 0.5):
            Factor used to compute the total query and key dimension from `hidden_size`.
        v_dim_factor (`float`, *optional*, defaults to 1.0):
            Factor used to compute the total value dimension from `hidden_size`.
        rms_norm_eps (`float`, *optional*, defaults to 1e-06):
            Epsilon used by the RMS normalization layers.
        eps (`float`, *optional*, defaults to 1e-06):
            Epsilon added to the mLSTM output denominator.
        gate_soft_cap (`float`, *optional*, defaults to 15.0):
            Soft cap applied to the input and forget gate preactivations.
        final_logit_softcapping (`float`, *optional*, defaults to 30.0):
            Soft cap applied to the language-modeling logits.
        hidden_act (`str`, *optional*, defaults to `"silu"`):
            Activation function in the feed-forward layers.
        mlp_bias (`bool`, *optional*, defaults to `False`):
            Whether the feed-forward projections use biases.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weight matrices.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return its recurrent states for incremental decoding.
        pad_token_id (`int`, *optional*, defaults to 1):
            Padding token id. The attention mask is accepted for API compatibility but is not used by the recurrence.
        bos_token_id (`int`, *optional*, defaults to 0):
            Beginning-of-sequence token id.
        eos_token_id (`int`, *optional*, defaults to 2):
            End-of-sequence token id.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie the input and output embeddings.

    ```python
    >>> from transformers import xLSTMConfig, xLSTMForCausalLM

    >>> config = xLSTMConfig(hidden_size=128, intermediate_size=256, num_hidden_layers=2, vocab_size=1000)
    >>> model = xLSTMForCausalLM(config)
    ```"""

    model_type = "xlstm"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 50304,
        hidden_size: int = 4096,
        intermediate_size: int = 10944,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 8,
        qk_dim_factor: float = 0.5,
        v_dim_factor: float = 1.0,
        rms_norm_eps: float = 1e-6,
        eps: float = 1e-6,
        gate_soft_cap: float = 15.0,
        final_logit_softcapping: float = 30.0,
        hidden_act: str = "silu",
        mlp_bias: bool = False,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        pad_token_id: int = 1,
        bos_token_id: int = 0,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        # The original release uses its training configuration schema. Read it without retaining unused kernel fields.
        hidden_size = kwargs.pop("embedding_dim", hidden_size)
        num_hidden_layers = kwargs.pop("num_blocks", num_hidden_layers)
        num_attention_heads = kwargs.pop("num_heads", num_attention_heads)
        rms_norm_eps = kwargs.pop("norm_eps", rms_norm_eps)
        final_logit_softcapping = kwargs.pop("output_logit_soft_cap", final_logit_softcapping)
        if "ffn_proj_factor" in kwargs:
            ffn_proj_factor = kwargs.pop("ffn_proj_factor")
            ffn_multiple = kwargs.pop("ffn_round_up_to_multiple_of", 64)
            intermediate_size = int(
                ((hidden_size * ffn_proj_factor + ffn_multiple - 1) // ffn_multiple) * ffn_multiple
            )
        for original_field in (
            "add_embedding_dropout",
            "add_forward_backend_padding",
            "add_out_norm",
            "add_post_blocks_norm",
            "add_post_norm",
            "add_qk_norm",
            "autocast_kernel_dtype",
            "cell_norm_eps",
            "chunk_size",
            "chunkwise_kernel",
            "force_bos_token_insert",
            "head_dim",
            "igate_bias_init_range",
            "inference_state_dtype",
            "mlstm_round_up_to_multiple_of",
            "mode",
            "norm_reduction_force_float32",
            "return_last_states",
            "sequence_kernel",
            "step_kernel",
            "use_bias",
            "weight_mode",
        ):
            kwargs.pop(original_field, None)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.qk_dim_factor = qk_dim_factor
        self.v_dim_factor = v_dim_factor
        self.rms_norm_eps = rms_norm_eps
        self.eps = eps
        self.gate_soft_cap = gate_soft_cap
        self.final_logit_softcapping = final_logit_softcapping
        self.hidden_act = hidden_act
        self.mlp_bias = mlp_bias
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class xLSTMCacheLayer(CacheLayerMixin):
    """Recurrent state for one mLSTM layer."""

    def __init__(self, config: xLSTMConfig, batch_size: int, device=None, dtype=torch.float32):
        self.max_batch_size = batch_size
        self.seen_tokens = 0
        qk_dim = int(config.hidden_size * config.qk_dim_factor)
        v_dim = int(config.hidden_size * config.v_dim_factor)
        self.cell_state = torch.zeros(
            batch_size,
            config.num_attention_heads,
            qk_dim // config.num_attention_heads,
            v_dim // config.num_attention_heads,
            device=device,
            dtype=dtype,
        )
        self.normalizer_state = torch.zeros(
            batch_size, config.num_attention_heads, qk_dim // config.num_attention_heads, device=device, dtype=dtype
        )
        self.max_state = torch.zeros(batch_size, config.num_attention_heads, 1, device=device, dtype=dtype)
        self.keys = self.cell_state
        self.values = self.normalizer_state

    def update(self, cell_state, normalizer_state, cache_kwargs=None):
        self.cell_state = cell_state
        self.normalizer_state = normalizer_state
        self.max_state = cache_kwargs["max_state"]
        self.keys = self.cell_state
        self.values = self.normalizer_state
        self.seen_tokens += cache_kwargs["sequence_length"]
        return self.cell_state, self.normalizer_state

    def get_seq_length(self, cache_position=None) -> int:
        return self.seen_tokens

    def get_max_cache_shape(self) -> int:
        return -1

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        return self.seen_tokens + cache_position.shape[0], 0

    def reset(self) -> None:
        self.cell_state.zero_()
        self.normalizer_state.zero_()
        self.max_state.zero_()
        self.seen_tokens = 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        self.cell_state = self.cell_state.index_select(0, beam_idx.to(self.cell_state.device))
        self.normalizer_state = self.normalizer_state.index_select(0, beam_idx.to(self.normalizer_state.device))
        self.max_state = self.max_state.index_select(0, beam_idx.to(self.max_state.device))
        self.keys = self.cell_state
        self.values = self.normalizer_state

    def batch_repeat_interleave(self, repeats: int) -> None:
        self.cell_state = self.cell_state.repeat_interleave(repeats, dim=0)
        self.normalizer_state = self.normalizer_state.repeat_interleave(repeats, dim=0)
        self.max_state = self.max_state.repeat_interleave(repeats, dim=0)
        self.keys = self.cell_state
        self.values = self.normalizer_state

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        self.cell_state = self.cell_state[indices]
        self.normalizer_state = self.normalizer_state[indices]
        self.max_state = self.max_state[indices]
        self.keys = self.cell_state
        self.values = self.normalizer_state


class xLSTMCache(Cache):
    """Cache holding the matrix cell, normalizer, and stabilization states of every mLSTM layer."""

    def __init__(
        self,
        config: xLSTMConfig,
        max_batch_size: int,
        dtype: torch.dtype = torch.float32,
        device: Union[torch.device, str, None] = None,
    ):
        self.layers = [
            xLSTMCacheLayer(config, max_batch_size, device=device, dtype=dtype)
            for _ in range(config.num_hidden_layers)
        ]
        self.layer_classes = xLSTMCacheLayer
        self.cache_processor = None


class xLSTMRMSNorm(LlamaRMSNorm):
    pass


class xLSTMMultiHeadLayerNorm(CohereLayerNorm):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        centered_states = hidden_states - hidden_states.mean(dim=-1, keepdim=True)
        hidden_states = centered_states * torch.rsqrt(
            hidden_states.var(dim=-1, keepdim=True, unbiased=False) + self.variance_epsilon
        )
        hidden_states = hidden_states.to(input_dtype)
        return hidden_states.reshape(*hidden_states.shape[:-2], -1) * self.weight


class xLSTMMLP(LlamaMLP):
    pass


class xLSTMAttention(nn.Module):
    def __init__(self, config: xLSTMConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_heads = config.num_attention_heads
        self.qk_dim = int(config.hidden_size * config.qk_dim_factor)
        self.v_dim = int(config.hidden_size * config.v_dim_factor)
        self.qk_head_dim = self.qk_dim // self.num_heads
        self.v_head_dim = self.v_dim // self.num_heads
        self.scaling = self.qk_head_dim**-0.5
        self.gate_soft_cap = config.gate_soft_cap
        self.eps = config.eps

        self.q_proj = nn.Linear(config.hidden_size, self.qk_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.qk_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.v_dim, bias=False)
        self.ogate_preact = nn.Linear(config.hidden_size, self.v_dim, bias=False)
        self.igate_preact = nn.Linear(config.hidden_size, self.num_heads, bias=True)
        self.fgate_preact = nn.Linear(config.hidden_size, self.num_heads, bias=True)
        self.multihead_norm = xLSTMMultiHeadLayerNorm(self.v_dim, config.rms_norm_eps)
        self.out_proj = nn.Linear(self.v_dim, config.hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_value: Optional[xLSTMCache] = None,
        **kwargs,
    ) -> torch.Tensor:
        use_cache = kwargs.get("use_cache", False)
        batch_size, sequence_length, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch_size, sequence_length, self.num_heads, self.qk_head_dim)
        key = self.k_proj(hidden_states).view(batch_size, sequence_length, self.num_heads, self.qk_head_dim)
        value = self.v_proj(hidden_states).view(batch_size, sequence_length, self.num_heads, self.v_head_dim)
        query, key, value = (tensor.transpose(1, 2) for tensor in (query, key, value))
        output_gate = self.ogate_preact(hidden_states)
        input_gate = self.gate_soft_cap * torch.tanh(self.igate_preact(hidden_states) / self.gate_soft_cap)
        forget_gate = self.gate_soft_cap * torch.tanh(self.fgate_preact(hidden_states) / self.gate_soft_cap)
        input_gate = input_gate.transpose(1, 2)
        forget_gate = forget_gate.transpose(1, 2)

        if past_key_value is not None:
            cache_layer = past_key_value.layers[self.layer_idx]
            cell_state = cache_layer.cell_state
            normalizer_state = cache_layer.normalizer_state
            max_state = cache_layer.max_state
        else:
            cell_state = hidden_states.new_zeros(
                batch_size, self.num_heads, self.qk_head_dim, self.v_head_dim, dtype=torch.float32
            )
            normalizer_state = hidden_states.new_zeros(
                batch_size, self.num_heads, self.qk_head_dim, dtype=torch.float32
            )
            max_state = hidden_states.new_zeros(batch_size, self.num_heads, 1, dtype=torch.float32)

        outputs = []
        for step in range(sequence_length):
            query_step = query[:, :, step]
            key_step = key[:, :, step]
            value_step = value[:, :, step]
            input_step = input_gate[:, :, step, None]
            forget_step = F.logsigmoid(forget_gate[:, :, step, None])

            new_max_state = torch.maximum(forget_step + max_state, input_step)
            forget_activation = torch.exp(forget_step + max_state - new_max_state)
            input_activation = torch.exp(input_step - new_max_state)

            cell_state = forget_activation.unsqueeze(-1) * cell_state + input_activation.unsqueeze(-1) * (
                key_step.unsqueeze(-1) @ value_step.unsqueeze(-2)
            )
            normalizer_state = forget_activation * normalizer_state + input_activation * key_step

            query_step = query_step * self.scaling
            numerator = (query_step.unsqueeze(-2) @ cell_state.to(query_step.dtype)).squeeze(-2).float()
            denominator = (query_step.unsqueeze(-2) @ normalizer_state.unsqueeze(-1).to(query_step.dtype)).squeeze(-2)
            denominator = torch.maximum(denominator.abs(), torch.exp(-new_max_state)) + self.eps
            outputs.append((numerator / denominator).to(query_step.dtype))
            max_state = new_max_state

        hidden_states = torch.stack(outputs, dim=2).transpose(1, 2)
        hidden_states = self.multihead_norm(hidden_states)
        hidden_states = torch.sigmoid(output_gate) * hidden_states
        hidden_states = self.out_proj(hidden_states)

        if use_cache and past_key_value is not None:
            past_key_value.layers[self.layer_idx].update(
                cell_state,
                normalizer_state,
                {"max_state": max_state, "sequence_length": sequence_length},
            )
        return hidden_states, None


class xLSTMDecoderLayer(LlamaDecoderLayer):
    pass


@auto_docstring
class xLSTMPreTrainedModel(LlamaPreTrainedModel):
    config: xLSTMConfig
    _is_stateful = True
    _supports_flash_attn = False
    _supports_sdpa = False
    _supports_flex_attn = False
    _supports_attention_backend = False
    _can_compile_fullgraph = False
    _can_record_outputs = {"hidden_states": xLSTMDecoderLayer}


@auto_docstring
class xLSTMModel(LlamaModel):
    def __init__(self, config: xLSTMConfig):
        super().__init__(config)
        del self.rotary_emb

    @check_model_inputs
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[xLSTMCache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if self.training:
            use_cache = False
        if use_cache and past_key_values is None:
            past_key_values = xLSTMCache(
                config=self.config,
                max_batch_size=inputs_embeds.shape[0],
                dtype=torch.float32,
                device=inputs_embeds.device,
            )
        if not use_cache:
            past_key_values = None
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        hidden_states = inputs_embeds
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                past_key_value=past_key_values,
                cache_position=cache_position,
                use_cache=use_cache,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=past_key_values)


class xLSTMForCausalLM(Gemma2ForCausalLM):
    base_model_prefix = ""

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[xLSTMCache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        """Computes causal language-modeling logits with the xLSTM output soft cap."""
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            cache_position=cache_position,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        logits = self.config.final_logit_softcapping * torch.tanh(logits / self.config.final_logit_softcapping)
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

    @staticmethod
    def _fix_state_dict_key_on_load(name) -> tuple[str, bool]:
        replacements = (
            ("embedding.", "model.embed_tokens."),
            ("backbone.embeddings.", "model.embed_tokens."),
            ("backbone.out_norm.", "model.norm."),
            ("backbone.blocks.", "model.layers."),
            (".norm_mlstm.", ".input_layernorm."),
            (".norm_ffn.", ".post_attention_layernorm."),
            (".mlstm_layer.", ".self_attn."),
            (".ffn.proj_up_gate.", ".mlp.gate_proj."),
            (".ffn.proj_up.", ".mlp.up_proj."),
            (".ffn.proj_down.", ".mlp.down_proj."),
            (".self_attn.q.", ".self_attn.q_proj."),
            (".self_attn.k.", ".self_attn.k_proj."),
            (".self_attn.v.", ".self_attn.v_proj."),
        )
        converted_name = name
        for old, new in replacements:
            converted_name = converted_name.replace(old, new)
        return converted_name, converted_name != name


__all__ = ["xLSTMConfig", "xLSTMCache", "xLSTMForCausalLM", "xLSTMModel", "xLSTMPreTrainedModel"]
