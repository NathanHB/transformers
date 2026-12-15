# coding=utf-8
# Copyright 2025 The Tencent Hunyuan Team and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch HunYuan MoE V1 model."""

import math
from typing import Callable, Optional, Union

import torch
import torch.nn.functional as F
from torch import nn

from ...cache_utils import Cache
from ...configuration_utils import PretrainedConfig
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import CausalLMOutputWithPast
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.deprecation import deprecate_kwarg
from ..llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeMLP


logger = logging.get_logger(__name__)


class HunYuanMoEV1Config(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`HunYuanMoEV1Model`]. It is used to instantiate a
    HunYuan-A13B model according to the specified arguments, defining the model architecture. Instantiating a
    configuration with the defaults will yield a similar configuration to that of
    [tencent/Hunyuan-A13B-Instruct](https://huggingface.co/tencent/Hunyuan-A13B-Instruct).

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 128167):
            Vocabulary size of the model.
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 3072):
            Dimension of each routed expert and of one shared expert.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            Number of key/value heads for grouped-query attention.
        head_dim (`int`, *optional*, defaults to 128):
            Dimension of each attention head.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the experts.
        max_position_embeddings (`int`, *optional*, defaults to 32768):
            Maximum sequence length that this model might ever be used with.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            Epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return key/value states for incremental decoding.
        pad_token_id (`int`, *optional*, defaults to 127961):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 1):
            Beginning-of-sequence token id.
        eos_token_id (`int`, *optional*, defaults to 127960):
            End-of-sequence token id.
        rope_theta (`float`, *optional*, defaults to 10000.0):
            Base period of the rotary position embeddings.
        rope_scaling (`dict`, *optional*, defaults to `{'type': 'dynamic', 'factor': 1.0, 'alpha': 1000.0}`):
            RoPE scaling configuration. HunYuan-A13B uses static alpha scaling.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use biases in the attention projections.
        attention_dropout (`float`, *optional*, defaults to 0.1):
            Dropout ratio for attention probabilities.
        num_experts (`int`, *optional*, defaults to 64):
            Number of routed experts in each MoE layer.
        num_shared_expert (`int` or `list[int]`, *optional*, defaults to 1):
            Number of shared experts. The released checkpoint uses one in every layer.
        moe_topk (`int` or `list[int]`, *optional*, defaults to 8):
            Number of routed experts selected per token.

    ```python
    >>> from transformers import HunYuanMoEV1Config, HunYuanMoEV1Model

    >>> configuration = HunYuanMoEV1Config()
    >>> model = HunYuanMoEV1Model(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "hunyuan_v1_moe"
    keys_to_ignore_at_inference = ["past_key_values"]

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.experts.*.gate_proj": "colwise",
        "layers.*.mlp.experts.*.up_proj": "colwise",
        "layers.*.mlp.experts.*.down_proj": "rowwise",
        "layers.*.mlp.shared_mlp.gate_proj": "colwise",
        "layers.*.mlp.shared_mlp.up_proj": "colwise",
        "layers.*.mlp.shared_mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size=128167,
        hidden_size=4096,
        intermediate_size=3072,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=32768,
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        use_cache=True,
        pad_token_id=127961,
        bos_token_id=1,
        eos_token_id=127960,
        rope_theta=10000.0,
        rope_scaling={"type": "dynamic", "factor": 1.0, "alpha": 1000.0},
        attention_bias=False,
        attention_dropout=0.1,
        num_experts=64,
        num_shared_expert=1,
        moe_topk=8,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.num_experts = num_experts
        self.num_shared_expert = num_shared_expert
        self.moe_topk = moe_topk

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )


class HunYuanMoEV1RMSNorm(LlamaRMSNorm):
    pass


class HunYuanMoEV1MLP(Qwen3MoeMLP):
    pass


class HunYuanMoEV1RotaryEmbedding(LlamaRotaryEmbedding):
    def __init__(self, config: HunYuanMoEV1Config, device=None):
        super().__init__(config, device)
        scaling = config.rope_scaling or {}
        if scaling.get("alpha") is not None:
            dim = config.head_dim
            base = config.rope_theta * scaling["alpha"] ** (dim / (dim - 2))
            inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
            self.inv_freq = inv_freq
            self.original_inv_freq = self.inv_freq
            # Alpha scaling is static in the released implementation, unlike regular dynamic NTK scaling.
            self.rope_type = "default"

    def _apply(self, fn, recurse=True):
        original_inv_freq = self.original_inv_freq
        nn.Module._apply(self, fn, recurse)
        if (self.config.rope_scaling or {}).get("alpha") is not None:
            self.inv_freq = original_inv_freq.to(device=self.inv_freq.device)
            self.original_inv_freq = self.inv_freq
        return self


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) / math.sqrt(module.head_dim)
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


class HunYuanMoEV1Attention(LlamaAttention):
    def __init__(self, config: HunYuanMoEV1Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.query_layernorm = HunYuanMoEV1RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.key_layernorm = HunYuanMoEV1RMSNorm(self.head_dim, eps=config.rms_norm_eps)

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
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        query_states = self.query_layernorm(query_states)
        key_states = self.key_layernorm(key_states)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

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

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class HunYuanMoEV1TopKGate(nn.Module):
    def __init__(self, config: HunYuanMoEV1Config):
        super().__init__()
        self.top_k = config.moe_topk[0] if isinstance(config.moe_topk, (list, tuple)) else config.moe_topk
        self.use_top1 = config.moe_topk == 1
        self.wg = nn.Linear(config.hidden_size, config.num_experts, bias=False, dtype=torch.float32)

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        if self.wg.weight.dtype == torch.float32:
            hidden_states = hidden_states.float()
        logits = self.wg(hidden_states)
        gates = F.softmax(logits.float(), dim=1)
        num_tokens, num_experts = gates.shape
        if self.use_top1:
            expert_mask = F.one_hot(torch.argmax(gates, dim=1), num_classes=num_experts)
            locations = torch.cumsum(expert_mask, dim=0) - 1
            locations = torch.sum(locations * expert_mask, dim=1)
            gates = gates * expert_mask.float()
            locations = F.one_hot(locations, num_classes=num_tokens).float()
            combine_weights = torch.einsum("se,sc->sec", gates, locations)
            return combine_weights, combine_weights.bool()

        expert_capacity = max(self.top_k, self.top_k * num_tokens // num_experts)
        _, expert_index = torch.topk(gates, self.top_k)
        expert_mask = F.one_hot(expert_index, num_experts)
        gates_s = torch.clamp(
            torch.matmul(expert_mask.float(), gates.unsqueeze(-1)).sum(dim=1), min=torch.finfo(gates.dtype).eps
        )
        router_probs = gates / gates_s

        # Earlier expert choices have priority when an expert reaches its capacity.
        expert_index = expert_index.transpose(0, 1).reshape(-1)
        expert_mask = F.one_hot(expert_index, num_experts).to(torch.int32)
        token_priority = torch.cumsum(expert_mask, dim=0) * expert_mask - 1
        token_priority = token_priority.reshape((self.top_k, -1, num_experts)).transpose(0, 1)
        token_priority = torch.max(token_priority, dim=1)[0]

        valid_mask = torch.logical_and(token_priority >= 0, token_priority < expert_capacity)
        token_priority = torch.masked_fill(token_priority, ~valid_mask, 0)
        dispatch_mask = F.one_hot(token_priority, expert_capacity).to(torch.bool)
        valid_mask = valid_mask.unsqueeze(-1).expand(-1, -1, expert_capacity)
        dispatch_mask = torch.masked_fill(dispatch_mask, ~valid_mask, 0)
        combine_weights = torch.einsum("...te,...tec->...tec", router_probs, dispatch_mask)
        return combine_weights, dispatch_mask


class HunYuanMoEV1MoE(nn.Module):
    def __init__(self, config: HunYuanMoEV1Config):
        super().__init__()
        self.num_experts = config.num_experts
        num_shared = (
            config.num_shared_expert[0]
            if isinstance(config.num_shared_expert, (list, tuple))
            else config.num_shared_expert
        )
        self.shared_mlp = HunYuanMoEV1MLP(config, intermediate_size=config.intermediate_size * num_shared)
        self.gate = HunYuanMoEV1TopKGate(config)
        self.experts = nn.ModuleList([HunYuanMoEV1MLP(config) for _ in range(config.num_experts)])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_size = hidden_states.shape
        shared_output = self.shared_mlp(hidden_states)

        combine_weights, dispatch_mask = self.gate(hidden_states)
        reshaped_input = hidden_states.reshape(-1, hidden_size)
        dispatched_input = torch.einsum("sec,sm->ecm", dispatch_mask.type_as(hidden_states), reshaped_input)

        expert_outputs = []
        for chunk, expert in zip(dispatched_input.chunk(self.num_experts, dim=0), self.experts):
            expert_outputs.append(expert(chunk))
        expert_output = torch.cat(expert_outputs, dim=0)
        output = torch.einsum("sec,ecm->sm", combine_weights.type_as(hidden_states), expert_output)
        output = output.reshape(batch_size, sequence_length, hidden_size)
        return shared_output + output


class HunYuanMoEV1DecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: HunYuanMoEV1Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.self_attn = HunYuanMoEV1Attention(config, layer_idx)
        self.mlp = HunYuanMoEV1MoE(config)


@auto_docstring
class HunYuanMoEV1PreTrainedModel(LlamaPreTrainedModel):
    config: HunYuanMoEV1Config
    _keep_in_fp32_modules_strict = ["gate"]


@auto_docstring
class HunYuanMoEV1Model(LlamaModel):
    pass


@auto_docstring
class HunYuanMoEV1ForCausalLM(LlamaForCausalLM):
    @can_return_tuple
    @auto_docstring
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
            Labels for computing the masked language modeling loss. Token ids equal to `-100` are ignored.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, HunYuanMoEV1ForCausalLM

        >>> model = HunYuanMoEV1ForCausalLM.from_pretrained("tencent/Hunyuan-A13B-Instruct")
        >>> tokenizer = AutoTokenizer.from_pretrained("tencent/Hunyuan-A13B-Instruct")
        >>> inputs = tokenizer("The future of AI is", return_tensors="pt")
        >>> output = model.generate(**inputs, max_new_tokens=20)
        >>> tokenizer.decode(output[0], skip_special_tokens=True)
        ```
        """
        outputs = self.model(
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
    "HunYuanMoEV1Config",
    "HunYuanMoEV1ForCausalLM",
    "HunYuanMoEV1Model",
    "HunYuanMoEV1PreTrainedModel",
]
