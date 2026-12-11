# coding=utf-8
# Copyright 2024 Microsoft and the HuggingFace Inc. team. All rights reserved.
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
from torch.nn import CrossEntropyLoss

from ...cache_utils import Cache, StaticCache
from ...configuration_utils import PretrainedConfig
from ...modeling_attn_mask_utils import AttentionMaskConverter, _prepare_4d_causal_attention_mask
from ...modeling_outputs import MoeCausalLMOutputWithPast
from ...utils import add_start_docstrings_to_model_forward, logging, replace_return_docstrings
from ..mixtral.modeling_mixtral import (
    MixtralAttention,
    MixtralBlockSparseTop2MLP,
    MixtralDecoderLayer,
    MixtralFlashAttention2,
    MixtralForCausalLM,
    MixtralForSequenceClassification,
    MixtralModel,
    MixtralPreTrainedModel,
    MixtralRotaryEmbedding,
    MixtralSdpaAttention,
    MixtralSparseMoeBlock,
    load_balancing_loss_func,
)


logger = logging.get_logger(__name__)

_CONFIG_FOR_DOC = "PhimoeConfig"
_CHECKPOINT_FOR_DOC = "microsoft/Phi-3.5-MoE-instruct"


class PhimoeConfig(PretrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`PhimoeModel`]. It is used to instantiate a
    Phi-3.5-MoE model according to the specified arguments, defining the model architecture. Instantiating a
    configuration with the defaults will yield a configuration similar to that of
    [microsoft/Phi-3.5-MoE-instruct](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct).

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 32064):
            Vocabulary size of the Phi-3.5-MoE model.
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 6400):
            Dimension of each expert's MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads for each attention layer.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            Number of key and value heads used for grouped-query attention.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function in each expert.
        max_position_embeddings (`int`, *optional*, defaults to 131072):
            The maximum sequence length that this model might ever be used with.
        original_max_position_embeddings (`int`, *optional*, defaults to 4096):
            The maximum sequence length used with the short LongRoPE factors.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation used to initialize weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            The epsilon used by the layer normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return key/value states for autoregressive decoding.
        pad_token_id (`int`, *optional*):
            The id of the padding token.
        bos_token_id (`int`, *optional*, defaults to 1):
            The id of the beginning-of-sequence token.
        eos_token_id (`int`, *optional*, defaults to 32000):
            The id of the end-of-sequence token.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie the input and output word embeddings.
        rope_theta (`float`, *optional*, defaults to 10000.0):
            The base period of the RoPE embeddings.
        rope_scaling (`dict`, *optional*):
            LongRoPE scaling parameters. It must contain `type`, `short_factor`, `long_factor`, `short_mscale`,
            `long_mscale`, and `original_max_position_embeddings`.
        sliding_window (`int`, *optional*, defaults to 131072):
            Sliding window attention size.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the attention probabilities.
        attention_bias (`bool`, *optional*, defaults to `True`):
            Whether to use biases in the query, key, value, and output projections.
        lm_head_bias (`bool`, *optional*, defaults to `True`):
            Whether to use a bias in the language modeling head.
        num_experts_per_tok (`int`, *optional*, defaults to 2):
            The number of experts routed to each token. Phi-3.5-MoE uses SparseMixer with two experts.
        num_local_experts (`int`, *optional*, defaults to 16):
            Number of experts per sparse MLP layer.
        output_router_logits (`bool`, *optional*, defaults to `False`):
            Whether to return the router logits and auxiliary loss.
        router_aux_loss_coef (`float`, *optional*, defaults to 0.0):
            The auxiliary load-balancing loss coefficient.
        router_jitter_noise (`float`, *optional*, defaults to 0.01):
            The SparseMixer routing threshold and training jitter parameter.
        input_jitter_noise (`float`, *optional*, defaults to 0.01):
            Amount of multiplicative uniform noise added to expert inputs during training.

    ```python
    >>> from transformers import PhimoeConfig, PhimoeModel

    >>> configuration = PhimoeConfig.from_pretrained("microsoft/Phi-3.5-MoE-instruct")
    >>> model = PhimoeModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "phimoe"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=32064,
        hidden_size=4096,
        intermediate_size=6400,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_act="silu",
        max_position_embeddings=131072,
        original_max_position_embeddings=4096,
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=1,
        eos_token_id=32000,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        sliding_window=131072,
        attention_dropout=0.0,
        attention_bias=True,
        lm_head_bias=True,
        num_experts_per_tok=2,
        num_local_experts=16,
        output_router_logits=False,
        router_aux_loss_coef=0.0,
        router_jitter_noise=0.01,
        input_jitter_noise=0.01,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads if num_key_value_heads is not None else num_attention_heads
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.original_max_position_embeddings = original_max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.sliding_window = sliding_window
        self.attention_dropout = attention_dropout
        self.attention_bias = attention_bias
        self.lm_head_bias = lm_head_bias
        self.num_experts_per_tok = num_experts_per_tok
        self.num_local_experts = num_local_experts
        self.output_router_logits = output_router_logits
        self.router_aux_loss_coef = router_aux_loss_coef
        self.router_jitter_noise = router_jitter_noise
        self.input_jitter_noise = input_jitter_noise
        self._rope_scaling_validation()
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def _rope_scaling_validation(self):
        if self.rope_scaling is None:
            return

        if not isinstance(self.rope_scaling, dict) or len(self.rope_scaling) != 6:
            raise ValueError(
                "`rope_scaling` must be a dictionary with six fields: `type`, `short_factor`, `long_factor`, "
                f"`short_mscale`, `long_mscale`, and `original_max_position_embeddings`, got {self.rope_scaling}"
            )
        rope_scaling_type = self.rope_scaling.get("type")
        short_factor = self.rope_scaling.get("short_factor")
        long_factor = self.rope_scaling.get("long_factor")
        short_mscale = self.rope_scaling.get("short_mscale")
        long_mscale = self.rope_scaling.get("long_mscale")
        original_max_position_embeddings = self.rope_scaling.get("original_max_position_embeddings")
        if rope_scaling_type != "longrope":
            raise ValueError(f"`rope_scaling`'s type field must be 'longrope', got {rope_scaling_type}")
        expected_length = self.hidden_size // self.num_attention_heads // 2
        for name, factor in (("short_factor", short_factor), ("long_factor", long_factor)):
            if not isinstance(factor, list) or not all(isinstance(x, (int, float)) for x in factor):
                raise ValueError(f"`rope_scaling`'s {name} field must be a list of numbers, got {factor}")
            if len(factor) != expected_length:
                raise ValueError(
                    f"`rope_scaling`'s {name} field must have length {expected_length}, got {len(factor)}"
                )
        if not isinstance(short_mscale, (int, float)):
            raise ValueError(f"`rope_scaling`'s short_mscale field must be a number, got {short_mscale}")
        if not isinstance(long_mscale, (int, float)):
            raise ValueError(f"`rope_scaling`'s long_mscale field must be a number, got {long_mscale}")
        if not isinstance(original_max_position_embeddings, int):
            raise ValueError(
                "`rope_scaling`'s original_max_position_embeddings field must be an integer, got "
                f"{original_max_position_embeddings}"
            )


class PhimoeRotaryEmbedding(MixtralRotaryEmbedding):
    pass


class PhimoeLongRoPEScaledRotaryEmbedding(nn.Module):
    def __init__(self, dim, config):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = config.max_position_embeddings
        self.base = config.rope_theta
        self.short_factor = config.rope_scaling["short_factor"]
        self.long_factor = config.rope_scaling["long_factor"]
        self.short_mscale = config.rope_scaling["short_mscale"]
        self.long_mscale = config.rope_scaling["long_mscale"]
        self.original_max_position_embeddings = config.rope_scaling["original_max_position_embeddings"]

    @torch.no_grad()
    def forward(self, x, seq_len=None):
        if seq_len is None:
            seq_len = x.shape[-2]

        if seq_len > self.original_max_position_embeddings:
            rescale_factors = torch.tensor(self.long_factor, dtype=torch.float32, device=x.device)
            mscale = self.long_mscale
        else:
            rescale_factors = torch.tensor(self.short_factor, dtype=torch.float32, device=x.device)
            mscale = self.short_mscale
        if rescale_factors.shape != (self.dim // 2,):
            raise ValueError(f"Misaligned shape for LongRoPE rescale factors: {rescale_factors.shape}")

        inv_freq = 1.0 / (
            rescale_factors * (self.base ** (torch.arange(0, self.dim, 2).float().to(x.device) / self.dim))
        )
        t = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return (emb.cos() * mscale).to(x.dtype), (emb.sin() * mscale).to(x.dtype)


class PhimoeAttention(MixtralAttention):
    def __init__(self, config: PhimoeConfig, layer_idx: Optional[int] = None):
        nn.Module.__init__(self)
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing a `layer_idx` is not recommended and will "
                "lead to errors during the forward call if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        self.attention_dropout = config.attention_dropout
        if self.head_dim * self.num_heads != self.hidden_size:
            raise ValueError(
                f"hidden_size must be divisible by num_heads (got `hidden_size`: {self.hidden_size}"
                f" and `num_heads`: {self.num_heads})."
            )
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)
        self.rotary_emb = self._init_rope()

    def _init_rope(self):
        if self.config.rope_scaling is None:
            return PhimoeRotaryEmbedding(
                self.head_dim,
                max_position_embeddings=self.max_position_embeddings,
                base=self.rope_theta,
            )
        scaling_type = self.config.rope_scaling["type"]
        if scaling_type == "longrope":
            return PhimoeLongRoPEScaledRotaryEmbedding(self.head_dim, self.config)
        raise ValueError(f"Unknown RoPE scaling type {scaling_type}")


class PhimoeFlashAttention2(MixtralFlashAttention2, PhimoeAttention):
    pass


class PhimoeSdpaAttention(MixtralSdpaAttention, PhimoeAttention):
    pass


PHIMOE_ATTENTION_CLASSES = {
    "eager": PhimoeAttention,
    "flash_attention_2": PhimoeFlashAttention2,
    "sdpa": PhimoeSdpaAttention,
}


class PhimoeBlockSparseTop2MLP(MixtralBlockSparseTop2MLP):
    pass


class PhimoeSparseMixerFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, multiplier, selected_experts, masked_gates, mask_for_one):
        ctx.save_for_backward(multiplier, selected_experts, masked_gates)
        return multiplier * mask_for_one

    @staticmethod
    def backward(ctx, grad_at_output):
        multiplier, selected_experts, masked_gates = ctx.saved_tensors
        grad_at_output = grad_at_output * multiplier
        grad_at_scores_expanded = masked_gates * grad_at_output.mul(-1)
        grad_at_scores_expanded.scatter_add_(dim=-1, index=selected_experts, src=grad_at_output)
        return grad_at_scores_expanded, None, None, None, None


class PhimoeSparseMoeBlock(MixtralSparseMoeBlock):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.hidden_dim = config.hidden_size
        self.ffn_dim = config.intermediate_size
        self.num_experts = config.num_local_experts
        self.top_k = config.num_experts_per_tok
        self.gate = nn.Linear(self.hidden_dim, self.num_experts, bias=False)
        self.experts = nn.ModuleList([PhimoeBlockSparseTop2MLP(config) for _ in range(self.num_experts)])
        self.router_jitter_noise = config.router_jitter_noise
        self.input_jitter_noise = config.input_jitter_noise

    @staticmethod
    def sparsemixer(scores, top_k, jitter_eps, training):
        if top_k != 2:
            raise ValueError("Phi-3.5-MoE SparseMixer only supports top_k=2.")

        with torch.no_grad():
            mask_logits_threshold, max_ind = scores.max(dim=-1, keepdim=True)
            factor = scores.abs().clamp(min=mask_logits_threshold)
            mask_logits_threshold = ((mask_logits_threshold - scores) / factor) > (2 * jitter_eps)

        masked_gates = scores.masked_fill(mask_logits_threshold, float("-inf"))
        if training:
            selected_experts = (
                (
                    masked_gates
                    - torch.empty_like(masked_gates, memory_format=torch.legacy_contiguous_format).exponential_().log()
                )
                .max(dim=-1)[1]
                .unsqueeze(-1)
            )
        else:
            selected_experts = max_ind

        masked_gates = torch.softmax(masked_gates, dim=-1)
        multiplier_o = masked_gates.gather(dim=-1, index=selected_experts)

        if training:
            max_scores, max_ind = masked_gates.max(dim=-1, keepdim=True)
            mask_for_one = torch.logical_or(selected_experts == max_ind, torch.rand_like(max_scores) > 0.75)
            mask_for_one = torch.add(0.3333, mask_for_one, alpha=0.6667).type_as(masked_gates)
            multiplier = PhimoeSparseMixerFunction.apply(
                scores, multiplier_o, selected_experts, masked_gates, mask_for_one
            )
        else:
            multiplier = multiplier_o

        masked_scores = torch.scatter(scores, -1, selected_experts, float("-inf"))
        with torch.no_grad():
            mask_logits_threshold, max_ind = masked_scores.max(dim=-1, keepdim=True)
            factor = scores.abs().clamp(min=mask_logits_threshold)
            mask_logits_threshold = ((mask_logits_threshold - scores) / factor) > (2 * jitter_eps)

        masked_gates_top2 = masked_scores.masked_fill(mask_logits_threshold, float("-inf"))
        if training:
            selected_experts_top2 = (
                (
                    masked_gates_top2
                    - torch.empty_like(masked_gates_top2, memory_format=torch.legacy_contiguous_format)
                    .exponential_()
                    .log()
                )
                .max(dim=-1)[1]
                .unsqueeze(-1)
            )
        else:
            selected_experts_top2 = max_ind

        masked_gates_top2 = torch.softmax(masked_gates_top2, dim=-1)
        multiplier_top2_o = masked_gates_top2.gather(dim=-1, index=selected_experts_top2)

        if training:
            max_scores, max_ind = masked_gates_top2.max(dim=-1, keepdim=True)
            mask_for_one_top2 = torch.logical_or(
                selected_experts_top2 == max_ind, torch.rand_like(max_scores).uniform_() > 0.75
            )
            mask_for_one_top2 = torch.add(0.3333, mask_for_one_top2, alpha=0.6667).type_as(masked_gates_top2)
            multiplier_top2 = PhimoeSparseMixerFunction.apply(
                scores, multiplier_top2_o, selected_experts_top2, masked_gates_top2, mask_for_one_top2
            )
        else:
            multiplier_top2 = multiplier_top2_o

        multiplier = torch.concat((multiplier, multiplier_top2), dim=-1)
        selected_experts = torch.concat((selected_experts, selected_experts_top2), dim=-1)
        return multiplier, selected_experts

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length, hidden_dim = hidden_states.shape
        if self.training and self.input_jitter_noise > 0:
            hidden_states *= torch.empty_like(hidden_states).uniform_(
                1.0 - self.input_jitter_noise, 1.0 + self.input_jitter_noise
            )
        hidden_states = hidden_states.view(-1, hidden_dim)
        router_logits = self.gate(hidden_states)
        routing_weights, selected_experts = self.sparsemixer(
            router_logits,
            top_k=2,
            jitter_eps=self.router_jitter_noise,
            training=self.training,
        )

        final_hidden_states = torch.zeros(
            (batch_size * sequence_length, hidden_dim), dtype=hidden_states.dtype, device=hidden_states.device
        )
        expert_mask = torch.nn.functional.one_hot(selected_experts, num_classes=self.num_experts).permute(2, 1, 0)

        for expert_idx in range(self.num_experts):
            expert_layer = self.experts[expert_idx]
            idx, top_x = torch.where(expert_mask[expert_idx])
            if top_x.shape[0] == 0:
                continue
            current_state = hidden_states[None, top_x].reshape(-1, hidden_dim)
            current_hidden_states = expert_layer(current_state) * routing_weights[top_x, idx, None]
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))

        final_hidden_states = final_hidden_states.reshape(batch_size, sequence_length, hidden_dim)
        return final_hidden_states, router_logits


class PhimoeDecoderLayer(MixtralDecoderLayer):
    def __init__(self, config: PhimoeConfig, layer_idx: int):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = PHIMOE_ATTENTION_CLASSES[config._attn_implementation](config, layer_idx)
        self.block_sparse_moe = PhimoeSparseMoeBlock(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=True)
        self.post_attention_layernorm = nn.LayerNorm(
            config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=True
        )


class PhimoePreTrainedModel(MixtralPreTrainedModel):
    config_class = PhimoeConfig
    _no_split_modules = ["PhimoeDecoderLayer"]


class PhimoeModel(MixtralModel, PhimoePreTrainedModel):
    def __init__(self, config: PhimoeConfig):
        PhimoePreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [PhimoeDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self._attn_implementation = config._attn_implementation
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.rms_norm_eps, elementwise_affine=True)
        self.gradient_checkpointing = False
        self.post_init()

    def _update_causal_mask(
        self,
        attention_mask: torch.Tensor,
        input_tensor: torch.Tensor,
        cache_position: torch.Tensor,
        past_key_values: Cache,
        output_attentions: bool,
    ):
        # Ignore copy: the reference uses its sliding-window-aware eager mask builder.
        if self.config._attn_implementation == "eager" and not isinstance(past_key_values, StaticCache):
            past_key_values_length = (
                past_key_values.get_usable_length(input_tensor.shape[1]) if past_key_values is not None else 0
            )
            return _prepare_4d_causal_attention_mask(
                attention_mask,
                (input_tensor.shape[0], input_tensor.shape[1]),
                input_tensor,
                past_key_values_length,
                sliding_window=self.config.sliding_window,
            )
        if self.config._attn_implementation == "flash_attention_2":
            if attention_mask is not None and 0.0 in attention_mask:
                return attention_mask
            return None

        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        using_static_cache = isinstance(past_key_values, StaticCache)
        if self.config._attn_implementation == "sdpa" and not using_static_cache and not output_attentions:
            if AttentionMaskConverter._ignore_causal_mask_sdpa(
                attention_mask,
                inputs_embeds=input_tensor,
                past_key_values_length=past_seen_tokens,
                is_training=self.training,
            ):
                return None

        dtype, device = input_tensor.dtype, input_tensor.device
        sequence_length = input_tensor.shape[1]
        if using_static_cache:
            target_length = past_key_values.get_max_length()
        else:
            target_length = (
                attention_mask.shape[-1]
                if isinstance(attention_mask, torch.Tensor)
                else past_seen_tokens + sequence_length + 1
            )
        causal_mask = self._prepare_4d_causal_attention_mask_with_cache_position(
            attention_mask,
            sequence_length=sequence_length,
            target_length=target_length,
            dtype=dtype,
            device=device,
            cache_position=cache_position,
            batch_size=input_tensor.shape[0],
        )
        if (
            self.config._attn_implementation == "sdpa"
            and attention_mask is not None
            and attention_mask.device.type == "cuda"
            and not output_attentions
        ):
            min_dtype = torch.finfo(dtype).min
            causal_mask = AttentionMaskConverter._unmask_unattended(causal_mask, min_dtype)
        return causal_mask


class PhimoeForCausalLM(MixtralForCausalLM, PhimoePreTrainedModel):
    def __init__(self, config):
        PhimoePreTrainedModel.__init__(self, config)
        self.model = PhimoeModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=config.lm_head_bias)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_local_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.post_init()

    @add_start_docstrings_to_model_forward("")
    @replace_return_docstrings(output_type=MoeCausalLMOutputWithPast, config_class=_CONFIG_FOR_DOC)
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
        output_router_logits: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        num_logits_to_keep: int = 0,
        logits_to_keep: Optional[int] = None,
    ) -> Union[Tuple, MoeCausalLMOutputWithPast]:
        r"""
        Args:
            logits_to_keep (`int`, *optional*):
                Calculate logits for the last `logits_to_keep` tokens. This is equivalent to `num_logits_to_keep`.

        Returns:

        ```python
        >>> from transformers import AutoTokenizer, PhimoeForCausalLM

        >>> model = PhimoeForCausalLM.from_pretrained("microsoft/Phi-3.5-MoE-instruct")
        >>> tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3.5-MoE-instruct")
        >>> inputs = tokenizer("Hello, my language is", return_tensors="pt")
        >>> generate_ids = model.generate(inputs.input_ids, max_new_tokens=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True)
        ```
        """
        if logits_to_keep is not None:
            num_logits_to_keep = logits_to_keep

        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_router_logits = (
            output_router_logits if output_router_logits is not None else self.config.output_router_logits
        )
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
            output_router_logits=output_router_logits,
            return_dict=return_dict,
            cache_position=cache_position,
        )

        hidden_states = outputs[0]
        logits = self.lm_head(hidden_states[:, -num_logits_to_keep:, :]).float()

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1).to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        aux_loss = None
        if output_router_logits:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits if return_dict else outputs[-1],
                self.num_experts,
                self.num_experts_per_tok,
                attention_mask,
            )
            if labels is not None:
                loss += self.router_aux_loss_coef * aux_loss.to(loss.device)

        if not return_dict:
            output = (logits,) + outputs[1:]
            if output_router_logits:
                output = (aux_loss,) + output
            return (loss,) + output if loss is not None else output

        return MoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=aux_loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        output_router_logits=False,
        position_ids=None,
        use_cache=True,
        num_logits_to_keep=None,
        **kwargs,
    ):
        # LongRoPE switches frequency tables at the original context boundary. Recompute the cache with long factors.
        if (
            past_key_values
            and self.config.rope_scaling
            and input_ids.shape[1] >= self.config.original_max_position_embeddings + 1
        ):
            past_length = cache_position[0]
            if past_length <= self.config.original_max_position_embeddings:
                past_key_values = None
                cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)

        if past_key_values is not None:
            if inputs_embeds is not None:
                input_ids = input_ids[:, -cache_position.shape[0] :]
            elif input_ids.shape[1] != cache_position.shape[0]:
                input_ids = input_ids[:, cache_position]

        if attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]
                position_ids = position_ids.clone(memory_format=torch.contiguous_format)

        if inputs_embeds is not None and cache_position[0] == 0:
            model_inputs = {"inputs_embeds": inputs_embeds, "input_ids": None}
        else:
            model_inputs = {
                "input_ids": input_ids.clone(memory_format=torch.contiguous_format),
                "inputs_embeds": None,
            }

        if num_logits_to_keep is not None:
            model_inputs["num_logits_to_keep"] = num_logits_to_keep

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
                "output_router_logits": output_router_logits,
            }
        )
        return model_inputs


class PhimoeForSequenceClassification(MixtralForSequenceClassification, PhimoePreTrainedModel):
    def __init__(self, config):
        # Ignore copy: construct only Phimoe modules instead of a temporary Mixtral model.
        PhimoePreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.model = PhimoeModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


__all__ = [
    "PhimoeConfig",
    "PhimoePreTrainedModel",
    "PhimoeModel",
    "PhimoeForCausalLM",
    "PhimoeForSequenceClassification",
]
