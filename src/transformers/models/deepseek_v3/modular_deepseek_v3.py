# coding=utf-8
# Copyright 2025 DeepSeek-AI and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch DeepSeek-V3 model."""

import math
from typing import Callable, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from ...activations import ACT2FN
from ...cache_utils import Cache
from ...configuration_utils import PretrainedConfig
from ...modeling_flash_attention_utils import FlashAttentionKwargs
from ...modeling_outputs import CausalLMOutputWithPast
from ...modeling_rope_utils import rope_config_validation
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS
from ...processing_utils import Unpack
from ...pytorch_utils import ALL_LAYERNORM_LAYERS
from ...utils import LossKwargs, logging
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


logger = logging.get_logger(__name__)

_CHECKPOINT_FOR_DOC = "deepseek-ai/DeepSeek-V3"
_CONFIG_FOR_DOC = "DeepseekV3Config"


class DeepseekV3Config(PretrainedConfig):
    r"""
    Configuration class for [`DeepseekV3Model`], using multi-head latent attention and sparse mixture-of-experts
    feed-forward layers. See [deepseek-ai/DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) for the
    released checkpoint.

    Args:
        vocab_size (`int`, *optional*, defaults to 129280):
            Vocabulary size of the model.
        hidden_size (`int`, *optional*, defaults to 7168):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 18432):
            Dimension of the dense MLP representations.
        moe_intermediate_size (`int`, *optional*, defaults to 2048):
            Dimension of each routed expert's MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 61):
            Number of Transformer decoder layers.
        num_attention_heads (`int`, *optional*, defaults to 128):
            Number of attention heads.
        n_shared_experts (`int`, *optional*, defaults to 1):
            Number of shared experts. `None` disables the shared expert.
        n_routed_experts (`int`, *optional*, defaults to 256):
            Number of routed experts. `None` makes every layer dense.
        ep_size (`int`, *optional*, defaults to 1):
            Expert-parallel size. The single-process implementation requires this to be 1.
        routed_scaling_factor (`float`, *optional*, defaults to 2.5):
            Scaling factor applied to routed-expert weights.
        kv_lora_rank (`int`, *optional*, defaults to 512):
            Rank of the key-value low-rank compression.
        q_lora_rank (`int`, *optional*, defaults to 1536):
            Rank of the query low-rank compression. `None` uses a direct query projection.
        qk_rope_head_dim (`int`, *optional*, defaults to 64):
            Per-head dimension of the rotary query/key components.
        qk_nope_head_dim (`int`, *optional*, defaults to 128):
            Per-head dimension of the non-rotary query/key components.
        v_head_dim (`int`, *optional*, defaults to 128):
            Per-head dimension of the value states.
        topk_method (`str`, *optional*, defaults to `"noaux_tc"`):
            Expert selection method. DeepSeek-V3 uses `"noaux_tc"`.
        n_group (`int`, *optional*, defaults to 8):
            Number of expert groups used during routing.
        topk_group (`int`, *optional*, defaults to 4):
            Number of groups from which experts are selected.
        num_experts_per_tok (`int`, *optional*, defaults to 8):
            Number of routed experts selected for each token.
        moe_layer_freq (`int`, *optional*, defaults to 1):
            Frequency of MoE layers after the initial dense layers.
        first_k_dense_replace (`int`, *optional*, defaults to 3):
            Number of initial dense decoder layers.
        norm_topk_prob (`bool`, *optional*, defaults to `True`):
            Whether to normalize selected expert probabilities to sum to one.
        scoring_func (`str`, *optional*, defaults to `"sigmoid"`):
            Scoring function used by the expert router.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            Activation function in the MLPs.
        max_position_embeddings (`int`, *optional*, defaults to 163840):
            Maximum sequence length supported by the model.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize linear and embedding weights.
        rms_norm_eps (`float`, *optional*, defaults to 1e-06):
            Epsilon used by RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether to return key/value states for autoregressive decoding.
        pad_token_id (`int`, *optional*):
            Padding token ID.
        bos_token_id (`int`, *optional*, defaults to 0):
            Beginning-of-sequence token ID.
        eos_token_id (`int`, *optional*, defaults to 1):
            End-of-sequence token ID.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie input and output embeddings.
        rope_theta (`float`, *optional*, defaults to 10000.0):
            Base period of the rotary embeddings.
        rope_scaling (`dict`, *optional*):
            Rotary scaling configuration. DeepSeek-V3 uses YaRN with `beta_fast`, `beta_slow`, `mscale`,
            `mscale_all_dim`, and `original_max_position_embeddings` in addition to `type` and `factor`.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use biases in the compressed query/key-value and output projections.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout probability for attention probabilities.
    """

    model_type = "deepseek_v3"
    keys_to_ignore_at_inference = ["past_key_values"]
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }

    def __init__(
        self,
        vocab_size=129280,
        hidden_size=7168,
        intermediate_size=18432,
        moe_intermediate_size=2048,
        num_hidden_layers=61,
        num_attention_heads=128,
        n_shared_experts=1,
        n_routed_experts=256,
        ep_size=1,
        routed_scaling_factor=2.5,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        v_head_dim=128,
        topk_method="noaux_tc",
        n_group=8,
        topk_group=4,
        num_experts_per_tok=8,
        moe_layer_freq=1,
        first_k_dense_replace=3,
        norm_topk_prob=True,
        scoring_func="sigmoid",
        hidden_act="silu",
        max_position_embeddings=163840,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.ep_size = ep_size
        self.routed_scaling_factor = routed_scaling_factor
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.v_head_dim = v_head_dim
        self.topk_method = topk_method
        self.n_group = n_group
        self.topk_group = topk_group
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_layer_freq = moe_layer_freq
        self.first_k_dense_replace = first_k_dense_replace
        self.norm_topk_prob = norm_topk_prob
        self.scoring_func = scoring_func
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = None if rope_scaling is None else dict(rope_scaling)
        if self.rope_scaling is not None and "type" in self.rope_scaling:
            self.rope_scaling["rope_type"] = self.rope_scaling.pop("type")
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout

        # These fields belong to the unused next-token prediction head and to standard GQA, respectively.
        # The released DeepseekV3ForCausalLM computation contains neither.
        kwargs.pop("num_nextn_predict_layers", None)
        kwargs.pop("num_key_value_heads", None)
        rope_config_validation(self, ignore_keys={"mscale", "mscale_all_dim"})
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class DeepseekV3RMSNorm(LlamaRMSNorm):
    pass


ALL_LAYERNORM_LAYERS.append(DeepseekV3RMSNorm)


def _yarn_get_mscale(scale=1, mscale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _deepseek_v3_rope_init(config, device=None, seq_len=None):
    dim = config.qk_rope_head_dim
    base = config.rope_theta
    rope_type = "default"
    if config.rope_scaling is not None:
        rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))

    if rope_type == "dynamic" and seq_len is not None and seq_len > config.max_position_embeddings:
        factor = config.rope_scaling["factor"]
        base = base * ((factor * seq_len / config.max_position_embeddings) - (factor - 1)) ** (dim / (dim - 2))

    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    attention_scaling = 1.0

    if rope_type in ("linear", "dynamic") and config.rope_scaling is not None:
        if rope_type == "linear":
            inv_freq = inv_freq / config.rope_scaling["factor"]
    elif rope_type == "yarn":
        scaling = config.rope_scaling
        factor = scaling["factor"]
        original_max_position_embeddings = scaling.get(
            "original_max_position_embeddings", config.max_position_embeddings
        )

        def find_correction_dim(num_rotations):
            return (dim * math.log(original_max_position_embeddings / (num_rotations * 2 * math.pi))) / (
                2 * math.log(base)
            )

        low = max(math.floor(find_correction_dim(scaling.get("beta_fast", 32))), 0)
        high = min(math.ceil(find_correction_dim(scaling.get("beta_slow", 1))), dim - 1)
        if low == high:
            high += 0.001
        ramp = torch.clamp((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) / (high - low), 0, 1)
        inv_freq_extrapolation = inv_freq
        inv_freq_interpolation = inv_freq / factor
        inv_freq = inv_freq_interpolation * ramp + inv_freq_extrapolation * (1 - ramp)
        attention_scaling = _yarn_get_mscale(factor, scaling.get("mscale", 1)) / _yarn_get_mscale(
            factor, scaling.get("mscale_all_dim", 0)
        )
    elif rope_type not in ("default", "linear", "dynamic"):
        raise ValueError(f"Unknown RoPE scaling type {rope_type}")

    return inv_freq, attention_scaling


class DeepseekV3RotaryEmbedding(LlamaRotaryEmbedding):
    def __init__(self, config: DeepseekV3Config, device=None):
        super().__init__(config, device)
        self.rope_type = "default"
        if config.rope_scaling is not None:
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        self.rope_init_fn = _deepseek_v3_rope_init
        inv_freq, self.attention_scaling = _deepseek_v3_rope_init(config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    def _dynamic_frequency_update(self, position_ids, device):
        # Unlike Llama, the released implementation keeps the dynamically scaled frequencies for later short calls.
        seq_len = torch.max(position_ids) + 1
        if seq_len > self.max_seq_len_cached:
            inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device, seq_len=seq_len)
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.max_seq_len_cached = seq_len


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    # The released implementation first changes interleaved pairs into two contiguous halves.
    b, h, s, d = q.shape
    q = q.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)
    b, h, s, d = k.shape
    k = k.view(b, h, s, d // 2, 2).transpose(4, 3).reshape(b, h, s, d)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key.shape[-2]]
        attn_weights = attn_weights + causal_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


class DeepseekV3Attention(nn.Module):
    def __init__(self, config: DeepseekV3Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_groups = 1
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.q_head_dim
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.q_head_dim, bias=False)
        else:
            self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=config.attention_bias)
            self.q_a_layernorm = DeepseekV3RMSNorm(self.q_lora_rank)
            self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.q_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=config.attention_bias
        )
        self.kv_a_layernorm = DeepseekV3RMSNorm(self.kv_lora_rank)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=config.attention_bias)

        self.scaling = self.q_head_dim**-0.5
        if config.rope_scaling is not None:
            mscale_all_dim = config.rope_scaling.get("mscale_all_dim", 0)
            if mscale_all_dim:
                mscale = _yarn_get_mscale(config.rope_scaling["factor"], mscale_all_dim)
                self.scaling = self.scaling * mscale * mscale

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: Tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch_size, seq_len, _ = hidden_states.shape

        if self.q_lora_rank is None:
            query_states = self.q_proj(hidden_states)
        else:
            query_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        query_states = query_states.view(batch_size, seq_len, self.num_heads, self.q_head_dim).transpose(1, 2)
        query_nope, query_pe = torch.split(query_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        compressed_kv, key_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        key_pe = key_pe.view(batch_size, seq_len, 1, self.qk_rope_head_dim).transpose(1, 2)
        key_value_states = self.kv_b_proj(self.kv_a_layernorm(compressed_kv)).view(
            batch_size, seq_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        key_value_states = key_value_states.transpose(1, 2)
        key_nope, value_states = torch.split(key_value_states, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        cos, sin = position_embeddings
        query_pe, key_pe = apply_rotary_pos_emb(query_pe, key_pe, cos, sin)
        query_states = torch.cat((query_nope, query_pe), dim=-1)
        key_states = torch.cat((key_nope, key_pe.expand(-1, self.num_heads, -1, -1)), dim=-1)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            if self.config._attn_implementation == "sdpa" and kwargs.get("output_attentions", False):
                logger.warning_once(
                    "`torch.nn.functional.scaled_dot_product_attention` does not support `output_attentions=True`. "
                    "Falling back to eager attention. This warning can be removed using "
                    '`attn_implementation="eager"` when loading the model.'
                )
            else:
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
        attn_output = attn_output.reshape(batch_size, seq_len, self.num_heads * self.v_head_dim).contiguous()
        return self.o_proj(attn_output), attn_weights


class DeepseekV3MLP(LlamaMLP):
    def __init__(self, config, hidden_size=None, intermediate_size=None):
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size if hidden_size is None else hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]


class DeepseekV3MoEGate(nn.Module):
    def __init__(self, config: DeepseekV3Config):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.scoring_func = config.scoring_func
        self.topk_method = config.topk_method
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = nn.Parameter(torch.empty(self.n_routed_experts, config.hidden_size))
        if self.topk_method == "noaux_tc":
            self.e_score_correction_bias = nn.Parameter(torch.zeros(self.n_routed_experts))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        batch_size, seq_len, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        logits = F.linear(hidden_states.float(), self.weight.float())
        if self.scoring_func == "sigmoid":
            scores = logits.sigmoid()
        else:
            raise ValueError(f"Unsupported scoring function for MoE gating: {self.scoring_func}")

        if self.topk_method != "noaux_tc":
            raise ValueError(f"Unsupported TopK function for MoE gating: {self.topk_method}")
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
        group_scores = scores_for_choice.view(batch_size * seq_len, self.n_group, -1).topk(2, dim=-1)[0].sum(-1)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(batch_size * seq_len, self.n_group, self.n_routed_experts // self.n_group)
            .reshape(batch_size * seq_len, -1)
        )
        masked_scores = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        topk_idx = torch.topk(masked_scores, k=self.top_k, dim=-1, sorted=False)[1]
        topk_weight = scores.gather(1, topk_idx)
        if self.top_k > 1 and self.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        topk_weight = topk_weight * self.routed_scaling_factor
        return topk_idx, topk_weight


class DeepseekV3MoE(nn.Module):
    def __init__(self, config: DeepseekV3Config):
        super().__init__()
        if config.ep_size != 1:
            raise ValueError("DeepseekV3MoE currently supports ep_size=1 only")
        self.experts = nn.ModuleList(
            [
                DeepseekV3MLP(config, intermediate_size=config.moe_intermediate_size)
                for _ in range(config.n_routed_experts)
            ]
        )
        self.gate = DeepseekV3MoEGate(config)
        if config.n_shared_experts is not None:
            self.shared_experts = DeepseekV3MLP(
                config, intermediate_size=config.moe_intermediate_size * config.n_shared_experts
            )

    def forward(self, hidden_states):
        identity = hidden_states
        original_shape = hidden_states.shape
        topk_idx, topk_weight = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        tokens_per_expert = torch.zeros(
            (topk_idx.shape[0], len(self.experts)), dtype=topk_idx.dtype, device=topk_idx.device
        )
        tokens_per_expert.scatter_(1, topk_idx, 1)
        tokens_per_expert = tokens_per_expert.sum(dim=0).tolist()
        sorted_indices = topk_idx.view(-1).argsort()
        sorted_tokens = hidden_states[sorted_indices // topk_idx.shape[1]]

        outputs = []
        start_idx = 0
        for expert_idx, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + num_tokens
            if num_tokens == 0:
                continue
            outputs.append(self.experts[expert_idx](sorted_tokens[start_idx:end_idx]))
            start_idx = end_idx

        expert_outputs = (
            torch.cat(outputs, dim=0) if outputs else sorted_tokens.new_empty((0, hidden_states.shape[-1]))
        )
        routed_states = torch.empty_like(expert_outputs)
        routed_states[sorted_indices] = expert_outputs
        routed_states = (
            routed_states.view(*topk_idx.shape, -1)
            .to(topk_weight.dtype)
            .mul(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .to(hidden_states.dtype)
            .view(original_shape)
        )
        if hasattr(self, "shared_experts"):
            routed_states = routed_states + self.shared_experts(identity)
        return routed_states


class DeepseekV3DecoderLayer(LlamaDecoderLayer):
    def __init__(self, config: DeepseekV3Config, layer_idx: int):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = DeepseekV3Attention(config=config, layer_idx=layer_idx)
        self.mlp = (
            DeepseekV3MoE(config)
            if (
                config.n_routed_experts is not None
                and layer_idx >= config.first_k_dense_replace
                and layer_idx % config.moe_layer_freq == 0
            )
            else DeepseekV3MLP(config)
        )
        self.input_layernorm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class DeepseekV3PreTrainedModel(LlamaPreTrainedModel):
    config_class = DeepseekV3Config
    _no_split_modules = ["DeepseekV3DecoderLayer"]
    _supports_static_cache = False

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, DeepseekV3MoEGate):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if hasattr(module, "e_score_correction_bias"):
                module.e_score_correction_bias.data.zero_()


class DeepseekV3Model(LlamaModel):
    def __init__(self, config: DeepseekV3Config):
        DeepseekV3PreTrainedModel.__init__(self, config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [DeepseekV3DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = DeepseekV3RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.post_init()


class KwargsForCausalLM(FlashAttentionKwargs, LossKwargs): ...


class DeepseekV3ForCausalLM(LlamaForCausalLM):
    def __init__(self, config):
        DeepseekV3PreTrainedModel.__init__(self, config)
        self.model = DeepseekV3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[KwargsForCausalLM],
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        r"""
        Args:
            labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
                Labels for computing the causal language modeling loss. Indices in `[-100, 0, ..., config.vocab_size]`;
                positions set to `-100` are ignored.
            logits_to_keep (`int` or `torch.Tensor`, *optional*):
                If an `int`, compute logits only for the last `logits_to_keep` tokens. If `0`, compute logits for all
                input tokens. A tensor selects explicit sequence indices.

        Returns:
            [`~modeling_outputs.CausalLMOutputWithPast`] or a tuple containing the loss and model outputs.

        Example:
        ```python
        >>> from transformers import AutoTokenizer, DeepseekV3ForCausalLM

        >>> model = DeepseekV3ForCausalLM.from_pretrained("deepseek-ai/DeepSeek-V3")
        >>> tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V3")
        >>> inputs = tokenizer("The capital of France is", return_tensors="pt")
        >>> output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        ```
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
            **kwargs,
        )
        hidden_states = outputs[0]
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :]).float()
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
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


class DeepseekV3ForSequenceClassification(LlamaForSequenceClassification):
    def __init__(self, config):
        DeepseekV3PreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.model = DeepseekV3Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


__all__ = [
    "DeepseekV3Config",
    "DeepseekV3ForCausalLM",
    "DeepseekV3ForSequenceClassification",
    "DeepseekV3Model",
    "DeepseekV3PreTrainedModel",
]
