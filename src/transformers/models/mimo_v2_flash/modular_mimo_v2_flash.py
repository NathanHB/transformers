# Copyright 2025 Xiaomi Corporation and The HuggingFace Inc. team. All rights reserved.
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
"""PyTorch MiMo-V2-Flash model."""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache
from ...configuration_utils import PreTrainedConfig
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS, RopeParameters
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ..glm4_moe.modeling_glm4_moe import Glm4MoeExperts, Glm4MoeTopkRouter
from ..glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteDecoderLayer
from ..laguna.modeling_laguna import LagunaModel, LagunaRotaryEmbedding
from ..llama.modeling_llama import LlamaForCausalLM, LlamaRMSNorm, apply_rotary_pos_emb, repeat_kv
from ..qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP, Qwen2MoePreTrainedModel
from ..qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock


@auto_docstring(checkpoint="XiaomiMiMo/MiMo-V2-Flash")
@strict
class MiMoV2FlashConfig(PreTrainedConfig):
    r"""
    attention_value_scale (`float`, *optional*, defaults to 0.707):
        Multiplier applied to value states before they are cached and used by attention.
    head_dim (`int`, *optional*, defaults to 192):
        Query and key head dimension for full-attention layers.
    v_head_dim (`int`, *optional*, defaults to 128):
        Value head dimension for full-attention layers.
    swa_num_attention_heads (`int`, *optional*, defaults to 64):
        Number of query heads in sliding-window attention layers.
    swa_num_key_value_heads (`int`, *optional*, defaults to 8):
        Number of key/value heads in sliding-window attention layers.
    swa_head_dim (`int`, *optional*, defaults to 192):
        Query and key head dimension in sliding-window attention layers.
    swa_v_head_dim (`int`, *optional*, defaults to 128):
        Value head dimension in sliding-window attention layers.
    add_full_attention_sink_bias (`bool`, *optional*, defaults to `False`):
        Whether full-attention layers have a per-head attention sink logit.
    add_swa_attention_sink_bias (`bool`, *optional*, defaults to `True`):
        Whether sliding-window attention layers have a per-head attention sink logit.
    mlp_layer_types (`list[str]`, *optional*):
        Per-layer MLP schedule, containing `"dense"` or `"sparse"`.
    n_group (`int`, *optional*, defaults to 1):
        Number of groups used by the auxiliary-loss-free expert router.
    topk_group (`int`, *optional*, defaults to 1):
        Number of router groups selected for each token.

    ```python
    >>> from transformers import MiMoV2FlashConfig, MiMoV2FlashModel

    >>> configuration = MiMoV2FlashConfig()
    >>> model = MiMoV2FlashModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "mimo_v2_flash"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {"num_local_experts": "n_routed_experts"}

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
        "layers.*.mlp.experts.gate_up_proj": "packed_colwise",
        "layers.*.mlp.experts.down_proj": "rowwise",
        "layers.*.mlp.experts": "moe_tp_experts",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }
    base_model_ep_plan = {
        "layers.*.mlp.gate": "ep_router",
        "layers.*.mlp.experts.gate_up_proj": "grouped_gemm",
        "layers.*.mlp.experts.down_proj": "grouped_gemm",
        "layers.*.mlp.experts": "moe_tp_experts",
    }

    vocab_size: int = 152576
    hidden_size: int = 4096
    intermediate_size: int = 16384
    num_hidden_layers: int = 48
    num_attention_heads: int = 64
    num_key_value_heads: int | None = 4
    head_dim: int = 192
    v_head_dim: int = 128
    hidden_act: str = "silu"
    max_position_embeddings: int = 262144
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    attention_value_scale: float | None = 0.707
    sliding_window: int | None = 128
    layer_types: list[str] | None = None
    mlp_layer_types: list[str] | None = None
    add_full_attention_sink_bias: bool = False
    add_swa_attention_sink_bias: bool = True
    swa_num_attention_heads: int = 64
    swa_num_key_value_heads: int = 8
    swa_head_dim: int = 192
    swa_v_head_dim: int = 128
    moe_intermediate_size: int = 2048
    n_routed_experts: int = 256
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    routed_scaling_factor: float | None = None
    n_group: int = 1
    topk_group: int = 1

    def __post_init__(self, **kwargs):
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads

        layernorm_epsilon = kwargs.pop("layernorm_epsilon", None)
        if layernorm_epsilon is not None:
            self.rms_norm_eps = layernorm_epsilon

        hybrid_layer_pattern = kwargs.pop("hybrid_layer_pattern", None)
        hybrid_block_size = kwargs.pop("hybrid_block_size", None)
        if hybrid_layer_pattern is None and hybrid_block_size is not None:
            hybrid_layer_pattern = [
                0 if (i + 1) % hybrid_block_size == 0 else 1 for i in range(self.num_hidden_layers)
            ]
        if self.layer_types is None:
            if hybrid_layer_pattern is not None:
                self.layer_types = [
                    "sliding_attention" if pattern == 1 else "full_attention" for pattern in hybrid_layer_pattern
                ]
            else:
                self.layer_types = [
                    "full_attention" if i == 0 or (i + 1) % 6 == 0 else "sliding_attention"
                    for i in range(self.num_hidden_layers)
                ]

        moe_layer_freq = kwargs.pop("moe_layer_freq", None)
        if self.mlp_layer_types is None:
            if moe_layer_freq is not None:
                self.mlp_layer_types = ["sparse" if frequency else "dense" for frequency in moe_layer_freq]
            else:
                self.mlp_layer_types = ["dense"] + ["sparse"] * (self.num_hidden_layers - 1)

        # Release metadata for alternatives that are not separate MiMo-V2-Flash architectures.
        kwargs.pop("n_shared_experts", None)
        kwargs.pop("scoring_func", None)
        kwargs.pop("topk_method", None)
        kwargs.pop("attention_chunk_size", None)
        kwargs.pop("sliding_window_size", None)
        super().__post_init__(**kwargs)

    def convert_rope_params_to_dict(self, **kwargs):
        rope_scaling = kwargs.pop("rope_scaling", None)
        rope_theta = kwargs.pop("rope_theta", 5_000_000.0)
        swa_rope_theta = kwargs.pop("swa_rope_theta", 10_000.0)
        partial_rotary_factor = kwargs.pop("partial_rotary_factor", 0.334)

        rope_parameters = self.rope_parameters or {}
        is_per_layer = isinstance(rope_parameters.get("full_attention"), dict) or isinstance(
            rope_parameters.get("sliding_attention"), dict
        )
        if not is_per_layer:
            shared_parameters = dict(rope_parameters)
            if rope_scaling is not None:
                shared_parameters.update(rope_scaling)
            rope_parameters = {
                "full_attention": dict(shared_parameters),
                "sliding_attention": dict(shared_parameters),
            }
        elif rope_scaling is not None:
            rope_parameters["full_attention"].update(rope_scaling)
            rope_parameters["sliding_attention"].update(rope_scaling)

        rope_parameters.setdefault("full_attention", {})
        rope_parameters.setdefault("sliding_attention", {})
        rope_parameters["full_attention"].setdefault("rope_theta", rope_theta)
        rope_parameters["sliding_attention"].setdefault("rope_theta", swa_rope_theta)
        for layer_type in ("full_attention", "sliding_attention"):
            rope_parameters[layer_type].setdefault("rope_type", "default")
            rope_parameters[layer_type].setdefault("partial_rotary_factor", partial_rotary_factor)
        self.rope_parameters = rope_parameters
        self.standardize_rope_params()
        return kwargs

    def validate_architecture(self):
        super().validate_architecture()
        for name, values in (("layer_types", self.layer_types), ("mlp_layer_types", self.mlp_layer_types)):
            if len(values) != self.num_hidden_layers:
                raise ValueError(f"`{name}` must contain one entry per hidden layer.")
        if any(layer_type not in ("full_attention", "sliding_attention") for layer_type in self.layer_types):
            raise ValueError("MiMo-V2-Flash layer types must be `full_attention` or `sliding_attention`.")
        if any(layer_type not in ("dense", "sparse") for layer_type in self.mlp_layer_types):
            raise ValueError("MiMo-V2-Flash MLP layer types must be `dense` or `sparse`.")


class MiMoV2FlashRMSNorm(LlamaRMSNorm):
    pass


class MiMoV2FlashRotaryEmbedding(LagunaRotaryEmbedding):
    @staticmethod
    def compute_default_rope_parameters(
        config: MiMoV2FlashConfig | None = None,
        device: torch.device | None = None,
        seq_len: int | None = None,
        layer_type: str | None = None,
    ) -> tuple[torch.Tensor, float]:
        base = config.rope_parameters[layer_type]["rope_theta"]
        partial_rotary_factor = config.rope_parameters[layer_type].get("partial_rotary_factor", 1.0)
        head_dim = config.swa_head_dim if layer_type == "sliding_attention" else config.head_dim
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (
            base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
        )
        return inv_freq, 1.0


class MiMoV2FlashMLP(Qwen2MoeMLP):
    pass


class MiMoV2FlashExperts(Glm4MoeExperts):
    pass


class MiMoV2FlashTopKRouter(Glm4MoeTopkRouter):
    def __init__(self, config):
        super().__init__(config)
        del self.e_score_correction_bias
        self.e_score_correction_bias = nn.Parameter(torch.empty(self.num_experts))
        self.norm_topk_prob = config.norm_topk_prob and self.top_k > 1
        self.routed_scaling_factor = config.routed_scaling_factor if config.routed_scaling_factor is not None else 1.0


class MiMoV2FlashSparseMoeBlock(Qwen3MoeSparseMoeBlock):
    pass


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    s_aux: torch.Tensor | None = None,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    if s_aux is not None:
        sinks = s_aux.reshape(1, -1, 1, 1).expand(query.shape[0], -1, query.shape[-2], -1)
        attn_weights = torch.cat([attn_weights, sinks], dim=-1)

    # The reference subtracts the maximum and performs softmax in the attention dtype.
    attn_weights = attn_weights - attn_weights.max(dim=-1, keepdim=True).values
    probs = F.softmax(attn_weights, dim=-1, dtype=attn_weights.dtype)
    if s_aux is not None:
        probs = probs[..., :-1]
    attn_weights = nn.functional.dropout(probs, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


class MiMoV2FlashAttention(nn.Module):
    """Full and sliding-window attention with partial RoPE and optional sink logits."""

    def __init__(self, config: MiMoV2FlashConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.is_causal = True
        self.attention_dropout = config.attention_dropout

        if self.layer_type == "sliding_attention":
            self.head_dim = config.swa_head_dim
            self.v_head_dim = config.swa_v_head_dim
            self.num_attention_heads = config.swa_num_attention_heads
            self.num_key_value_heads = config.swa_num_key_value_heads
            self.sliding_window = config.sliding_window
        else:
            self.head_dim = config.head_dim
            self.v_head_dim = config.v_head_dim
            self.num_attention_heads = config.num_attention_heads
            self.num_key_value_heads = config.num_key_value_heads
            self.sliding_window = None

        self.num_heads = self.num_attention_heads
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        rope_parameters = config.rope_parameters[self.layer_type]
        self.rope_dim = int(self.head_dim * rope_parameters.get("partial_rotary_factor", 1.0))

        self.q_proj = nn.Linear(
            config.hidden_size, self.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.v_head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(self.num_attention_heads * self.v_head_dim, config.hidden_size, bias=False)
        self.v_scale = config.attention_value_scale

        has_sink = (self.layer_type == "sliding_attention" and config.add_swa_attention_sink_bias) or (
            self.layer_type == "full_attention" and config.add_full_attention_sink_bias
        )
        self.attention_sink_bias = (
            nn.Parameter(torch.empty(config.num_attention_heads), requires_grad=False) if has_sink else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        qk_hidden_shape = (*input_shape, -1, self.head_dim)
        v_hidden_shape = (*input_shape, -1, self.v_head_dim)

        query_states = self.q_proj(hidden_states).view(qk_hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(qk_hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(v_hidden_shape).transpose(1, 2)
        if self.v_scale is not None:
            value_states = value_states * self.v_scale

        cos, sin = position_embeddings
        query_rope, query_nope = query_states.split([self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
        key_rope, key_nope = key_states.split([self.rope_dim, self.head_dim - self.rope_dim], dim=-1)
        query_rope, key_rope = apply_rotary_pos_emb(query_rope, key_rope, cos, sin)
        query_states = torch.cat([query_rope, query_nope], dim=-1)
        key_states = torch.cat([key_rope, key_nope], dim=-1)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            s_aux=self.attention_sink_bias,
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


class MiMoV2FlashDecoderLayer(Glm4MoeLiteDecoderLayer):
    def __init__(self, config: MiMoV2FlashConfig, layer_idx: int):
        nn.Module.__init__(self)
        self.hidden_size = config.hidden_size
        self.self_attn = MiMoV2FlashAttention(config, layer_idx)
        self.mlp = (
            MiMoV2FlashSparseMoeBlock(config)
            if config.mlp_layer_types[layer_idx] == "sparse"
            else MiMoV2FlashMLP(config)
        )
        self.input_layernorm = MiMoV2FlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = MiMoV2FlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class MiMoV2FlashPreTrainedModel(Qwen2MoePreTrainedModel):
    _supports_sdpa = False
    _supports_flex_attn = False
    _compatible_flash_implementations = ["kernels-community/vllm-flash-attn3", "flash_attention_4"]
    _keep_in_fp32_modules_strict = ["e_score_correction_bias"]
    _keys_to_ignore_on_load_unexpected = [r"model\.mtp\..*"]

    @torch.no_grad()
    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, MiMoV2FlashExperts):
            init.normal_(module.gate_up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, MiMoV2FlashTopKRouter):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, MiMoV2FlashAttention) and module.attention_sink_bias is not None:
            init.normal_(module.attention_sink_bias, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, MiMoV2FlashRotaryEmbedding):
            for layer_type in module.layer_types:
                rope_init_fn = module.compute_default_rope_parameters
                if module.rope_type[layer_type] != "default":
                    rope_init_fn = ROPE_INIT_FUNCTIONS[module.rope_type[layer_type]]
                inv_freq, _ = rope_init_fn(module.config, layer_type=layer_type)
                init.copy_(getattr(module, f"{layer_type}_inv_freq"), inv_freq)
                init.copy_(getattr(module, f"{layer_type}_original_inv_freq"), inv_freq)


class MiMoV2FlashModel(LagunaModel):
    pass


class MiMoV2FlashForCausalLM(LlamaForCausalLM):
    pass


__all__ = [
    "MiMoV2FlashConfig",
    "MiMoV2FlashForCausalLM",
    "MiMoV2FlashModel",
    "MiMoV2FlashPreTrainedModel",
]
