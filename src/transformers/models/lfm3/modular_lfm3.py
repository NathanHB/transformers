# Copyright 2026 The HuggingFace Team. All rights reserved.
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
from collections.abc import Callable

import torch
import torch.nn.functional as F
from huggingface_hub.dataclasses import strict
from torch import nn

from ... import initialization as init
from ...cache_utils import Cache, DynamicCache
from ...configuration_utils import PreTrainedConfig
from ...generation import GenerationMixin
from ...integrations import use_kernelized_func
from ...integrations.accelerate import force_accelerate_hooks
from ...masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from ...modeling_outputs import BaseModelOutputWithPast
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import (
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    torch_compilable_check,
)
from ...utils.generic import merge_with_config_defaults, no_inherit_decorator
from ...utils.import_utils import is_tracing
from ...utils.output_capturing import capture_outputs
from ..gemma3.modeling_gemma3 import Gemma3RotaryEmbedding
from ..lfm2.modeling_lfm2 import (
    Lfm2DecoderLayer,
    Lfm2ForCausalLM,
    Lfm2Model,
    Lfm2PreTrainedModel,
    Lfm2RMSNorm,
    Lfm2ShortConv,
    apply_mask_to_padding_states,
    causal_conv1d_fn,
    causal_conv1d_update,
    eager_attention_forward,
    rotate_half,
)
from ..lfm2_moe.modeling_lfm2_moe import Lfm2MoeMLP
from ..ministral.modeling_ministral import MinistralAttention
from .lfm3_conv import can_use_lfm3_conv, lfm3_causal_conv1d, lfm3_causal_conv1d_update


@auto_docstring(checkpoint="LiquidAI/LFM3-1.7B")
@strict
class Lfm3Config(PreTrainedConfig):
    r"""
    rope_parameters (`dict[str, RopeParameters]`, *optional*):
        RoPE parameters keyed by attention layer type, for example `{"full_attention": {"rope_type": "default",
        "rope_theta": 1000000.0, "partial_rotary_factor": 0.5}, "sliding_attention": {"rope_type": "default",
        "rope_theta": 10000.0}}`. `conv` layers do not use RoPE and have no entry. Full-attention layers rotate the
        first `partial_rotary_factor * head_dim` dimensions and leave the rest unrotated.
    conv_bias (`bool`, *optional*, defaults to `False`):
        Whether to use bias in the conv layers.
    conv_L_cache (`int`, *optional*, defaults to 7):
        L_cache dim in the conv layers.
    layer_types (`list[str]`, *optional*):
        Per-layer operator type, each one of `"full_attention"`, `"sliding_attention"` or `"conv"`. Defaults to the
        LFM3 pattern of a full-attention layer every fourth layer starting from the third, a sliding-attention layer
        in between, and gated short convolutions elsewhere.
    sliding_window (`int`, *optional*, defaults to 256):
        Sliding-window size of the `sliding_attention` layers.
    use_sandwich_norm (`bool`, *optional*, defaults to `True`):
        Whether to apply an RMSNorm to the operator and feed-forward outputs before they enter the residual stream.

    ```python
    >>> from transformers import Lfm3Model, Lfm3Config

    >>> # Initializing a LFM3 model
    >>> configuration = Lfm3Config()

    >>> # Initializing a model from the LFM3-1.7B style configuration
    >>> model = Lfm3Model(configuration)

    >>> # Accessing the model configuration
    >>> configuration = model.config
    ```
    """

    model_type = "lfm3"
    keys_to_ignore_at_inference = ["past_key_values"]
    default_theta = 1000000.0
    attribute_map = {"norm_eps": "rms_norm_eps"}

    vocab_size: int = 128_000
    hidden_size: int = 2048
    intermediate_size: int = 7680
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    max_position_embeddings: int = 262_144
    initializer_range: float = 0.02
    rms_norm_eps: float = 0.00001
    attention_dropout: float = 0.0
    use_cache: bool = True
    pad_token_id: int | None = 124_893
    bos_token_id: int | None = 124_894
    eos_token_id: int | list[int] | None = 124_900
    tie_word_embeddings: bool = True
    rope_parameters: dict | None = None
    conv_bias: bool = False
    conv_L_cache: int = 7
    layer_types: list[str] | None = None
    _attention_layer_types = ("full_attention", "sliding_attention")
    _rope_type_labels = _attention_layer_types
    head_dim: int | None = None
    sliding_window: int | None = 256
    use_sandwich_norm: bool = True

    def __post_init__(self, **kwargs):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.rope_parameters is None:
            self.rope_parameters = {
                "full_attention": {"rope_type": "default", "rope_theta": 1_000_000.0, "partial_rotary_factor": 0.5},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            }
        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if i % 4 == 2 else "sliding_attention" if i % 4 == 0 and i > 0 else "conv"
                for i in range(self.num_hidden_layers)
            ]
        self._rope_type_labels = tuple(
            layer_type for layer_type in self._attention_layer_types if layer_type in self.layer_types
        )

        super().__post_init__(**kwargs)

    def validate_architecture(self):
        """Part of ``@strict``-powered validation."""
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"`layer_types` has {len(self.layer_types)} entries but `num_hidden_layers` is {self.num_hidden_layers}."
            )
        allowed_layer_types = (*self._attention_layer_types, "conv")
        invalid_layer_types = [layer_type for layer_type in self.layer_types if layer_type not in allowed_layer_types]
        if invalid_layer_types:
            raise ValueError(f"`layer_types` entries must be one of {allowed_layer_types}; got {invalid_layer_types}.")
        if "sliding_attention" in self.layer_types and self.sliding_window is None:
            raise ValueError("`layer_types` has `sliding_attention` layers but `sliding_window` is None.")
        missing_rope = [
            layer_type
            for layer_type in self._attention_layer_types
            if layer_type in self.layer_types and layer_type not in self.rope_parameters
        ]
        if missing_rope:
            raise ValueError(f"`rope_parameters` has no entry for the {missing_rope} layers in `layer_types`.")
        for layer_type, rope_params in self.rope_parameters.items():
            if not isinstance(rope_params, dict):
                continue
            if (
                rope_params.get("rope_type", "default") in ("dynamic", "longrope")
                and rope_params.get("partial_rotary_factor", 1.0) < 1
            ):
                raise ValueError(
                    f"`{rope_params['rope_type']}` RoPE recomputes its frequencies during the forward pass over the "
                    f"rotated dimension only and cannot keep LFM3's partial rotation on `{layer_type}` layers."
                )


class Lfm3RMSNorm(Lfm2RMSNorm):
    pass


class Lfm3RotaryEmbedding(Gemma3RotaryEmbedding):
    """
    Rotary embedding per attention layer type. Partial RoPE keeps the frequency progression of the full head dimension
    and zeroes the tail instead of shrinking the rotated dimension.
    """

    def __init__(self, config: Lfm3Config, device=None):
        original_config = config
        config = copy.copy(config)
        config.rope_parameters = {**config.rope_parameters, "conv": None}
        super().__init__(config, device)
        self.config = original_config
        self.layer_types = sorted(set(original_config.layer_types) & set(original_config.rope_parameters))
        for layer_type in self.layer_types:
            if self.rope_type[layer_type] != "default":
                curr_inv_freq, curr_attention_scaling = self.compute_rope_parameters(
                    original_config, device, layer_type=layer_type
                )
                setattr(self, f"{layer_type}_inv_freq", nn.Buffer(curr_inv_freq, persistent=False))
                setattr(self, f"{layer_type}_original_inv_freq", nn.Buffer(curr_inv_freq.clone(), persistent=False))
                setattr(self, f"{layer_type}_attention_scaling", curr_attention_scaling)

    @staticmethod
    def compute_default_rope_parameters(
        config: Lfm3Config, device=None, layer_type: str | None = None, **kwargs
    ) -> tuple[torch.Tensor, float]:
        """Inverse frequencies for LFM3's zero-tail partial rotation."""
        base = config.rope_parameters[layer_type]["rope_theta"]
        partial_rotary_factor = config.rope_parameters[layer_type].get("partial_rotary_factor", 1.0)
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        rope_angles = int(partial_rotary_factor * dim) // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float) / dim))
        inv_freq = torch.cat((inv_freq, torch.zeros(dim // 2 - rope_angles, dtype=torch.float)))
        return inv_freq.to(device), 1.0

    @classmethod
    def compute_rope_parameters(
        cls, config: Lfm3Config, device=None, layer_type: str | None = None
    ) -> tuple[torch.Tensor, float]:
        """Compute scaled RoPE over the full head dimension, then truncate it to the rotated prefix."""
        rope_params = config.rope_parameters[layer_type]
        if rope_params["rope_type"] == "default":
            return cls.compute_default_rope_parameters(config, device, layer_type=layer_type)
        full_config = copy.copy(config)
        full_config.rope_parameters = {
            **config.rope_parameters,
            layer_type: {**rope_params, "partial_rotary_factor": 1.0},
        }
        inv_freq, attention_factor = ROPE_INIT_FUNCTIONS[rope_params["rope_type"]](
            full_config, device, layer_type=layer_type
        )
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        rope_angles = int(rope_params.get("partial_rotary_factor", 1.0) * dim) // 2
        inv_freq = torch.cat((inv_freq[:rope_angles], inv_freq.new_zeros(dim // 2 - rope_angles)))
        return inv_freq, attention_factor


class Lfm3MLP(Lfm2MoeMLP):
    pass


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Apply RoPE to the query and key tensors in float32, like the reference implementation."""
    cos = cos.unsqueeze(unsqueeze_dim).float()
    sin = sin.unsqueeze(unsqueeze_dim).float()
    q_embed = (q.float() * cos) + (rotate_half(q.float()) * sin)
    k_embed = (k.float() * cos) + (rotate_half(k.float()) * sin)
    return q_embed.to(q.dtype), k_embed.to(k.dtype)


@no_inherit_decorator
class Lfm3Attention(MinistralAttention):
    """Attention with QK RMSNorm, a sigmoid output gate per head, optional sliding window, and float32 RoPE."""

    def __init__(self, config: Lfm3Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_norm = Lfm3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Lfm3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.gate_proj = nn.Linear(config.hidden_size, config.num_attention_heads, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_norm(self.q_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(*hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(*hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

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
            dropout=0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )
        gate = torch.sigmoid(self.gate_proj(hidden_states)).unsqueeze(-1)
        attn_output = (attn_output * gate).reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


@use_kernelized_func([causal_conv1d_update, causal_conv1d_fn])
class Lfm3ShortConv(Lfm2ShortConv):
    """Gated short convolution with packed-document boundaries and a width-7 inference kernel."""

    @force_accelerate_hooks("conv")
    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_values: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        seq_idx: torch.IntTensor | None = None,
    ):
        seq_len = hidden_states.shape[1]

        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        BCx = self.in_proj(hidden_states).transpose(-1, -2)
        B, C, x = BCx.chunk(3, dim=-2)
        hidden_states = B * x
        if attention_mask is not None:
            # With `conv_bias` the projection makes the padded positions non-zero again.
            hidden_states = hidden_states * attention_mask[:, None, :].to(hidden_states.dtype)

        use_precomputed_states = past_key_values is not None and past_key_values.has_previous_state(self.layer_idx)
        use_kernels = 2 <= self.conv_kernel_size <= 4
        use_wide_kernel = can_use_lfm3_conv(hidden_states, self.conv.weight)

        if use_precomputed_states and seq_len == 1 and not past_key_values.layers[self.layer_idx].record_past:
            conv_state = past_key_values.layers[self.layer_idx].conv_states[0]
            if use_wide_kernel and conv_state.shape[-1] in (6, 7):
                hidden_states = lfm3_causal_conv1d_update(
                    hidden_states, conv_state, self.conv.weight.squeeze(1), self.conv.bias
                )
            elif use_kernels:
                hidden_states = causal_conv1d_update(
                    hidden_states, conv_state, self.conv.weight.squeeze(1), self.conv.bias
                )
            else:
                hidden_states = torch.cat([conv_state, hidden_states], dim=-1)
                conv_state.copy_(hidden_states[:, :, -conv_state.shape[-1] :])
                hidden_states = self._conv(hidden_states)[:, :, -seq_len:]
        else:
            if past_key_values is not None and seq_idx is not None:
                # Only the last document (after any positional left padding) may enter the cached window.
                last_document = (seq_idx == seq_idx[:, -1:])[:, None].to(hidden_states.dtype)
                past_key_values.update_conv_state(
                    hidden_states * last_document, self.layer_idx, conv_kernel_size=self.conv_kernel_size
                )
            elif past_key_values is not None:
                hidden_states = past_key_values.update_conv_state(
                    hidden_states, self.layer_idx, conv_kernel_size=self.conv_kernel_size
                )

            if use_wide_kernel:
                hidden_states = lfm3_causal_conv1d(hidden_states, self.conv.weight.squeeze(1), self.conv.bias, seq_idx)
            elif seq_idx is not None:
                hidden_states = self._segmented_conv(hidden_states, seq_idx)
            elif use_kernels:
                hidden_states = causal_conv1d_fn(hidden_states, self.conv.weight.squeeze(1), self.conv.bias)
            else:
                hidden_states = self._conv(hidden_states)

            # Drop the additional previous states.
            if past_key_values is not None:
                hidden_states = hidden_states[:, :, -seq_len:]

        y = C * hidden_states
        y = y.transpose(-1, -2).contiguous()
        y = self.out_proj(y)
        return y

    def _conv(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Causal depthwise convolution in PyTorch."""
        conv_out = self.conv(hidden_states.to(self.conv.weight.dtype))[..., : hidden_states.shape[-1]]
        return conv_out.to(hidden_states.dtype)

    def _segmented_conv(self, hidden_states: torch.Tensor, seq_idx: torch.Tensor) -> torch.Tensor:
        """Causal depthwise convolution that only reads positions sharing the current token's document index."""
        kernel_size = self.conv_kernel_size
        seq_idx = F.pad(seq_idx, (hidden_states.shape[-1] - seq_idx.shape[-1] + kernel_size - 1, 0), value=-1)
        windows = F.pad(hidden_states, (kernel_size - 1, 0)).unfold(-1, kernel_size, 1)
        seq_idx_windows = seq_idx.unfold(-1, kernel_size, 1)
        same_document = (seq_idx_windows == seq_idx_windows[..., -1:]).unsqueeze(1)
        conv_out = torch.einsum("bdtk,dk->bdt", windows * same_document.to(windows.dtype), self.conv.weight.squeeze(1))
        if self.bias:
            conv_out = conv_out + self.conv.bias[None, :, None]
        return conv_out.to(hidden_states.dtype)


class Lfm3DecoderLayer(Lfm2DecoderLayer):
    def __init__(self, config: Lfm3Config, layer_idx: int):
        super().__init__(config, layer_idx)
        self.is_attention_layer = config.layer_types[layer_idx] in config._attention_layer_types
        self.use_sandwich_norm = config.use_sandwich_norm
        self.operator_norm = Lfm3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn_norm = Lfm3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.use_sandwich_norm:
            self.post_operator_norm = Lfm3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.post_ffn_norm = Lfm3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        seq_idx: torch.IntTensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if self.is_attention_layer:
            hidden_states, _ = self.self_attn(
                hidden_states=self.operator_norm(hidden_states),
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )
        else:
            hidden_states = self.conv(
                hidden_states=self.operator_norm(hidden_states),
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                seq_idx=seq_idx,
            )
        if self.use_sandwich_norm:
            hidden_states = self.post_operator_norm(hidden_states)
        hidden_states = hidden_states + residual

        ffn_out = self.feed_forward(self.ffn_norm(hidden_states))
        if self.use_sandwich_norm:
            ffn_out = self.post_ffn_norm(ffn_out)
        hidden_states = hidden_states + ffn_out

        return hidden_states


def create_masks_by_layer_type(
    config: PreTrainedConfig,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    past_key_values: Cache | None,
    position_ids: torch.Tensor | None = None,
) -> dict:
    """Create each mask with a layer index of its own type, including when leading layers are convolutions."""
    config = config.get_text_config()
    mask_kwargs = {
        "config": config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
    }
    layer_types, causal_mask_mapping = config.layer_types, {}
    if "full_attention" in layer_types:
        layer_idx = layer_types.index("full_attention")
        causal_mask_mapping["full_attention"] = create_causal_mask(**mask_kwargs, layer_idx=layer_idx)
    if "sliding_attention" in layer_types:
        layer_idx = layer_types.index("sliding_attention")
        causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(
            **mask_kwargs, layer_idx=layer_idx
        )
    if "conv" in layer_types:
        causal_mask_mapping["conv"] = create_recurrent_attention_mask(**mask_kwargs)
    return causal_mask_mapping


class Lfm3PreTrainedModel(Lfm2PreTrainedModel):
    @torch.no_grad()
    def _init_weights(self, module):
        PreTrainedModel._init_weights(self, module)
        if isinstance(module, Lfm3RotaryEmbedding):
            for layer_type in module.layer_types:
                curr_inv_freq, _ = module.compute_rope_parameters(module.config, layer_type=layer_type)
                init.copy_(getattr(module, f"{layer_type}_inv_freq"), curr_inv_freq)
                init.copy_(getattr(module, f"{layer_type}_original_inv_freq"), curr_inv_freq)

    @staticmethod
    def create_masks_for_generate(
        config: PreTrainedConfig,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None,
        position_ids: torch.Tensor | None = None,
        **kwargs,
    ) -> dict:
        return create_masks_by_layer_type(config, inputs_embeds, attention_mask, past_key_values, position_ids)


def packed_under_padding(position_ids: torch.Tensor, padding_mask: torch.Tensor, filled) -> torch.Tensor:
    """Return whether kept documents restart under padding, which attention padding alone cannot isolate."""
    restarts = torch.diff(position_ids, prepend=position_ids[:, :1] - 1, dim=-1) != 1
    valid = padding_mask[:, -restarts.shape[-1] :].bool()
    packed = restarts[:, 1:] & valid[:, 1:] & valid[:, :-1]
    if filled:
        # A row whose cached tokens are all padding has no document to pack against.
        cached = padding_mask[:, : padding_mask.shape[-1] - restarts.shape[-1]]
        cached_valid = cached.bool().any(-1, keepdim=True) if cached.shape[-1] else torch.ones_like(valid[:, :1])
        packed = packed | (valid[:, :1] & (position_ids[:, :1] == 0) & cached_valid)
    return packed


class Lfm3Model(Lfm2Model):
    """LFM3 model with per-type masks and rotary embeddings, and packed-document convolution resets."""

    def __init__(self, config: Lfm3Config):
        super().__init__(config)
        self.embedding_norm = Lfm3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        r"""
        attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)` or `dict`, *optional*):
            Mask to avoid performing attention on padding token indices (1 keeps a token, 0 masks it), or the mask
            dict of `create_masks_for_generate`. A mask dict is used as given: `generate` refuses packed
            `position_ids` before its prefill.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        # `seq_idx` is a shared kwarg (`DataCollatorWithFlattening(return_seq_idx=True)`, read by Lfm2); LFM3 derives
        # the documents from the restarting `position_ids` that come with it.
        if kwargs.pop("seq_idx", None) is not None and position_ids is None:
            raise ValueError("Pass packed documents as `position_ids` restarting at 0; LFM3 does not read `seq_idx`")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        filled = past_key_values is not None and (
            past_key_values.get_seq_length() > 0
            if any(t != "conv" for t in self.config.layer_types)
            else past_key_values.has_previous_state()
        )
        packed_cache = getattr(past_key_values, "lfm3_packed", None)
        if isinstance(packed_cache, torch.Tensor) or packed_cache:
            # Reset layers have no history to mix. Ordinary caches carry a Python `False` and skip this.
            packed_message = (
                "A cache filled by a packed-document forward cannot be continued: its attention spans the documents"
            )
            packed_cache = packed_cache & filled if isinstance(packed_cache, torch.Tensor) else filled
            if isinstance(packed_cache, torch.Tensor):
                torch_compilable_check(~packed_cache, packed_message)
                if not is_tracing(packed_cache):
                    past_key_values.lfm3_packed = bool(packed_cache)
            elif packed_cache:
                raise ValueError(packed_message)
            else:
                past_key_values.lfm3_packed = False

        # Explicit positions can describe packing; drop the all-ones mask so the mask utilities detect it.
        explicit_positions = position_ids is not None and inputs_embeds.shape[1] > 1
        if (
            explicit_positions
            and isinstance(attention_mask, torch.Tensor)
            and attention_mask.ndim == 2
            and not is_tracing(position_ids)
            and bool(attention_mask.all())
        ):
            attention_mask = None
        seq_idx = None
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)
        elif explicit_positions and not isinstance(attention_mask, dict):
            # A mask dict comes from `generate`, which refused packing before its prefill.
            if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
                if not is_tracing(position_ids):
                    torch_compilable_check(
                        ~packed_under_padding(position_ids, attention_mask, filled),
                        "Packed documents (`position_ids` restarting) cannot be combined with an attention mask: "
                        "attention would not isolate the documents. Pass `attention_mask=None` without a static cache.",
                    )
            else:
                restarts = torch.diff(position_ids, prepend=position_ids[:, :1] - 1, dim=-1) != 1
                document_ids = restarts.cumsum(-1)
                if is_tracing(position_ids) or bool((document_ids[..., -1] > 0).any()):
                    seq_idx = document_ids.to(torch.int32)
                # Packed documents are prefilled in one forward on an empty cache and their cache is never continued.
                if filled:
                    torch_compilable_check(
                        (~restarts[:, 1:]).all() & (position_ids[:, 0] != 0).all(),
                        "Packed documents must be prefilled in one forward; the cache already holds tokens",
                    )
                    # Ordinary continuation must retain the convolution window from the cached document.
                    seq_idx = None
                if attention_mask is None:
                    packed = (document_ids[..., -1] > 0).any()
                else:
                    steps = torch.diff(position_ids, dim=-1)
                    packed = ((steps != 1) & ~((steps == 0) & (position_ids[:, :-1] == 0))).any()
                if past_key_values is not None:
                    past_key_values.lfm3_packed = packed if is_tracing(position_ids) else bool(packed)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            # The mask utilities only isolate packed documents without a cache, and an empty cache adds nothing.
            layer_types = self.config.layer_types
            if seq_idx is not None and past_key_values is not None:
                attention_layer = next((i for i, t in enumerate(layer_types) if t != "conv"), None)
                if attention_layer is not None and past_key_values.get_seq_length(attention_layer) == 0:
                    if past_key_values.is_compileable:
                        torch_compilable_check(
                            ~packed,
                            "Packed documents, or left padding without an attention mask, cannot be prefilled into a "
                            "static cache: its masks are sized by the cache. Pass the padding as `attention_mask`, or "
                            "use a `DynamicCache` for packed documents",
                        )
                    else:
                        mask_kwargs["past_key_values"] = None
            causal_mask_mapping = create_masks_by_layer_type(**mask_kwargs)

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.rotary_emb(hidden_states, position_ids=position_ids, layer_type=layer_type)
            for layer_type in self.rotary_emb.layer_types
        }

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            layer_type = self.config.layer_types[i]
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[layer_type],
                position_embeddings=position_embeddings.get(layer_type),
                position_ids=position_ids,
                past_key_values=past_key_values,
                seq_idx=seq_idx,
                **kwargs,
            )

        hidden_states = self.embedding_norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


def reject_packed_generation(config: PreTrainedConfig, input_ids, generation_config, model_kwargs, is_first_iteration):
    """Reject packed prompts before generation writes a cache whose attention would span documents."""
    position_ids, attention_mask = model_kwargs.get("position_ids"), model_kwargs.get("attention_mask")
    cache = model_kwargs.get("past_key_values")
    if cache is None or position_ids is None or position_ids.ndim != 2:
        return
    if attention_mask is not None and attention_mask.ndim != 2:
        return
    has_attention = any(t != "conv" for t in config.get_text_config().layer_types)
    filled = bool(cache.get_seq_length() > 0 if has_attention else cache.has_previous_state())
    inputs_embeds = model_kwargs.get("inputs_embeds") if is_first_iteration else None
    length = input_ids.shape[1] if inputs_embeds is None else inputs_embeds.shape[1]
    if generation_config.prefill_chunk_size is not None:
        position_ids = position_ids[:, :length]
    else:
        if filled and has_attention:
            mask_length = getattr(generation_config, "_mask_length", -1)
            if attention_mask is not None:
                mask_length = attention_mask.shape[1]
            if inputs_embeds is not None or mask_length == length:
                length -= int(cache.get_seq_length())
        position_ids = position_ids[:, position_ids.shape[1] - length :]
    if attention_mask is None:
        attention_mask = torch.ones_like(position_ids)
    if bool(packed_under_padding(position_ids, attention_mask, filled).any()):
        raise ValueError(
            "`generate` cannot decode packed documents (`position_ids` restarting, or starting at 0 on a cache that "
            "holds tokens): attention would span them. Generate each document in its own row of a left-padded batch."
        )


class Lfm3ForCausalLM(Lfm2ForCausalLM):
    @can_return_tuple
    @auto_docstring
    def forward(self, **super_kwargs):
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, Lfm3ForCausalLM

        >>> model = Lfm3ForCausalLM.from_pretrained("LiquidAI/LFM3-1.7B")
        >>> tokenizer = AutoTokenizer.from_pretrained("LiquidAI/LFM3-1.7B")

        >>> inputs = tokenizer.apply_chat_template(
        ...     [{"role": "user", "content": "What is C. elegans?"}],
        ...     add_generation_prompt=True,
        ...     return_tensors="pt",
        ...     return_dict=True,
        ... )
        >>> generate_ids = model.generate(**inputs, max_new_tokens=64)
        >>> tokenizer.decode(generate_ids[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        ```
        """
        super().forward(**super_kwargs)

    def _prefill(self, input_ids, generation_config, model_kwargs, is_first_iteration=True):
        # Check once before the first forward: checking per chunk would leave earlier chunks in the cache.
        reject_packed_generation(self.config, input_ids, generation_config, model_kwargs, is_first_iteration)
        return GenerationMixin._prefill(
            self, input_ids, generation_config, model_kwargs, is_first_iteration=is_first_iteration
        )


__all__ = ["Lfm3Config", "Lfm3ForCausalLM", "Lfm3Model", "Lfm3PreTrainedModel"]
