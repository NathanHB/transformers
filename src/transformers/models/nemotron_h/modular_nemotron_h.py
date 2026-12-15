# Copyright 2025 NVIDIA CORPORATION and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch Nemotron-H model."""

import math

import torch
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...configuration_utils import PretrainedConfig
from ...generation import GenerationMixin
from ...integrations import use_experts_implementation
from ...masking_utils import create_causal_mask
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, is_torchdynamo_compiling
from ...utils.generic import merge_with_config_defaults
from ...utils.output_capturing import capture_outputs
from ..bamba.modeling_bamba import (
    BambaMixer,
    BambaPreTrainedModel,
    HybridMambaAttentionDynamicCache,
)
from ..deepseek_v2.modeling_deepseek_v2 import DeepseekV2Experts
from ..deepseek_v3.modeling_deepseek_v3 import DeepseekV3MoE, DeepseekV3TopkRouter
from ..falcon_h1.modeling_falcon_h1 import FalconH1RMSNormGated
from ..helium.modeling_helium import HeliumRMSNorm
from ..jamba.modeling_jamba import JambaAttention, JambaModel
from ..llama.modeling_llama import LlamaForCausalLM
from ..nemotron.modeling_nemotron import NemotronMLP


_DEFAULT_LAYER_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
_LAYER_TYPES = {"M": "mamba", "*": "attention", "-": "mlp", "E": "moe"}
_DEFAULT_LAYER_TYPES = tuple(_LAYER_TYPES[char] for char in _DEFAULT_LAYER_PATTERN)


def apply_mask_to_padding_states(hidden_states, attention_mask):
    if attention_mask is not None and attention_mask.shape[1] > 1:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
    return hidden_states


class NemotronHConfig(PretrainedConfig):
    r"""
    Configuration for [`NemotronHModel`], using the architecture of
    [nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16).

    Args:
        vocab_size (`int`, *optional*, defaults to 131072):
            Vocabulary size of the model.
        hidden_size (`int`, *optional*, defaults to 2688):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 1856):
            Dimension of the dense MLP.
        num_hidden_layers (`int`, *optional*, defaults to 52):
            Number of hybrid blocks.
        layer_types (`list[str]`, *optional*):
            Type of each block. Valid values are `"mamba"`, `"attention"`, `"mlp"`, and `"moe"`.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention query heads.
        num_key_value_heads (`int`, *optional*, defaults to 2):
            Number of attention key and value heads.
        head_dim (`int`, *optional*, defaults to 128):
            Dimension of each attention head.
        hidden_act (`str`, *optional*, defaults to `"relu2"`):
            Activation used by dense and expert MLPs.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether attention projections use biases.
        mlp_bias (`bool`, *optional*, defaults to `False`):
            Whether MLP projections use biases.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout probability for attention probabilities.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weights.
        rms_norm_eps (`float`, *optional*, defaults to 1e-5):
            Epsilon used by RMS normalization layers.
        residual_in_fp32 (`bool`, *optional*, defaults to `False`):
            Whether residual connections are computed in float32.
        rescale_prenorm_residual (`bool`, *optional*, defaults to `True`):
            Whether to rescale Mamba output projections at initialization.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model returns and uses caches.
        num_logits_to_keep (`int`, *optional*, defaults to 1):
            Number of logits computed during generation.
        max_position_embeddings (`int`, *optional*, defaults to 262144):
            Maximum cached sequence length.
        mamba_n_heads (`int`, *optional*, defaults to 64):
            Number of Mamba2 heads.
        mamba_d_head (`int`, *optional*, defaults to 64):
            Dimension of each Mamba2 head.
        mamba_n_groups (`int`, *optional*, defaults to 8):
            Number of Mamba2 parameter groups.
        mamba_d_state (`int`, *optional*, defaults to 128):
            Dimension of the Mamba2 state.
        mamba_d_conv (`int`, *optional*, defaults to 4):
            Mamba2 convolution kernel size.
        mamba_chunk_size (`int`, *optional*, defaults to 128):
            Sequence chunk size used by the Mamba2 scan.
        mamba_conv_bias (`bool`, *optional*, defaults to `True`):
            Whether the Mamba2 convolution uses a bias.
        mamba_proj_bias (`bool`, *optional*, defaults to `False`):
            Whether Mamba2 input and output projections use biases.
        mamba_hidden_act (`str`, *optional*, defaults to `"silu"`):
            Activation used by the Mamba2 convolution.
        mamba_ssm_cache_dtype (`str`, *optional*, defaults to `"float32"`):
            Dtype of the recurrent state cache.
        time_step_min (`float`, *optional*, defaults to 0.001):
            Minimum time step used to initialize the Mamba2 bias.
        time_step_max (`float`, *optional*, defaults to 0.1):
            Maximum time step used to initialize the Mamba2 bias.
        time_step_floor (`float`, *optional*, defaults to 0.0001):
            Minimum time step used during initialization.
        time_step_limit (`tuple`, *optional*, defaults to `(0.0, inf)`):
            Limits applied to the Mamba2 time step.
        n_routed_experts (`int`, *optional*, defaults to 128):
            Number of routed experts in each MoE block.
        moe_intermediate_size (`int`, *optional*, defaults to 1856):
            Intermediate size of each routed expert.
        moe_shared_expert_intermediate_size (`int`, *optional*, defaults to 3712):
            Intermediate size of the shared expert.
        num_experts_per_tok (`int`, *optional*, defaults to 6):
            Number of routed experts selected per token.
        routed_scaling_factor (`float`, *optional*, defaults to 2.5):
            Scale applied to routed expert weights.
        n_group (`int`, *optional*, defaults to 1):
            Number of expert routing groups.
        topk_group (`int`, *optional*, defaults to 1):
            Number of routing groups selected per token.
        norm_topk_prob (`bool`, *optional*, defaults to `True`):
            Whether selected expert probabilities are normalized.
        pad_token_id (`int`, *optional*, defaults to 0):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 1):
            Beginning-of-sequence token id.
        eos_token_id (`int`, *optional*, defaults to 2):
            End-of-sequence token id.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether input and output embeddings are tied.
    """

    model_type = "nemotron_h"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=131072,
        hidden_size=2688,
        intermediate_size=1856,
        num_hidden_layers=52,
        layer_types=_DEFAULT_LAYER_TYPES,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        hidden_act="relu2",
        attention_bias=False,
        mlp_bias=False,
        attention_dropout=0.0,
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        residual_in_fp32=False,
        rescale_prenorm_residual=True,
        use_cache=True,
        num_logits_to_keep=1,
        max_position_embeddings=262144,
        mamba_n_heads=64,
        mamba_d_head=64,
        mamba_n_groups=8,
        mamba_d_state=128,
        mamba_d_conv=4,
        mamba_chunk_size=128,
        mamba_conv_bias=True,
        mamba_proj_bias=False,
        mamba_hidden_act="silu",
        mamba_ssm_cache_dtype="float32",
        time_step_min=0.001,
        time_step_max=0.1,
        time_step_floor=0.0001,
        time_step_limit=(0.0, float("inf")),
        n_routed_experts=128,
        moe_intermediate_size=1856,
        moe_shared_expert_intermediate_size=3712,
        num_experts_per_tok=6,
        routed_scaling_factor=2.5,
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        **kwargs,
    ):
        if layer_types is _DEFAULT_LAYER_TYPES and num_hidden_layers != len(_DEFAULT_LAYER_TYPES):
            repeats = (num_hidden_layers + len(_DEFAULT_LAYER_TYPES) - 1) // len(_DEFAULT_LAYER_TYPES)
            layer_types = (layer_types * repeats)[:num_hidden_layers]
        if len(layer_types) != num_hidden_layers or any(
            layer_type not in _LAYER_TYPES.values() for layer_type in layer_types
        ):
            raise ValueError("layer_types must contain one of 'mamba', 'attention', 'mlp', 'moe' per layer")

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.layer_types = list(layer_types)
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.residual_in_fp32 = residual_in_fp32
        self.rescale_prenorm_residual = rescale_prenorm_residual
        self.use_cache = use_cache
        self.num_logits_to_keep = num_logits_to_keep
        self.max_position_embeddings = max_position_embeddings

        self.mamba_n_heads = mamba_n_heads
        self.mamba_d_head = mamba_d_head
        self.mamba_n_groups = mamba_n_groups
        self.mamba_d_state = mamba_d_state
        self.mamba_d_conv = mamba_d_conv
        self.mamba_chunk_size = mamba_chunk_size
        self.mamba_conv_bias = mamba_conv_bias
        self.mamba_proj_bias = mamba_proj_bias
        self.mamba_hidden_act = mamba_hidden_act
        self.mamba_ssm_cache_dtype = mamba_ssm_cache_dtype
        self.time_step_min = time_step_min
        self.time_step_max = time_step_max
        self.time_step_floor = time_step_floor
        self.time_step_limit = tuple(time_step_limit)

        self.n_routed_experts = n_routed_experts
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group
        self.norm_topk_prob = norm_topk_prob

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def layers_block_type(self):
        return self.layer_types

    @property
    def mamba_expand(self):
        return self.mamba_n_heads * self.mamba_d_head / self.hidden_size


class HybridMambaAttentionDynamicCache(HybridMambaAttentionDynamicCache):
    def __init__(self, config: NemotronHConfig, batch_size, dtype=torch.float16, device=None):
        self.layers_block_type = config.layer_types
        self.has_previous_state = False
        intermediate_size = config.mamba_n_heads * config.mamba_d_head
        conv_dim = intermediate_size + 2 * config.mamba_n_groups * config.mamba_d_state
        cache_dtype = getattr(torch, config.mamba_ssm_cache_dtype)
        self.conv_states = []
        self.ssm_states = []
        self.transformer_layers = []
        for i, layer_type in enumerate(config.layer_types):
            if layer_type == "mamba":
                self.conv_states.append(
                    torch.zeros(batch_size, conv_dim, config.mamba_d_conv, device=device, dtype=dtype)
                )
                self.ssm_states.append(
                    torch.zeros(
                        batch_size,
                        config.mamba_n_heads,
                        config.mamba_d_head,
                        config.mamba_d_state,
                        device=device,
                        dtype=cache_dtype,
                    )
                )
            else:
                self.conv_states.append(torch.tensor([[]] * batch_size, device=device))
                self.ssm_states.append(torch.tensor([[]] * batch_size, device=device))
                if layer_type == "attention":
                    self.transformer_layers.append(i)
        self.key_cache = [torch.tensor([[]] * batch_size, device=device) for _ in range(config.num_hidden_layers)]
        self.value_cache = [torch.tensor([[]] * batch_size, device=device) for _ in range(config.num_hidden_layers)]


class NemotronHAttention(JambaAttention):
    def __init__(self, config: NemotronHConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.q_proj = nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )


class NemotronHRMSNormGated(FalconH1RMSNormGated):
    def __init__(self, hidden_size, eps=1e-5, n_groups=1):
        super().__init__(hidden_size, eps=eps, n_groups=n_groups, norm_before_gate=False)
        self.norm_before_gate = False

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        is_2d = hidden_states.ndim == 2
        if gate is not None:
            hidden_states = hidden_states * nn.functional.silu(gate.to(torch.float32))
        if is_2d:
            batch_size, dim = hidden_states.shape
            seq_len = 1
        else:
            batch_size, seq_len, dim = hidden_states.shape
        hidden_states = hidden_states.to(torch.float32)
        hidden_states = hidden_states.view(batch_size, seq_len, self.n_groups, dim // self.n_groups)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight.view(self.n_groups, dim // self.n_groups) * hidden_states
        hidden_states = hidden_states.view(batch_size, seq_len, dim)
        if is_2d:
            hidden_states = hidden_states.squeeze(1)
        return hidden_states.to(input_dtype)


is_fast_path_available = False


class NemotronHMixer(BambaMixer):
    def __init__(self, config: NemotronHConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.activation = config.mamba_hidden_act
        self.act = ACT2FN[config.mamba_hidden_act]
        self.norm = NemotronHRMSNormGated(self.intermediate_size, eps=self.layer_norm_epsilon, n_groups=self.n_groups)

    def forward(
        self,
        hidden_states,
        cache_params=None,
        cache_position=None,
        attention_mask=None,
        seq_idx=None,
        **kwargs,
    ):
        if (
            cache_params is not None
            and cache_params.has_previous_state
            and hidden_states.shape[1] > 1
            and seq_idx is None
        ):
            outputs = []
            for index in range(hidden_states.shape[1]):
                outputs.append(
                    self.forward(
                        hidden_states[:, index : index + 1],
                        cache_params=cache_params,
                        cache_position=cache_position[index : index + 1],
                        attention_mask=None,
                    )
                )
            return torch.cat(outputs, dim=1)
        if is_fast_path_available and "cuda" in self.in_proj.weight.device.type and not is_torchdynamo_compiling():
            return self.cuda_kernels_forward(hidden_states, cache_params, cache_position, attention_mask, seq_idx)
        if seq_idx is not None:
            raise NotImplementedError("`seq_idx` support requires the Mamba2 and causal-conv1d fast paths")
        dtype = hidden_states.dtype
        if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
            hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
        return self.torch_forward(hidden_states, cache_params, cache_position, attention_mask)


class NemotronHRMSNorm(HeliumRMSNorm):
    pass


class NemotronHMLP(NemotronMLP):
    def __init__(self, config: NemotronHConfig, intermediate_size=None):
        super().__init__(config)
        if intermediate_size is not None and intermediate_size != self.intermediate_size:
            self.intermediate_size = intermediate_size
            self.up_proj = nn.Linear(self.hidden_size, intermediate_size, bias=config.mlp_bias)
            self.down_proj = nn.Linear(intermediate_size, self.hidden_size, bias=config.mlp_bias)


@use_experts_implementation(has_gate=False)
class NemotronHExperts(DeepseekV2Experts):
    """Non-gated routed experts stored as fused three-dimensional tensors."""

    def __init__(self, config: NemotronHConfig):
        super().__init__(config)
        del self.gate_up_proj
        self.up_proj = nn.Parameter(torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim))

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states, dtype=top_k_weights.dtype)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            current_hidden_states = self.act_fn(nn.functional.linear(current_state, self.up_proj[expert_idx]))
            current_hidden_states = nn.functional.linear(current_hidden_states, self.down_proj[expert_idx])
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states)

        return final_hidden_states.to(hidden_states.dtype)


class NemotronHTopkRouter(DeepseekV3TopkRouter):
    pass


class NemotronHMoE(DeepseekV3MoE):
    def __init__(self, config: NemotronHConfig):
        super().__init__(config)
        self.experts = NemotronHExperts(config)
        self.gate = NemotronHTopkRouter(config)
        self.shared_experts = NemotronHMLP(config, intermediate_size=config.moe_shared_expert_intermediate_size)


class NemotronHBlock(GradientCheckpointingLayer):
    def __init__(self, config: NemotronHConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.residual_in_fp32 = config.residual_in_fp32
        self.norm = NemotronHRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.layer_type == "mamba":
            self.mixer = NemotronHMixer(config, layer_idx)
        elif self.layer_type == "attention":
            self.mixer = NemotronHAttention(config, layer_idx)
        elif self.layer_type == "mlp":
            self.mixer = NemotronHMLP(config)
        elif self.layer_type == "moe":
            self.mixer = NemotronHMoE(config)
        else:
            raise ValueError(f"Invalid layer type: {self.layer_type}")

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        cache_position=None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.norm(hidden_states.to(dtype=self.norm.weight.dtype))
        if self.residual_in_fp32:
            residual = residual.to(torch.float32)

        if self.layer_type == "mamba":
            hidden_states = self.mixer(
                hidden_states,
                cache_params=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
            )
        elif self.layer_type == "attention":
            hidden_states, _ = self.mixer(
                hidden_states,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                **kwargs,
            )
        else:
            hidden_states = self.mixer(hidden_states)

        return residual + hidden_states


@auto_docstring
class NemotronHPreTrainedModel(BambaPreTrainedModel):
    config: NemotronHConfig
    _no_split_modules = ["NemotronHBlock"]
    _can_record_outputs = {
        "hidden_states": NemotronHBlock,
        "attentions": NemotronHAttention,
    }
    _keep_in_fp32_modules_strict = ["e_score_correction_bias"]

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, NemotronHMixer):
            dt = torch.exp(
                torch.rand(module.num_heads, device=module.dt_bias.device, dtype=torch.float32)
                * (math.log(self.config.time_step_max) - math.log(self.config.time_step_min))
                + math.log(self.config.time_step_min)
            ).clamp(min=self.config.time_step_floor)
            inv_dt = dt + torch.log(-torch.expm1(-dt))
            init.copy_(module.dt_bias, inv_dt)
            init.copy_(module.A_log, torch.log(torch.arange(1, module.num_heads + 1)))
            init.ones_(module.D)
            if self.config.rescale_prenorm_residual and not getattr(
                module.out_proj.weight, "_is_hf_initialized", False
            ):
                init.kaiming_uniform_(module.out_proj.weight, a=math.sqrt(5))
                module.out_proj.weight /= math.sqrt(self.config.num_hidden_layers)
        elif isinstance(module, NemotronHTopkRouter):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, NemotronHExperts):
            init.normal_(module.up_proj, mean=0.0, std=self.config.initializer_range)
            init.normal_(module.down_proj, mean=0.0, std=self.config.initializer_range)


@auto_docstring
class NemotronHModel(JambaModel):
    def __init__(self, config: NemotronHConfig):
        global ALL_DECODER_LAYER_TYPES
        ALL_DECODER_LAYER_TYPES = {
            "mamba": NemotronHBlock,
            "attention": NemotronHBlock,
            "mlp": NemotronHBlock,
            "moe": NemotronHBlock,
        }
        super().__init__(config)
        self.norm = NemotronHRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        del self.final_layernorm
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        cache_position=None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = HybridMambaAttentionDynamicCache(
                config=self.config,
                batch_size=inputs_embeds.shape[0],
                dtype=inputs_embeds.dtype,
                device=inputs_embeds.device,
            )
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )
        mamba_mask = self._update_mamba_mask(attention_mask, cache_position)
        hidden_states = inputs_embeds
        for layer in self.layers:
            layer_mask = mamba_mask if layer.layer_type == "mamba" else causal_mask
            hidden_states = layer(
                hidden_states,
                attention_mask=layer_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        if past_key_values and not past_key_values.has_previous_state:
            past_key_values.has_previous_state = True

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class NemotronHForCausalLM(LlamaForCausalLM):
    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        cache_position=None,
        logits_to_keep=0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        ```python
        >>> from transformers import AutoTokenizer, NemotronHForCausalLM

        >>> model = NemotronHForCausalLM.from_pretrained("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16")
        >>> tokenizer = AutoTokenizer.from_pretrained("nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16")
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
        logits = self.lm_head(hidden_states[:, slice_indices, :].to(self.lm_head.weight.dtype)).float()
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

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        is_first_iteration=False,
        **kwargs,
    ):
        if past_key_values is None:
            past_key_values = HybridMambaAttentionDynamicCache(
                self.config, input_ids.shape[0], self.dtype, device=self.device
            )
        kwargs["logits_to_keep"] = self.config.num_logits_to_keep
        return GenerationMixin.prepare_inputs_for_generation(
            self,
            input_ids,
            past_key_values=past_key_values,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            position_ids=position_ids,
            use_cache=use_cache,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )


__all__ = ["NemotronHConfig", "NemotronHPreTrainedModel", "NemotronHModel", "NemotronHForCausalLM"]
