# Copyright 2025 NVIDIA and the HuggingFace Inc. team. All rights reserved.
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
import re

import torch
from torch import nn

from ... import initialization as init
from ...activations import ACT2FN
from ...configuration_utils import PreTrainedConfig
from ...generation import GenerationMixin
from ...integrations import lazy_load_kernel, use_experts_implementation
from ...masking_utils import create_causal_mask
from ...modeling_layers import GradientCheckpointingLayer
from ...modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from ...modeling_utils import PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, is_torchdynamo_compiling, logging
from ...utils.generic import merge_with_config_defaults
from ...utils.import_utils import resolve_internal_import
from ...utils.output_capturing import capture_outputs
from ..bamba.modeling_bamba import HybridMambaAttentionDynamicCache
from ..deepseek_v3.modeling_deepseek_v3 import DeepseekV3MoE, DeepseekV3TopkRouter
from ..helium.modeling_helium import HeliumRMSNorm
from ..jamba.modeling_jamba import JambaAttention
from ..mamba2.modeling_mamba2 import Mamba2Mixer, MambaRMSNormGated
from ..nemotron.modeling_nemotron import NemotronMLP


logger = logging.get_logger(__name__)

_DEFAULT_HYBRID_OVERRIDE_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"


class NemotronHConfig(PreTrainedConfig):
    r"""
    Configuration for [`NemotronHModel`], a hybrid Mamba-2, attention, and mixture-of-experts decoder.
    See [nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16).

    Args:
        vocab_size (`int`, *optional*, defaults to 131072):
            Vocabulary size of the model.
        hidden_size (`int`, *optional*, defaults to 2688):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 1856):
            Dimension of the dense MLP layers.
        num_hidden_layers (`int`, *optional*, defaults to 52):
            Number of decoder blocks.
        hybrid_override_pattern (`str`, *optional*):
            Block layout. `M` denotes Mamba-2, `*` attention, `E` MoE, and `-` a dense MLP.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads.
        num_key_value_heads (`int`, *optional*, defaults to 2):
            Number of key and value heads.
        head_dim (`int`, *optional*, defaults to 128):
            Dimension of each attention head.
        mlp_hidden_act (`str`, *optional*, defaults to `"relu2"`):
            Activation used by dense and expert MLPs.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether attention projections have biases.
        mlp_bias (`bool`, *optional*, defaults to `False`):
            Whether dense and expert projections have biases.
        use_bias (`bool`, *optional*, defaults to `False`):
            Whether Mamba input and output projections have biases.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation used to initialize weights.
        rms_norm_eps (`float`, *optional*, defaults to 1e-5):
            Epsilon used by normalization layers.
        residual_in_fp32 (`bool`, *optional*, defaults to `False`):
            Whether residual connections are computed in float32.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model returns and uses recurrent and key-value caches.
        num_logits_to_keep (`int`, *optional*, defaults to 1):
            Number of logits computed at each generation step.
        max_position_embeddings (`int`, *optional*, defaults to 262144):
            Maximum sequence length supported by the model.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout probability for attention probabilities.
        ssm_state_size (`int`, *optional*, defaults to 128):
            Dimension of each Mamba state.
        mamba_num_heads (`int`, *optional*, defaults to 64):
            Number of Mamba heads.
        n_groups (`int`, *optional*, defaults to 8):
            Number of Mamba parameter and normalization groups.
        mamba_head_dim (`int`, *optional*, defaults to 64):
            Dimension of each Mamba head.
        conv_kernel (`int`, *optional*, defaults to 4):
            Width of the depthwise causal convolution.
        mamba_hidden_act (`str`, *optional*, defaults to `"silu"`):
            Activation following the Mamba convolution.
        time_step_min (`float`, *optional*, defaults to 0.001):
            Minimum time step used for initialization.
        time_step_max (`float`, *optional*, defaults to 0.1):
            Maximum time step used for initialization.
        time_step_limit (`tuple`, *optional*, defaults to `(0.0, float("inf"))`):
            Bounds applied to the time step during the scan.
        time_step_floor (`float`, *optional*, defaults to 1e-4):
            Minimum time step used during initialization.
        use_conv_bias (`bool`, *optional*, defaults to `True`):
            Whether the causal convolution has a bias.
        chunk_size (`int`, *optional*, defaults to 128):
            Sequence chunk size used by the Mamba scan.
        rescale_prenorm_residual (`bool`, *optional*, defaults to `True`):
            Whether to scale Mamba output projections at initialization.
        n_routed_experts (`int`, *optional*, defaults to 128):
            Number of routed experts in each MoE block.
        moe_intermediate_size (`int`, *optional*, defaults to 1856):
            Intermediate dimension of each routed expert.
        moe_shared_expert_intermediate_size (`int`, *optional*, defaults to 3712):
            Intermediate dimension of the shared expert.
        num_experts_per_tok (`int`, *optional*, defaults to 6):
            Number of routed experts selected per token.
        routed_scaling_factor (`float`, *optional*, defaults to 2.5):
            Scale applied to normalized routing weights.
        n_group (`int`, *optional*, defaults to 1):
            Number of expert routing groups.
        topk_group (`int`, *optional*, defaults to 1):
            Number of routing groups selected per token.
        norm_topk_prob (`bool`, *optional*, defaults to `True`):
            Whether selected routing probabilities are normalized.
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
    attribute_map = {"layer_norm_epsilon": "rms_norm_eps"}

    def __init__(
        self,
        vocab_size: int = 131072,
        hidden_size: int = 2688,
        intermediate_size: int = 1856,
        num_hidden_layers: int = 52,
        hybrid_override_pattern: str | None = None,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 2,
        head_dim: int = 128,
        mlp_hidden_act: str = "relu2",
        attention_bias: bool = False,
        mlp_bias: bool = False,
        use_bias: bool = False,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-5,
        residual_in_fp32: bool = False,
        use_cache: bool = True,
        num_logits_to_keep: int = 1,
        max_position_embeddings: int = 262144,
        attention_dropout: float = 0.0,
        ssm_state_size: int = 128,
        mamba_num_heads: int = 64,
        n_groups: int = 8,
        mamba_head_dim: int = 64,
        conv_kernel: int = 4,
        mamba_hidden_act: str = "silu",
        time_step_min: float = 0.001,
        time_step_max: float = 0.1,
        time_step_limit: tuple[float, float] = (0.0, float("inf")),
        time_step_floor: float = 1e-4,
        use_conv_bias: bool = True,
        chunk_size: int = 128,
        rescale_prenorm_residual: bool = True,
        n_routed_experts: int = 128,
        moe_intermediate_size: int = 1856,
        moe_shared_expert_intermediate_size: int = 3712,
        num_experts_per_tok: int = 6,
        routed_scaling_factor: float = 2.5,
        n_group: int = 1,
        topk_group: int = 1,
        norm_topk_prob: bool = True,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        if hybrid_override_pattern is None:
            repeats = (num_hidden_layers + len(_DEFAULT_HYBRID_OVERRIDE_PATTERN) - 1) // len(
                _DEFAULT_HYBRID_OVERRIDE_PATTERN
            )
            hybrid_override_pattern = (_DEFAULT_HYBRID_OVERRIDE_PATTERN * repeats)[:num_hidden_layers]

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.hybrid_override_pattern = hybrid_override_pattern
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_attention_heads if num_key_value_heads is None else num_key_value_heads
        self.head_dim = head_dim
        self.mlp_hidden_act = mlp_hidden_act
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.use_bias = use_bias
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.residual_in_fp32 = residual_in_fp32
        self.use_cache = use_cache
        self.num_logits_to_keep = num_logits_to_keep
        self.max_position_embeddings = max_position_embeddings
        self.attention_dropout = attention_dropout
        self.ssm_state_size = ssm_state_size
        self.mamba_num_heads = mamba_num_heads
        self.n_groups = n_groups
        self.mamba_head_dim = mamba_head_dim
        self.conv_kernel = conv_kernel
        self.mamba_hidden_act = mamba_hidden_act
        self.time_step_min = time_step_min
        self.time_step_max = time_step_max
        self.time_step_limit = tuple(time_step_limit)
        self.time_step_floor = time_step_floor
        self.use_conv_bias = use_conv_bias
        self.chunk_size = chunk_size
        self.rescale_prenorm_residual = rescale_prenorm_residual
        self.n_routed_experts = n_routed_experts
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group
        self.norm_topk_prob = norm_topk_prob

        if len(hybrid_override_pattern) != num_hidden_layers:
            raise ValueError("hybrid_override_pattern must have the same length as num_hidden_layers")
        if re.fullmatch(r"[*EM-]*", hybrid_override_pattern) is None:
            raise ValueError("hybrid_override_pattern must only contain 'M', 'E', '*', or '-'")
        if mamba_num_heads % n_groups != 0:
            raise ValueError("mamba_num_heads must be divisible by n_groups")
        if num_experts_per_tok > n_routed_experts:
            raise ValueError("num_experts_per_tok cannot exceed n_routed_experts")

        # These fields occur in the remote-code config but do not affect its computation.
        for key in (
            "auto_map",
            "expand",
            "hidden_dropout",
            "mamba_proj_bias",
            "mamba_ssm_cache_dtype",
            "n_shared_experts",
            "norm_eps",
            "partial_rotary_factor",
            "rope_theta",
            "sliding_window",
            "use_mamba_kernels",
        ):
            kwargs.pop(key, None)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def layer_types(self) -> list[str]:
        mapping = {"M": "mamba", "*": "attention", "E": "moe", "-": "mlp"}
        return [mapping[layer_type] for layer_type in self.hybrid_override_pattern]


class _NemotronHStateList(list):
    """List of per-layer states exposing the device expected by the inherited Mamba-2 scan."""

    @property
    def device(self):
        return next(state.device for state in self if state.numel() > 0)


class NemotronHHybridDynamicCache(HybridMambaAttentionDynamicCache):
    """Dynamic key-value cache combined with per-layer convolution and Mamba states."""

    def __init__(self, config, batch_size: int, dtype=torch.float16, device=None):
        self.dtype = dtype
        self.has_previous_state = False
        self._seen_tokens = 0
        self.conv_kernel_size = config.conv_kernel
        intermediate_size = config.mamba_num_heads * config.mamba_head_dim
        self.conv_states = []
        self.ssm_states = _NemotronHStateList()
        self.transformer_layers = []
        for layer_idx, layer_type in enumerate(config.layer_types):
            if layer_type == "mamba":
                self.conv_states.append(
                    torch.zeros(
                        batch_size,
                        intermediate_size + 2 * config.n_groups * config.ssm_state_size,
                        config.conv_kernel,
                        device=device,
                        dtype=dtype,
                    )
                )
                self.ssm_states.append(
                    torch.zeros(
                        batch_size,
                        config.mamba_num_heads,
                        config.mamba_head_dim,
                        config.ssm_state_size,
                        device=device,
                        dtype=dtype,
                    )
                )
            else:
                self.conv_states.append(torch.tensor([[]] * batch_size, device=device))
                self.ssm_states.append(torch.tensor([[]] * batch_size, device=device))
            if layer_type == "attention":
                self.transformer_layers.append(layer_idx)

        self.key_cache = [torch.tensor([[]] * batch_size, device=device) for _ in range(config.num_hidden_layers)]
        self.value_cache = [torch.tensor([[]] * batch_size, device=device) for _ in range(config.num_hidden_layers)]

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        if not self.transformer_layers:
            return self._seen_tokens
        layer_idx = self.transformer_layers[0] if layer_idx not in self.transformer_layers else layer_idx
        if len(self.key_cache) <= layer_idx or self.key_cache[layer_idx].shape[-1] == 0:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def update_conv_state(self, layer_idx: int, new_conv_state: torch.Tensor, cache_init: bool = False):
        if cache_init:
            self.conv_states[layer_idx] = new_conv_state.to(self.conv_states[layer_idx].device)
        else:
            self.conv_states[layer_idx] = self.conv_states[layer_idx].roll(shifts=-1, dims=-1)
            self.conv_states[layer_idx][:, :, -1] = new_conv_state[:, 0, :].to(self.conv_states[layer_idx].device)
        return self.conv_states[layer_idx]

    def update_ssm_state(self, layer_idx: int, new_ssm_state: torch.Tensor):
        self.ssm_states[layer_idx] = new_ssm_state.to(self.ssm_states[layer_idx].device)
        return self.ssm_states[layer_idx]


class NemotronHRMSNorm(HeliumRMSNorm):
    pass


class NemotronHRMSNormGated(MambaRMSNormGated):
    def __init__(self, hidden_size, group_size, eps=1e-5):
        super().__init__(hidden_size, eps)
        self.group_size = group_size

    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        if gate is not None:
            hidden_states = hidden_states * nn.functional.silu(gate.to(torch.float32))
        *prefix_dims, last_dim = hidden_states.shape
        group_count = last_dim // self.group_size
        hidden_states = hidden_states.view(*prefix_dims, group_count, self.group_size)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = hidden_states.view(*prefix_dims, last_dim)
        return (self.weight.to(torch.float32) * hidden_states).to(input_dtype)


def apply_mask_to_padding_states(hidden_states, attention_mask):
    """Zero padding before causal convolutions and state-space recurrences."""
    if attention_mask is not None and attention_mask.shape[1] > 1:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
    return hidden_states


class NemotronHMixer(Mamba2Mixer):
    def __init__(self, config: NemotronHConfig, layer_idx: int):
        nn.Module.__init__(self)
        self.num_heads = config.mamba_num_heads
        self.hidden_size = config.hidden_size
        self.ssm_state_size = config.ssm_state_size
        self.conv_kernel_size = config.conv_kernel
        self.intermediate_size = config.mamba_num_heads * config.mamba_head_dim
        self.layer_idx = layer_idx
        self.use_conv_bias = config.use_conv_bias
        self.activation = config.mamba_hidden_act
        self.act = ACT2FN[config.mamba_hidden_act]
        self.rms_norm_eps = config.rms_norm_eps
        self.n_groups = config.n_groups
        self.head_dim = config.mamba_head_dim
        self.chunk_size = config.chunk_size
        self.time_step_limit = config.time_step_limit
        self.time_step_min = config.time_step_min
        self.time_step_max = config.time_step_max
        self.time_step_floor = config.time_step_floor
        self.use_bias = config.use_bias

        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.ssm_state_size
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            bias=config.use_conv_bias,
            kernel_size=config.conv_kernel,
            groups=self.conv_dim,
            padding=config.conv_kernel - 1,
        )
        projection_size = self.intermediate_size + self.conv_dim + self.num_heads
        self.in_proj = nn.Linear(self.hidden_size, projection_size, bias=config.use_bias)
        self.dt_bias = nn.Parameter(torch.ones(self.num_heads))
        A = torch.arange(1, self.num_heads + 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.norm = NemotronHRMSNormGated(
            self.intermediate_size,
            eps=self.rms_norm_eps,
            group_size=self.intermediate_size // self.n_groups,
        )
        self.D = nn.Parameter(torch.ones(self.num_heads))
        self.out_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.use_bias)

        global causal_conv1d_update, causal_conv1d_fn
        causal_conv1d = lazy_load_kernel("causal-conv1d")
        causal_conv1d_update = getattr(causal_conv1d, "causal_conv1d_update", None)
        causal_conv1d_fn = getattr(causal_conv1d, "causal_conv1d_fn", None)

        global selective_state_update, mamba_chunk_scan_combined, mamba_split_conv1d_scan_combined
        mamba_ssm = lazy_load_kernel("mamba-ssm")
        selective_state_update = resolve_internal_import(
            mamba_ssm, chained_path="ops.triton.selective_state_update.selective_state_update"
        )
        mamba_chunk_scan_combined = resolve_internal_import(
            mamba_ssm, chained_path="ops.triton.ssd_combined.mamba_chunk_scan_combined"
        )
        mamba_split_conv1d_scan_combined = resolve_internal_import(
            mamba_ssm, chained_path="ops.triton.ssd_combined.mamba_split_conv1d_scan_combined"
        )

        global is_fast_path_available
        is_fast_path_available = all(
            (
                selective_state_update,
                mamba_chunk_scan_combined,
                mamba_split_conv1d_scan_combined,
                causal_conv1d_fn,
                causal_conv1d_update,
            )
        )

    def forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None):
        use_fast_path = is_fast_path_available and "cuda" in self.in_proj.weight.device.type
        if (
            cache_params is not None
            and cache_position is not None
            and cache_position[0] > 0
            and hidden_states.shape[1] > 1
        ):
            # The scan's cached branch is single-step. Run multi-token cached
            # continuations step by step rather than dropping all but one token.
            outputs = []
            for idx in range(hidden_states.shape[1]):
                token_hidden_states = hidden_states[:, idx : idx + 1]
                if attention_mask is not None:
                    token_mask = attention_mask[:, idx : idx + 1, None]
                    token_hidden_states = token_hidden_states * token_mask.to(token_hidden_states.dtype)
                if use_fast_path and not is_torchdynamo_compiling():
                    output = self.cuda_kernels_forward(
                        token_hidden_states, cache_params, cache_position[idx : idx + 1]
                    )
                else:
                    output = self.torch_forward(token_hidden_states, cache_params, cache_position[idx : idx + 1])
                outputs.append(output)
            return torch.cat(outputs, dim=1)
        if use_fast_path and not is_torchdynamo_compiling():
            return self.cuda_kernels_forward(hidden_states, cache_params, cache_position, attention_mask)
        return self.torch_forward(hidden_states, cache_params, cache_position, attention_mask)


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


class NemotronHMLP(NemotronMLP):
    def __init__(self, config: NemotronHConfig, intermediate_size: int | None = None):
        nn.Module.__init__(self)
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.mlp_hidden_act]


class NemotronHTopkRouter(DeepseekV3TopkRouter):
    pass


@use_experts_implementation(has_gate=False)
class NemotronHExperts(nn.Module):
    """Collection of non-gated ReLU-squared experts stored as stacked tensors."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.hidden_dim = config.hidden_size
        self.intermediate_dim = config.moe_intermediate_size
        self.up_proj = nn.Parameter(torch.empty(self.num_experts, self.intermediate_dim, self.hidden_dim))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden_dim, self.intermediate_dim))
        self.act_fn = ACT2FN[config.mlp_hidden_act]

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


class NemotronHMoE(DeepseekV3MoE):
    def __init__(self, config: NemotronHConfig):
        nn.Module.__init__(self)
        self.config = config
        self.experts = NemotronHExperts(config)
        self.gate = NemotronHTopkRouter(config)
        self.shared_experts = NemotronHMLP(config=config, intermediate_size=config.moe_shared_expert_intermediate_size)
        self.n_routed_experts = config.n_routed_experts
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.norm_topk_prob = config.norm_topk_prob
        self.routed_scaling_factor = config.routed_scaling_factor
        self.top_k = config.num_experts_per_tok


class NemotronHBlock(GradientCheckpointingLayer):
    def __init__(self, config: NemotronHConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = {"M": "mamba", "*": "attention", "E": "moe", "-": "mlp"}[
            config.hybrid_override_pattern[layer_idx]
        ]
        self.residual_in_fp32 = config.residual_in_fp32
        self.norm = NemotronHRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.layer_type == "mamba":
            self.mixer = NemotronHMixer(config, layer_idx)
        elif self.layer_type == "attention":
            self.mixer = NemotronHAttention(config, layer_idx)
        elif self.layer_type == "moe":
            self.mixer = NemotronHMoE(config)
        elif self.layer_type == "mlp":
            self.mixer = NemotronHMLP(config)
        else:
            raise ValueError(f"Invalid layer type: {self.layer_type}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: NemotronHHybridDynamicCache | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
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
class NemotronHPreTrainedModel(PreTrainedModel):
    config: NemotronHConfig
    base_model_prefix = "backbone"
    _no_split_modules = ["NemotronHBlock"]
    supports_gradient_checkpointing = True
    _is_stateful = True
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _keep_in_fp32_modules_strict = ["e_score_correction_bias"]
    _can_record_outputs = {"hidden_states": NemotronHBlock, "attentions": NemotronHAttention}

    @torch.no_grad()
    def _init_weights(self, module):
        should_rescale = (
            isinstance(module, NemotronHMixer)
            and self.config.rescale_prenorm_residual
            and not getattr(module.out_proj.weight, "_is_hf_initialized", False)
        )
        super()._init_weights(module)
        if isinstance(module, NemotronHMixer):
            module.init_nemotron_h_weights()
            init.kaiming_uniform_(module.conv1d.weight, a=math.sqrt(5))
            if module.conv1d.bias is not None:
                init.zeros_(module.conv1d.bias)
            init.kaiming_uniform_(module.out_proj.weight, a=math.sqrt(5))
            if should_rescale:
                module.out_proj.weight /= math.sqrt(self.config.num_hidden_layers)
        if isinstance(module, NemotronHTopkRouter):
            init.normal_(module.weight, std=self.config.initializer_range)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, NemotronHExperts):
            init.normal_(module.up_proj, std=self.config.initializer_range)
            init.normal_(module.down_proj, std=self.config.initializer_range)


@auto_docstring
class NemotronHModel(NemotronHPreTrainedModel):
    def __init__(self, config: NemotronHConfig):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(
            [NemotronHBlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm_f = NemotronHRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, new_embeddings):
        self.embeddings = new_embeddings

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: NemotronHHybridDynamicCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embeddings(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = NemotronHHybridDynamicCache(
                self.config, inputs_embeds.shape[0], self.dtype, device=inputs_embeds.device
            )
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        if cache_position is None:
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
        mamba_mask = (
            attention_mask[:, -inputs_embeds.shape[1] :]
            if attention_mask is not None and inputs_embeds.shape[1] > 1
            else None
        )

        hidden_states = inputs_embeds
        for layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = layer(
                hidden_states,
                attention_mask=mamba_mask if layer.layer_type == "mamba" else causal_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                **kwargs,
            )

        hidden_states = self.norm_f(hidden_states)
        if past_key_values is not None:
            past_key_values.has_previous_state = True
            past_key_values._seen_tokens = past_seen_tokens + inputs_embeds.shape[1]
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class NemotronHForCausalLM(NemotronHPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "backbone.embeddings.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.backbone = NemotronHModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: NemotronHHybridDynamicCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        outputs = self.backbone(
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
        if past_key_values is None and use_cache:
            past_key_values = NemotronHHybridDynamicCache(
                self.config, input_ids.shape[0], self.dtype, device=self.device
            )
        kwargs["logits_to_keep"] = self.config.num_logits_to_keep
        return super().prepare_inputs_for_generation(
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
