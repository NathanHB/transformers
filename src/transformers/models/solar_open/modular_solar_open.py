# Copyright 2025 Upstage AI and the HuggingFace Inc. team. All rights reserved.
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
"""PyTorch Solar Open model."""

from ...configuration_utils import PreTrainedConfig
from ...modeling_rope_utils import RopeParameters
from ..glm4_moe.modeling_glm4_moe import (
    Glm4MoeAttention,
    Glm4MoeDecoderLayer,
    Glm4MoeForCausalLM,
    Glm4MoeMLP,
    Glm4MoeModel,
    Glm4MoeMoE,
    Glm4MoeNaiveMoe,
    Glm4MoePreTrainedModel,
    Glm4MoeRMSNorm,
    Glm4MoeRotaryEmbedding,
    Glm4MoeTopkRouter,
)


class SolarOpenConfig(PreTrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`SolarOpenModel`]. It is used to instantiate a
    Solar Open model according to the specified arguments, defining the model architecture. Instantiating a
    configuration with the defaults will yield a similar configuration to that of the
    [upstage/Solar-Open-100B](https://huggingface.co/upstage/Solar-Open-100B) architecture.

    Configuration objects inherit from [`PretrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PretrainedConfig`] for more information.

    Args:
        vocab_size (`int`, *optional*, defaults to 196608):
            Vocabulary size of the Solar Open model.
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 10240):
            Dimension of the dense MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 48):
            Number of hidden layers in the Transformer decoder.
        num_attention_heads (`int`, *optional*, defaults to 64):
            Number of attention heads for each attention layer.
        head_dim (`int`, *optional*, defaults to 128):
            Dimension of each attention head.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            Number of key and value heads used for grouped-query attention.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 131072):
            The maximum sequence length that this model might ever be used with.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation used to initialize weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            The epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return past key values for incremental decoding.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie the input and output word embeddings.
        rope_parameters (`RopeParameters`, *optional*):
            Dictionary containing the RoPE parameters, including `rope_theta` and optional scaling parameters.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use a bias in the query, key, and value projections.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the attention probabilities.
        moe_intermediate_size (`int`, *optional*, defaults to 1280):
            Intermediate size of each routed expert.
        num_experts_per_tok (`int`, *optional*, defaults to 8):
            Number of routed experts selected for each token.
        n_shared_experts (`int`, *optional*, defaults to 1):
            Number of shared experts.
        n_routed_experts (`int`, *optional*, defaults to 128):
            Number of routed experts.
        routed_scaling_factor (`float`, *optional*, defaults to 1.0):
            Scaling factor applied to routed expert weights.
        n_group (`int`, *optional*, defaults to 1):
            Number of groups used by the expert router.
        topk_group (`int`, *optional*, defaults to 1):
            Number of groups selected for each token.
        first_k_dense_replace (`int`, *optional*, defaults to 0):
            Number of initial decoder layers using a dense MLP instead of MoE.
        norm_topk_prob (`bool`, *optional*, defaults to `True`):
            Whether to normalize the selected expert probabilities.
        use_qk_norm (`bool`, *optional*, defaults to `False`):
            Whether to apply RMS normalization to query and key heads before RoPE.
        bos_token_id (`int`, *optional*):
            Beginning-of-sequence token id.
        eos_token_id (`int`, *optional*):
            End-of-sequence token id.
        pad_token_id (`int`, *optional*):
            Padding token id.

    ```python
    >>> from transformers import SolarOpenConfig, SolarOpenModel

    >>> configuration = SolarOpenConfig()
    >>> model = SolarOpenModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "solar_open"
    keys_to_ignore_at_inference = ["past_key_values"]

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.k_proj": "colwise",
        "layers.*.self_attn.v_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.experts.gate_up_proj": "local_rowwise",
        "layers.*.mlp.experts.down_proj": "local_rowwise",
        "layers.*.mlp.experts": "gather",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }
    attribute_map = {"num_local_experts": "n_routed_experts"}

    @property
    def _experts_implementation(self):
        return getattr(self, "_experts_implementation_internal", None) or "eager"

    @_experts_implementation.setter
    def _experts_implementation(self, value):
        self._experts_implementation_internal = value

    def __init__(
        self,
        vocab_size: int | None = 196608,
        hidden_size: int | None = 4096,
        intermediate_size: int | None = 10240,
        num_hidden_layers: int | None = 48,
        num_attention_heads: int | None = 64,
        head_dim: int | None = 128,
        num_key_value_heads: int | None = 8,
        hidden_act: str | None = "silu",
        max_position_embeddings: int | None = 131072,
        initializer_range: float | None = 0.02,
        rms_norm_eps: float | None = 1e-5,
        use_cache: bool | None = True,
        tie_word_embeddings: bool | None = False,
        rope_parameters: RopeParameters | dict[str, RopeParameters] | None = None,
        attention_bias: bool | None = False,
        attention_dropout: float | None = 0.0,
        moe_intermediate_size: int | None = 1280,
        num_experts_per_tok: int | None = 8,
        n_shared_experts: int | None = 1,
        n_routed_experts: int | None = 128,
        routed_scaling_factor: float | None = 1.0,
        n_group: int | None = 1,
        topk_group: int | None = 1,
        first_k_dense_replace: int | None = 0,
        norm_topk_prob: bool | None = True,
        use_qk_norm: bool | None = False,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout

        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group
        self.first_k_dense_replace = first_k_dense_replace
        self.norm_topk_prob = norm_topk_prob
        self.use_qk_norm = use_qk_norm

        # The released config uses the legacy RoPE names. Normalize them without retaining duplicate attributes.
        legacy_rope_scaling = kwargs.pop("rope_scaling", None)
        legacy_rope_theta = kwargs.pop("rope_theta", 1000000.0)
        legacy_partial_rotary_factor = kwargs.pop("partial_rotary_factor", 1.0)
        self.rope_parameters = dict(rope_parameters or legacy_rope_scaling or {})
        self.rope_parameters.setdefault("rope_theta", legacy_rope_theta)
        self.rope_parameters.setdefault("partial_rotary_factor", legacy_partial_rotary_factor)
        self.rope_parameters["rope_type"] = self.rope_parameters.get(
            "rope_type", self.rope_parameters.pop("type", "default")
        )

        self.tie_word_embeddings = tie_word_embeddings
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        kwargs.setdefault("experts_implementation", "eager")
        super().__init__(**kwargs)


class SolarOpenRotaryEmbedding(Glm4MoeRotaryEmbedding):
    pass


class SolarOpenAttention(Glm4MoeAttention):
    pass


class SolarOpenMLP(Glm4MoeMLP):
    pass


class SolarOpenTopkRouter(Glm4MoeTopkRouter):
    pass


class SolarOpenRMSNorm(Glm4MoeRMSNorm):
    pass


class SolarOpenNaiveMoe(Glm4MoeNaiveMoe):
    pass


class SolarOpenMoE(Glm4MoeMoE):
    pass


class SolarOpenDecoderLayer(Glm4MoeDecoderLayer):
    pass


class SolarOpenPreTrainedModel(Glm4MoePreTrainedModel):
    _can_compile_fullgraph = False


class SolarOpenModel(Glm4MoeModel):
    _keys_to_ignore_on_load_unexpected = []


class SolarOpenForCausalLM(Glm4MoeForCausalLM):
    pass


__all__ = [
    "SolarOpenConfig",
    "SolarOpenPreTrainedModel",
    "SolarOpenModel",
    "SolarOpenForCausalLM",
]
