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

from ...configuration_utils import PreTrainedConfig, layer_type_validation
from ...modeling_rope_utils import RopeParameters
from ..glm4_moe.configuration_glm4_moe import Glm4MoeConfig


class SolarOpenConfig(Glm4MoeConfig):
    r"""
    This is the configuration class to store the configuration of a [`SolarOpenModel`]. It is used to instantiate a
    Solar Open model according to the specified arguments, defining the model architecture. Instantiating a
    configuration with the defaults will yield a similar configuration to that of
    [upstage/Solar-Open-100B](https://huggingface.co/upstage/Solar-Open-100B).

    Configuration objects inherit from [`PreTrainedConfig`] and can be used to control the model outputs. Read the
    documentation from [`PreTrainedConfig`] for more information.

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
        num_key_value_heads (`int`, *optional*, defaults to 8):
            Number of key and value heads used for grouped-query attention.
        head_dim (`int`, *optional*, defaults to 128):
            Dimension of each attention head.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function in the decoder.
        max_position_embeddings (`int`, *optional*, defaults to 131072):
            The maximum sequence length that this model can be used with.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation used to initialize weight matrices.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            The epsilon used by the RMS normalization layers.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether the model should return key/value caches.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie input and output word embeddings.
        rope_parameters (`RopeParameters`, *optional*):
            Dictionary containing the RoPE base, scaling type, and scaling parameters.
        attention_bias (`bool`, *optional*, defaults to `False`):
            Whether to use biases in the query, key, and value projections.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for attention probabilities.
        moe_intermediate_size (`int`, *optional*, defaults to 1280):
            Intermediate size of each routed expert.
        num_experts_per_tok (`int`, *optional*, defaults to 8):
            Number of routed experts selected for each token.
        n_shared_experts (`int`, *optional*, defaults to 1):
            Number of shared experts.
        n_routed_experts (`int`, *optional*, defaults to 128):
            Number of routed experts.
        routed_scaling_factor (`float`, *optional*, defaults to 1.0):
            Scaling factor applied to routed-expert weights.
        n_group (`int`, *optional*, defaults to 1):
            Number of routed-expert groups.
        topk_group (`int`, *optional*, defaults to 1):
            Number of groups selected for each token.
        mlp_layer_types (`list[str]`, *optional*):
            Whether each layer uses a dense MLP (`"dense"`) or MoE (`"sparse"`). Defaults to MoE at every layer.
        bos_token_id (`int`, *optional*, defaults to 1):
            Beginning-of-sequence token id.
        eos_token_id (`int`, *optional*, defaults to 2):
            End-of-sequence token id.
        pad_token_id (`int`, *optional*, defaults to 2):
            Padding token id.

    ```python
    >>> from transformers import SolarOpenConfig, SolarOpenModel

    >>> configuration = SolarOpenConfig()
    >>> model = SolarOpenModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "solar_open"
    default_theta = 1_000_000.0
    norm_topk_prob = True

    def __init__(
        self,
        vocab_size: int | None = 196608,
        hidden_size: int | None = 4096,
        intermediate_size: int | None = 10240,
        num_hidden_layers: int | None = 48,
        num_attention_heads: int | None = 64,
        num_key_value_heads: int | None = 8,
        head_dim: int | None = 128,
        hidden_act: str | None = "silu",
        max_position_embeddings: int | None = 131072,
        initializer_range: float | None = 0.02,
        rms_norm_eps: float | None = 1e-5,
        use_cache: bool | None = True,
        tie_word_embeddings: bool | None = False,
        rope_parameters: RopeParameters | dict[str, RopeParameters] | None = {
            "rope_type": "yarn",
            "rope_theta": 1_000_000.0,
            "factor": 2.0,
            "original_max_position_embeddings": 65536,
            "partial_rotary_factor": 1.0,
        },
        attention_bias: bool | None = False,
        attention_dropout: float | None = 0.0,
        moe_intermediate_size: int | None = 1280,
        num_experts_per_tok: int | None = 8,
        n_shared_experts: int | None = 1,
        n_routed_experts: int | None = 128,
        routed_scaling_factor: float | None = 1.0,
        n_group: int | None = 1,
        topk_group: int | None = 1,
        mlp_layer_types: list[str] | None = None,
        bos_token_id: int | None = 1,
        eos_token_id: int | None = 2,
        pad_token_id: int | None = 2,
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
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group
        self.rope_parameters = rope_parameters
        self.tie_word_embeddings = tie_word_embeddings
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        PreTrainedConfig.__init__(self, **kwargs)

        first_k_dense = getattr(self, "_first_k_dense_replace", 0)
        self.mlp_layer_types = mlp_layer_types or ["dense"] * first_k_dense + ["sparse"] * (
            self.num_hidden_layers - first_k_dense
        )
        layer_type_validation(self.mlp_layer_types, self.num_hidden_layers, attention=False)
        self.__dict__.pop("_first_k_dense_replace", None)
        self.__dict__.pop("partial_rotary_factor", None)
        self.__dict__.pop("use_qk_norm", None)
        self.__dict__.pop("norm_topk_prob", None)
        self.rope_parameters.pop("type", None)

    @property
    def first_k_dense_replace(self):
        return self.mlp_layer_types.index("sparse") if "sparse" in self.mlp_layer_types else self.num_hidden_layers

    @first_k_dense_replace.setter
    def first_k_dense_replace(self, value):
        if "mlp_layer_types" in self.__dict__:
            self.mlp_layer_types = ["dense"] * value + ["sparse"] * (self.num_hidden_layers - value)
        else:
            self._first_k_dense_replace = value


__all__ = ["SolarOpenConfig"]
