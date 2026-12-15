# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
"""HRM-Text model configuration."""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...modeling_rope_utils import RopeParameters
from ...utils import auto_docstring


@auto_docstring(checkpoint="sapientinc/HRM-Text-1B")
@strict
class HrmTextConfig(PreTrainedConfig):
    r"""
    num_hidden_layers (`int`, *optional*, defaults to 16):
        Number of transformer layers in each of the H and L stacks.
    H_cycles (`int`, *optional*, defaults to 2):
        Number of high-level reasoning cycles.
    L_cycles (`int`, *optional*, defaults to 3):
        Number of low-level reasoning cycles per high-level cycle.
    L_bp_steps (`list[int]`, *optional*):
        Number of final L-stack calls that backpropagate in each H cycle.
    embedding_scale (`float`, *optional*, defaults to 39.19183588453085):
        Multiplicative scale applied to token embeddings.
    prefix_lm (`bool`, *optional*, defaults to `True`):
        Whether tokens marked by the `prefix_mask` input attend bidirectionally within the prefix. Without a
        `prefix_mask`, attention is causal everywhere.

    ```python
    >>> from transformers import HrmTextConfig, HrmTextModel

    >>> configuration = HrmTextConfig()
    >>> model = HrmTextModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "hrm_text"
    keys_to_ignore_at_inference = ["past_key_values"]

    vocab_size: int = 32768
    hidden_size: int = 1536
    intermediate_size: int = 4096
    num_hidden_layers: int = 16
    num_attention_heads: int = 12
    num_key_value_heads: int = 12
    head_dim: int = 128
    hidden_act: str = "silu"
    max_position_embeddings: int = 4096
    initializer_range: float = 1.0 / (1536**0.5)
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    tie_word_embeddings: bool = False
    rope_parameters: RopeParameters | dict | None = None
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    pad_token_id: int | None = 0
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None

    H_cycles: int = 2
    L_cycles: int = 3
    L_bp_steps: list[int] | tuple[int, ...] = (0, 3)
    embedding_scale: float = 1536**0.5
    prefix_lm: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)

    @property
    def num_cache_layers(self) -> int:
        return self.num_hidden_layers * self.H_cycles * (self.L_cycles + 1)

    @property
    def layer_types(self) -> list[str]:
        return ["full_attention"] * self.num_cache_layers

    def validate_architecture(self):
        """Part of `@strict`-powered validation. Validates the architecture of the config."""
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.H_cycles < 1 or self.L_cycles < 1:
            raise ValueError("H_cycles and L_cycles must both be at least 1")
        if len(self.L_bp_steps) != self.H_cycles:
            raise ValueError("L_bp_steps must contain one entry per H cycle")
        if any(not 0 <= steps <= self.L_cycles for steps in self.L_bp_steps):
            raise ValueError("Every L_bp_steps entry must be between 0 and L_cycles")

    def validate_layer_type(self):
        if len(self.layer_types) != self.num_cache_layers:
            raise ValueError("layer_types must contain one entry per recurrent attention application")
        if any(layer_type != "full_attention" for layer_type in self.layer_types):
            raise ValueError("HRM-Text only supports full_attention layers")


__all__ = ["HrmTextConfig"]
