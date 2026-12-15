# Copyright 2025 NAVER Cloud and the HuggingFace Inc. team. All rights reserved.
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

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from ...configuration_utils import PreTrainedConfig
from ...modeling_outputs import CausalLMOutputWithPast
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring
from ..glm4.modeling_glm4 import Glm4DecoderLayer
from ..granite.configuration_granite import GraniteConfig
from ..granite.modeling_granite import (
    GraniteAttention,
    GraniteMLP,
    GraniteModel,
    GranitePreTrainedModel,
    GraniteRMSNorm,
    GraniteRotaryEmbedding,
)
from ..llama.modeling_llama import (
    LlamaForCausalLM,
    LlamaForQuestionAnswering,
    LlamaForSequenceClassification,
    LlamaForTokenClassification,
)


@auto_docstring(checkpoint="naver-hyperclovax/HyperCLOVAX-SEED-Think-14B")
@strict
class HyperCLOVAXConfig(GraniteConfig):
    r"""
    Example:

    ```python
    >>> from transformers import HyperCLOVAXModel, HyperCLOVAXConfig

    >>> configuration = HyperCLOVAXConfig()
    >>> model = HyperCLOVAXModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "hyperclovax"
    default_theta = 100000000.0

    vocab_size: int = 110592
    hidden_size: int = 6144
    intermediate_size: int = 14336
    num_hidden_layers: int = 38
    num_attention_heads: int = 48
    num_key_value_heads: int = 8
    max_position_embeddings: int = 131072
    initializer_range: float = 0.012727922061357854
    rms_norm_eps: float = 1e-5
    use_cache: bool = False
    pad_token_id: int | None = 100257
    bos_token_id: int | None = 100257
    eos_token_id: int | list[int] | None = 100257
    head_dim: int = 128
    embedding_multiplier: float | int = 10.0
    logits_scaling: float | int = 0.125
    attention_multiplier: float | int = 0.0078125
    residual_multiplier: float | int = 1.0

    def __post_init__(self, **kwargs):
        PreTrainedConfig.__post_init__(self, **kwargs)


class HyperCLOVAXRMSNorm(GraniteRMSNorm):
    def __init__(self, hidden_size, eps: float = 1e-6, residual_multiplier: float = 1.0) -> None:
        super().__init__(hidden_size, eps)
        self.residual_multiplier = residual_multiplier

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype) * self.residual_multiplier


class HyperCLOVAXRotaryEmbedding(GraniteRotaryEmbedding):
    pass


class HyperCLOVAXMLP(GraniteMLP):
    pass


class HyperCLOVAXAttention(GraniteAttention):
    pass


class HyperCLOVAXDecoderLayer(Glm4DecoderLayer):
    def __init__(self, config: HyperCLOVAXConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        # Scaling the two post-norm outputs implements HyperCLOVAX's residual multiplier in GLM4's residual path.
        self.post_self_attn_layernorm = HyperCLOVAXRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, residual_multiplier=config.residual_multiplier
        )
        self.post_mlp_layernorm = HyperCLOVAXRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, residual_multiplier=config.residual_multiplier
        )


class HyperCLOVAXPreTrainedModel(GranitePreTrainedModel):
    pass


class HyperCLOVAXModel(GraniteModel):
    def __init__(self, config: HyperCLOVAXConfig):
        super().__init__(config)
        self.layers = nn.ModuleList(
            [HyperCLOVAXDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )


class HyperCLOVAXLMHead(nn.Linear):
    def __init__(self, config: HyperCLOVAXConfig):
        super().__init__(config.hidden_size, config.vocab_size, bias=False)
        self.logits_scaling = config.logits_scaling

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return super().forward(hidden_states) * self.logits_scaling


class HyperCLOVAXForCausalLM(LlamaForCausalLM):
    def __init__(self, config: HyperCLOVAXConfig):
        super().__init__(config)
        self.lm_head = HyperCLOVAXLMHead(config)
        self.post_init()

    def forward(self, **super_kwargs: Unpack[TransformersKwargs]) -> CausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should be in `[0, config.vocab_size]` or
            `-100`; tokens labeled `-100` are ignored.

        Example:

        ```python
        >>> from transformers import AutoTokenizer, HyperCLOVAXForCausalLM

        >>> checkpoint = "naver-hyperclovax/HyperCLOVAX-SEED-Think-14B"
        >>> model = HyperCLOVAXForCausalLM.from_pretrained(checkpoint)
        >>> tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        >>> inputs = tokenizer("Explain quantum computing in simple terms.", return_tensors="pt")
        >>> outputs = model.generate(**inputs, max_new_tokens=32, do_sample=False)
        >>> generated_text = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        ```"""
        return super().forward(**super_kwargs)


class HyperCLOVAXForSequenceClassification(LlamaForSequenceClassification):
    pass


class HyperCLOVAXForQuestionAnswering(LlamaForQuestionAnswering):
    pass


class HyperCLOVAXForTokenClassification(LlamaForTokenClassification):
    pass


__all__ = [
    "HyperCLOVAXConfig",
    "HyperCLOVAXForCausalLM",
    "HyperCLOVAXForQuestionAnswering",
    "HyperCLOVAXForSequenceClassification",
    "HyperCLOVAXForTokenClassification",
    "HyperCLOVAXModel",
    "HyperCLOVAXPreTrainedModel",
]
