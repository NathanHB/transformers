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

import torch

from ...utils import auto_docstring, logging
from ..ernie4_5.modeling_ernie4_5 import Ernie4_5ForCausalLM
from ..glm4_moe.modeling_glm4_moe import (
    Glm4MoeDecoderLayer,
    Glm4MoeMLP,
    Glm4MoeModel,
    Glm4MoeMoE,
    Glm4MoeNaiveMoe,
    Glm4MoePreTrainedModel,
    Glm4MoeRMSNorm,
    Glm4MoeRotaryEmbedding,
    Glm4MoeTopkRouter,
)
from ..gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb as apply_rotary_pos_emb
from ..llama.modeling_llama import LlamaAttention


logger = logging.get_logger(__name__)


class SolarOpenRotaryEmbedding(Glm4MoeRotaryEmbedding):
    pass


class SolarOpenAttention(LlamaAttention):
    pass


class SolarOpenMLP(Glm4MoeMLP):
    pass


class SolarOpenTopkRouter(Glm4MoeTopkRouter):
    @torch.no_grad()
    def get_topk_indices(self, scores):
        scores_for_choice = scores.view(-1, self.n_routed_experts) + self.e_score_correction_bias.unsqueeze(0)
        group_scores = (
            scores_for_choice.view(-1, self.n_group, self.n_routed_experts // self.n_group)
            .topk(2, dim=-1)[0]
            .sum(dim=-1)
        )
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(-1, self.n_group, self.n_routed_experts // self.n_group)
            .reshape(-1, self.n_routed_experts)
        )
        scores_for_choice = scores_for_choice.masked_fill(~score_mask.bool(), 0.0)
        return torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False)[1]


class SolarOpenRMSNorm(Glm4MoeRMSNorm):
    pass


class SolarOpenNaiveMoe(Glm4MoeNaiveMoe):
    pass


class SolarOpenMoE(Glm4MoeMoE):
    def route_tokens_to_experts(self, router_logits):
        scores = router_logits.sigmoid()
        topk_indices = self.gate.get_topk_indices(scores)
        topk_weights = scores.gather(1, topk_indices)
        denominator = topk_weights.sum(dim=-1, keepdim=True) + 1e-20
        topk_weights /= denominator
        return topk_indices, topk_weights * self.routed_scaling_factor


class SolarOpenDecoderLayer(Glm4MoeDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.mlp_layer_type = config.mlp_layer_types[layer_idx]
        mlp_classes = {"dense": SolarOpenMLP, "sparse": SolarOpenMoE}
        if not isinstance(self.mlp, mlp_classes[self.mlp_layer_type]):
            self.mlp = mlp_classes[self.mlp_layer_type](config)


class SolarOpenPreTrainedModel(Glm4MoePreTrainedModel):
    pass


class SolarOpenModel(Glm4MoeModel):
    pass


@auto_docstring(checkpoint="upstage/Solar-Open-100B")
class SolarOpenForCausalLM(Ernie4_5ForCausalLM):
    pass


__all__ = [
    "SolarOpenPreTrainedModel",
    "SolarOpenModel",
    "SolarOpenForCausalLM",
]
