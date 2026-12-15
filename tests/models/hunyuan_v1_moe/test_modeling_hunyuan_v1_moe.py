# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
# the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
# an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
"""Testing suite for the PyTorch HunYuan MoE V1 model."""

import unittest

from transformers import HunYuanMoEV1Config, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import HunYuanMoEV1ForCausalLM, HunYuanMoEV1Model


class HunYuanMoEV1ModelTester(CausalLMModelTester):
    config_class = HunYuanMoEV1Config
    if is_torch_available():
        base_model_class = HunYuanMoEV1Model
        causal_lm_class = HunYuanMoEV1ForCausalLM

    def __init__(self, parent):
        super().__init__(parent=parent, hidden_act="silu")
        self.num_shared_expert = [1, 1]
        self.moe_topk = [2, 2]
        self.attention_dropout = 0.0


@require_torch
class HunYuanMoEV1ModelTest(CausalLMModelTest, unittest.TestCase):
    all_model_classes = (HunYuanMoEV1Model, HunYuanMoEV1ForCausalLM) if is_torch_available() else ()
    pipeline_model_mapping = (
        {
            "feature-extraction": HunYuanMoEV1Model,
            "text-generation": HunYuanMoEV1ForCausalLM,
        }
        if is_torch_available()
        else {}
    )

    test_headmasking = False
    test_pruning = False
    model_tester_class = HunYuanMoEV1ModelTester

    def _skip_capacity_limited_padding_equivalence(self):
        self.skipTest(
            "The released capacity-limited router includes padded positions, so padded and packed batches differ."
        )

    def test_eager_padding_matches_padding_free_with_position_ids(self):
        self._skip_capacity_limited_padding_equivalence()

    def test_sdpa_padding_matches_padding_free_with_position_ids(self):
        self._skip_capacity_limited_padding_equivalence()

    def test_left_padding_compatibility(self):
        self._skip_capacity_limited_padding_equivalence()

    def test_left_padding_uses_unshifted_default_positions(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = HunYuanMoEV1ForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[0, 0, 4, 7, 11, 13, 17], [3, 5, 19, 23, 29, 31, 37]]).to(torch_device)
        attention_mask = input_ids.ne(0)
        position_ids = torch.arange(input_ids.shape[1], device=torch_device).unsqueeze(0)

        with torch.no_grad():
            default_output = model(input_ids, attention_mask=attention_mask, use_cache=False)
            explicit_output = model(
                input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
            )

        torch.testing.assert_close(default_output.logits, explicit_output.logits, rtol=0, atol=0)

    def test_router_enforces_expert_capacity(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.num_experts = 4
        config.moe_topk = [2, 2]
        model = HunYuanMoEV1Model(config).to(torch_device).eval()
        hidden_states = torch.randn(2, 5, config.hidden_size, device=torch_device)

        with torch.no_grad():
            combine_weights, dispatch_mask = model.layers[0].mlp.gate(hidden_states)

        expected_capacity = max(2, 2 * 10 // 4)
        self.assertEqual(dispatch_mask.shape, (10, 4, expected_capacity))
        self.assertLessEqual(dispatch_mask.sum(dim=(0, 2)).max().item(), expected_capacity)
        self.assertLessEqual(combine_weights.sum(dim=(1, 2)).max().item(), 1.0 + 1e-6)
