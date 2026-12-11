# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
    model_tester_class = HunYuanMoEV1ModelTester
    test_headmasking = False
    test_pruning = False

    def test_left_padding_compatibility(self):
        self.skipTest("The original capacity-based router includes padded tokens in expert capacities")

    def test_eager_padding_matches_padding_free_with_position_ids(self):
        self.skipTest("Padding-free packing changes the original router's capacities and token order")

    def test_sdpa_padding_matches_padding_free_with_position_ids(self):
        self.skipTest("Padding-free packing changes the original router's capacities and token order")

    def test_left_padding_uses_standard_attention_masks(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.num_experts = 4
        config.num_experts_per_tok = 2
        config.attention_dropout = 0.0
        config._attn_implementation = "eager"
        model = HunYuanMoEV1ForCausalLM(config).to(torch_device)
        model.eval()

        input_ids = inputs["input_ids"][:1, :4]
        padding = torch.zeros((1, 3), dtype=input_ids.dtype, device=input_ids.device)
        padded_ids = torch.cat((padding, input_ids), dim=1)
        attention_mask = torch.cat((padding, torch.ones_like(input_ids)), dim=1)
        position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            padded_outputs = model(
                padded_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_attentions=True,
                use_cache=False,
            )

        self.assertEqual(padded_outputs.logits.shape, (1, 7, config.vocab_size))
        self.assertEqual(len(padded_outputs.attentions), config.num_hidden_layers)
        for attentions in padded_outputs.attentions:
            self.assertTrue(torch.isfinite(attentions).all())
            self.assertTrue(torch.all(attentions[0, :, 3:, :3] == 0))
