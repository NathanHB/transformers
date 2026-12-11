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
"""Testing suite for the PyTorch Solar Open model."""

import unittest

from transformers import SolarOpenConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import SolarOpenForCausalLM, SolarOpenModel


class SolarOpenModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = SolarOpenModel

    def __init__(
        self,
        parent,
        n_routed_experts=8,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        num_experts_per_tok=8,
    ):
        super().__init__(parent=parent, num_experts_per_tok=num_experts_per_tok)
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.n_group = n_group
        self.topk_group = topk_group


@require_torch
class SolarOpenModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = SolarOpenModelTester
    # Dynamic control flow in the reference MoE implementation is not compatible with full-graph compilation.
    _torch_compile_train_cls = None
    model_split_percents = [0.5, 0.85, 0.9]

    def test_left_padding_matches_unpadded(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        config.attention_dropout = 0.0
        model = SolarOpenForCausalLM(config).to(torch_device).eval()
        input_ids = inputs_dict["input_ids"][:1].to(torch_device)

        padding = torch.full((1, 3), config.pad_token_id, dtype=input_ids.dtype, device=torch_device)
        padded_input_ids = torch.cat((padding, input_ids), dim=1)
        attention_mask = torch.cat((torch.zeros_like(padding), torch.ones_like(input_ids)), dim=1)

        with torch.no_grad():
            unpadded_logits = model(input_ids=input_ids, use_cache=False).logits
            padded_logits = model(input_ids=padded_input_ids, attention_mask=attention_mask, use_cache=False).logits

        torch.testing.assert_close(padded_logits[:, 3:], unpadded_logits, atol=1e-5, rtol=1e-5)

    def test_legacy_rope_config_is_normalized(self):
        config = SolarOpenConfig(
            rope_theta=1000000,
            partial_rotary_factor=1.0,
            rope_scaling={"type": "yarn", "factor": 2.0, "original_max_position_embeddings": 65536},
        )

        self.assertEqual(config.rope_parameters["rope_type"], "yarn")
        self.assertEqual(config.rope_parameters["rope_theta"], 1000000)
        self.assertEqual(config.rope_parameters["partial_rotary_factor"], 1.0)
        for legacy_name in ("rope_theta", "rope_scaling", "partial_rotary_factor"):
            self.assertNotIn(legacy_name, config.__dict__)
        self.assertNotIn("type", config.rope_parameters)


if __name__ == "__main__":
    unittest.main()
