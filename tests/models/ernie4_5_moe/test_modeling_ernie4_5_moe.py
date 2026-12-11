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
"""Testing suite for the PyTorch ERNIE-4.5-MoE model."""

import unittest

from transformers import Ernie4_5_MoEConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device


if is_torch_available():
    import torch

    from transformers import Ernie4_5_MoEForCausalLM, Ernie4_5_MoEModel

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


class Ernie4_5_MoEModelTester(CausalLMModelTester):
    config_class = Ernie4_5_MoEConfig
    if is_torch_available():
        base_model_class = Ernie4_5_MoEModel
        causal_lm_class = Ernie4_5_MoEForCausalLM

    def __init__(self, parent):
        super().__init__(parent, hidden_act="silu", num_experts=4, num_experts_per_tok=2)
        self.attention_bias = False
        self.mlp_bias = False
        self.attention_dropout = 0.0
        self.residual_dropout = 0.0
        self.num_shared_experts = 2
        self.moe_layer_start_index = 1
        self.moe_layer_interval = 1
        self.moe_use_aux_free = True
        self.moe_gate_act = "softmax"
        self.num_nextn_predict_layers = 0
        self.use_cache = True


@require_torch
class Ernie4_5_MoEModelTest(CausalLMModelTest, unittest.TestCase):
    all_model_classes = (Ernie4_5_MoEModel, Ernie4_5_MoEForCausalLM) if is_torch_available() else ()
    pipeline_model_mapping = (
        {
            "feature-extraction": Ernie4_5_MoEModel,
            "text-generation": Ernie4_5_MoEForCausalLM,
        }
        if is_torch_available()
        else {}
    )

    test_headmasking = False
    test_pruning = False
    test_all_params_have_gradient = False
    fx_compatible = False
    model_tester_class = Ernie4_5_MoEModelTester

    def is_pipeline_test_to_skip(
        self,
        pipeline_test_case_name,
        config_class,
        model_architecture,
        tokenizer_name,
        image_processor_name,
        feature_extractor_name,
        processor_name,
    ):
        return True

    def test_router_logits(self):
        config, input_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = Ernie4_5_MoEForCausalLM(config).to(torch_device).eval()

        with torch.no_grad():
            outputs = model(**input_dict, output_router_logits=True)

        self.assertEqual(len(outputs.router_logits), 1)
        self.assertEqual(
            outputs.router_logits[0].shape,
            (self.model_tester.batch_size * self.model_tester.seq_length, config.num_experts),
        )

    def test_left_padding_matches_unpadded_real_tokens(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = Ernie4_5_MoEForCausalLM(config).to(torch_device).eval()
        sequences = [[2, 5, 7, 9], [3, 8], [4, 6, 10]]
        max_length = max(map(len, sequences))
        input_ids = torch.full((len(sequences), max_length), config.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for row, sequence in enumerate(sequences):
            input_ids[row, -len(sequence) :] = torch.tensor(sequence)
            attention_mask[row, -len(sequence) :] = 1
        position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
        input_ids = input_ids.to(torch_device)
        attention_mask = attention_mask.to(torch_device)
        position_ids = position_ids.to(torch_device)

        with torch.no_grad():
            padded_logits = model(
                input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
                output_router_logits=True,
            ).logits
            for row, sequence in enumerate(sequences):
                unpadded_logits = model(torch.tensor([sequence], device=torch_device), use_cache=False).logits
                torch.testing.assert_close(
                    padded_logits[row, -len(sequence) :], unpadded_logits[0], rtol=1e-5, atol=1e-5
                )

        # Padding is masked only in attention: every row still goes through the same flattened MoE router.
        router_logits = model(
            input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
            output_router_logits=True,
        ).router_logits
        self.assertEqual(router_logits[0].shape[0], input_ids.numel())
