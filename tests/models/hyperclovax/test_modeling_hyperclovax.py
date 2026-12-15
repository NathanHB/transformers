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
"""Testing suite for the PyTorch HyperCLOVAX model."""

import unittest

from transformers import AutoModelForCausalLM, AutoTokenizer, HyperCLOVAXConfig, is_torch_available
from transformers.testing_utils import require_torch, require_torch_large_accelerator, slow

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import HyperCLOVAXForCausalLM, HyperCLOVAXModel


class HyperCLOVAXModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = HyperCLOVAXModel

    def __init__(self, parent):
        super().__init__(parent=parent)
        self.hidden_act = "silu"
        self.attention_dropout = 0.0
        self.embedding_multiplier = 2.0
        self.logits_scaling = 0.5
        self.attention_multiplier = self.head_dim**-0.5
        self.residual_multiplier = 0.75


@require_torch
class HyperCLOVAXModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = HyperCLOVAXModelTester
    _is_stateful = True
    model_split_percents = [0.5, 0.6]
    training_overfit_learning_rate = 0.002

    def test_left_padding_with_real_position_ids(self):
        config = HyperCLOVAXConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            pad_token_id=0,
            eos_token_id=None,
        )
        model = HyperCLOVAXForCausalLM(config).eval()
        input_ids = torch.tensor([[3, 4, 5, 6]])
        # Nonzero padding embeddings make this a leak check as well as a mask/position check.
        padded_input_ids = torch.tensor([[7, 8, 3, 4, 5, 6]])
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
        position_ids = torch.arange(4).unsqueeze(0)
        padded_position_ids = torch.tensor([[0, 0, 0, 1, 2, 3]])

        with torch.no_grad():
            output = model(input_ids, position_ids=position_ids, use_cache=False).logits
            padded_output = model(
                padded_input_ids,
                attention_mask=attention_mask,
                position_ids=padded_position_ids,
                use_cache=False,
            ).logits

        torch.testing.assert_close(padded_output[:, -4:], output, rtol=1e-5, atol=1e-5)

    def test_released_config_parameter_count(self):
        config = HyperCLOVAXConfig()
        with torch.device("meta"):
            model = HyperCLOVAXForCausalLM(config)

        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 14_748_112_896)
        self.assertEqual(len(dict(model.named_parameters())), 421)


@slow
@require_torch_large_accelerator
class HyperCLOVAXIntegrationTest(unittest.TestCase):
    model_id = "naver-hyperclovax/HyperCLOVAX-SEED-Think-14B"

    def test_released_checkpoint_cache_and_padding(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id, dtype=torch.bfloat16, attn_implementation="eager", device_map="auto"
        )
        inputs = tokenizer(["How does photosynthesis work?", "Hi"], return_tensors="pt", padding=True).to(model.device)

        with torch.no_grad():
            uncached_logits = model(**inputs, use_cache=False).logits
            cached_logits = model(**inputs, use_cache=True).logits
            cached_generation = model.generate(**inputs, max_new_tokens=8, do_sample=False, use_cache=True)
            uncached_generation = model.generate(**inputs, max_new_tokens=8, do_sample=False, use_cache=False)

        torch.testing.assert_close(cached_logits, uncached_logits, rtol=0, atol=0)
        self.assertEqual(cached_generation.tolist(), uncached_generation.tolist())
