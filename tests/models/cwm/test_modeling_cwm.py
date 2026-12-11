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
"""Testing suite for the PyTorch CWM model."""

import unittest

from transformers import CwmConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device


if is_torch_available():
    import torch

    from transformers import CwmForCausalLM, CwmModel

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


class CwmModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = CwmModel

    def __init__(self, parent, **kwargs):
        kwargs.setdefault("hidden_act", "silu")
        super().__init__(parent, **kwargs)
        self.sliding_window = 16
        self.layer_types = ["full_attention", "sliding_attention"]


@require_torch
class CwmModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = CwmModelTester
    pipeline_model_mapping = (
        {"feature-extraction": CwmModel, "text-generation": CwmForCausalLM} if is_torch_available() else {}
    )

    def test_default_attention_pattern(self):
        config = CwmConfig(num_hidden_layers=6)
        self.assertEqual(
            config.layer_types,
            [
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "full_attention",
            ],
        )

    def test_left_padding_with_real_positions(self):
        config = CwmConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            sliding_window=4,
        )
        model = CwmForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[3, 5, 7, 11], [13, 17, 19, 23]], device=torch_device)
        with torch.no_grad():
            expected = model(input_ids, use_cache=False).logits

            padded_ids = torch.tensor([[0, 0, 3, 5, 7, 11], [13, 17, 19, 23, 29, 31]], device=torch_device)
            attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], device=torch_device)
            position_ids = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 0)
            actual = model(
                padded_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
            ).logits

        torch.testing.assert_close(actual[0, 2:], expected[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(actual[1, :4], expected[1], rtol=1e-5, atol=1e-5)

    def test_cached_and_uncached_greedy_generation(self):
        config = CwmConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            sliding_window=4,
        )
        model = CwmForCausalLM(config).to(torch_device).eval()
        prompt = torch.tensor([[3, 5, 7, 11, 13]], device=torch_device)
        uncached = prompt.clone()
        cached = prompt.clone()
        past_key_values = None
        with torch.no_grad():
            for _ in range(30):
                logits = model(uncached, use_cache=False).logits
                uncached = torch.cat([uncached, logits[:, -1].argmax(-1, keepdim=True)], dim=-1)

                inputs = cached if past_key_values is None else cached[:, -1:]
                outputs = model(inputs, past_key_values=past_key_values, use_cache=True)
                past_key_values = outputs.past_key_values
                cached = torch.cat([cached, outputs.logits[:, -1].argmax(-1, keepdim=True)], dim=-1)

        self.assertEqual(uncached.tolist(), cached.tolist())
