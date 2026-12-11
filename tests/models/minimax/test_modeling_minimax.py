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
"""Testing suite for the PyTorch MiniMax model."""

import unittest

from transformers import MiniMaxConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import MiniMaxForCausalLM, MiniMaxModel
    from transformers.models.minimax.modeling_minimax import MiniMaxCache


class MiniMaxModelTester(CausalLMModelTester):
    config_class = MiniMaxConfig
    if is_torch_available():
        base_model_class = MiniMaxModel
        causal_lm_class = MiniMaxForCausalLM

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.hidden_act = "silu"
        self.num_local_experts = 4
        self.num_experts_per_tok = 2
        self.attn_type_list = None
        self.shared_intermediate_size = 0
        self.postnorm = True

    def get_config(self):
        config = super().get_config()
        # Keep a softmax layer even in common tests that use one layer.
        config.attn_type_list = [0] * (config.num_hidden_layers - 1) + [1]
        return config


@require_torch
class MiniMaxModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = MiniMaxModelTester
    all_model_classes = (MiniMaxModel, MiniMaxForCausalLM) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": MiniMaxModel, "text-generation": MiniMaxForCausalLM} if is_torch_available() else {}
    )

    def test_attention_outputs(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        expected_num_attentions = sum(config.attn_type_list)
        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**inputs, output_attentions=True)
            self.assertEqual(len(outputs.attentions), expected_num_attentions)
            for attention in outputs.attentions:
                self.assertEqual(
                    attention.shape,
                    (
                        self.model_tester.batch_size,
                        config.num_attention_heads,
                        self.model_tester.seq_length,
                        self.model_tester.seq_length,
                    ),
                )

    def _check_past_key_values_for_generate(self, batch_size, decoder_past_key_values, cache_length, config):
        self.assertIsInstance(decoder_past_key_values, MiniMaxCache)
        self.assertEqual(len(decoder_past_key_values), config.num_hidden_layers)
        for layer_idx, layer_type in enumerate(config.attn_type_list):
            if layer_type == 1:
                expected_shape = (batch_size, config.num_key_value_heads, cache_length, config.head_dim)
                self.assertEqual(decoder_past_key_values.key_cache[layer_idx].shape, expected_shape)
                self.assertEqual(decoder_past_key_values.value_cache[layer_idx].shape, expected_shape)
            else:
                state = decoder_past_key_values.get_linear_state(layer_idx)
                self.assertEqual(
                    state.shape, (batch_size, config.num_attention_heads, config.head_dim, config.head_dim)
                )
                self.assertEqual(decoder_past_key_values.key_cache[layer_idx].numel(), 0)
                self.assertEqual(decoder_past_key_values.value_cache[layer_idx].numel(), 0)

    def test_past_key_values_format(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiniMaxForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model(**inputs, use_cache=True)
        self._check_past_key_values_for_generate(
            self.model_tester.batch_size, outputs.past_key_values, self.model_tester.seq_length, config
        )

    def test_linear_attention_padding_and_cache(self):
        config = MiniMaxConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=8,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            rotary_dim=2,
            num_local_experts=4,
            attn_type_list=[0, 0],
            max_position_embeddings=64,
        )
        config._attn_implementation = "eager"
        model = MiniMaxForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]], device=torch_device)
        padded_ids = torch.cat((torch.zeros(2, 3, dtype=torch.long, device=torch_device), input_ids), dim=1)
        padded_mask = padded_ids.ne(0).long()

        with torch.no_grad():
            unpadded = model(input_ids, use_cache=False).logits
            padded = model(padded_ids, attention_mask=padded_mask, use_cache=False).logits
            cached = model(padded_ids, attention_mask=padded_mask, use_cache=True)
            next_tokens = torch.tensor([[5], [6]], device=torch_device)
            next_mask = torch.cat((padded_mask, torch.ones_like(next_tokens)), dim=1)
            incremental = model(
                next_tokens,
                attention_mask=next_mask,
                past_key_values=cached.past_key_values,
                use_cache=True,
            ).logits
            full = model(
                torch.cat((padded_ids, next_tokens), dim=1),
                attention_mask=next_mask,
                use_cache=False,
            ).logits[:, -1:]

        torch.testing.assert_close(padded[:, 3:], unpadded, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(incremental, full, rtol=1e-5, atol=1e-5)

    def test_hybrid_greedy_generation_with_left_padding(self):
        config = MiniMaxConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=8,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            rotary_dim=2,
            num_local_experts=4,
            attn_type_list=[0, 1],
            max_position_embeddings=64,
        )
        config._attn_implementation = "eager"
        model = MiniMaxForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[0, 0, 1, 2], [0, 3, 4, 5]], device=torch_device)
        attention_mask = input_ids.ne(0).long()

        with torch.no_grad():
            cached = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=30,
                do_sample=False,
                use_cache=True,
                eos_token_id=None,
                pad_token_id=0,
            )
            uncached = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=30,
                do_sample=False,
                use_cache=False,
                eos_token_id=None,
                pad_token_id=0,
            )
        self.assertTrue(torch.equal(cached, uncached))


if __name__ == "__main__":
    unittest.main()
