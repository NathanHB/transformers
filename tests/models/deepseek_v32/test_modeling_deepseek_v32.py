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
"""Testing suite for the PyTorch DeepseekV32 model."""

import unittest

from transformers import DeepseekV32Config, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import Cache, DeepseekV32ForCausalLM, DeepseekV32Model


class DeepseekV32ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = DeepseekV32Model
        causal_lm_class = DeepseekV32ForCausalLM

    def __init__(self, parent):
        super().__init__(
            parent=parent,
            vocab_size=99,
            hidden_size=32,
            intermediate_size=48,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_shared_experts=1,
            n_routed_experts=8,
            routed_scaling_factor=2.5,
            kv_lora_rank=16,
            q_lora_rank=16,
            qk_rope_head_dim=8,
            v_head_dim=8,
            qk_nope_head_dim=8,
            n_group=2,
            topk_group=1,
            num_experts_per_tok=2,
            norm_topk_prob=True,
            mlp_layer_types=["dense", "sparse"],
            index_n_heads=4,
            index_head_dim=16,
            index_topk=3,
            max_position_embeddings=128,
            attention_dropout=0.0,
            pad_token_id=0,
        )


@require_torch
class DeepseekV32ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = DeepseekV32ModelTester
    test_all_params_have_gradient = False  # top-k indexer selection is discrete and runs under `torch.no_grad`
    model_split_percents = [0.5, 0.7, 0.8]

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        self.assertIsInstance(past_key_values, Cache)
        expected_common_shape = (batch_size, config.num_key_value_heads, seq_length)
        expected_key_shape = expected_common_shape + (config.qk_head_dim,)
        expected_value_shape = expected_common_shape + (config.v_head_dim,)
        for layer in past_key_values.layers:
            self.assertEqual(layer.keys.shape, expected_key_shape)
            self.assertEqual(layer.values.shape, expected_value_shape)
            self.assertEqual(layer.indexer_keys.shape, (batch_size, seq_length, config.index_head_dim))
            self.assertEqual(layer.compressed_kv.shape, (batch_size, seq_length, config.kv_lora_rank))
            self.assertEqual(layer.rope_keys.shape, (batch_size, seq_length, config.qk_rope_head_dim))

    def test_default_mlp_layer_types(self):
        config = DeepseekV32Config(num_hidden_layers=5)
        self.assertEqual(config.mlp_layer_types, ["dense", "dense", "dense", "sparse", "sparse"])
        for converted_field in ("first_k_dense_replace", "moe_layer_freq", "pretraining_tp", "rope_interleave"):
            self.assertNotIn(converted_field, config.to_dict())

    def test_correction_bias_is_present_in_every_moe_layer(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = DeepseekV32ForCausalLM(config)
        for layer in model.model.layers[1:]:
            bias = layer.mlp.gate.e_score_correction_bias
            self.assertEqual(bias.shape, (config.n_routed_experts,))
            self.assertEqual(bias.dtype, torch.float32)
            self.assertFalse(bias.requires_grad)

    def test_cached_decode_matches_full_forward(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = DeepseekV32ForCausalLM(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:, :5]
        next_token = inputs["input_ids"][:, 5:6]
        with torch.no_grad():
            past = model(input_ids, use_cache=True).past_key_values
            cached = model(next_token, past_key_values=past, use_cache=True).logits
            full = model(torch.cat([input_ids, next_token], dim=1), use_cache=False).logits[:, -1:]
        torch.testing.assert_close(cached, full, atol=1e-5, rtol=1e-5)

    def test_auxiliary_cache_crop_and_batch_operations(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = DeepseekV32ForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            past = model(inputs["input_ids"][:, :4], use_cache=True).past_key_values
        past.crop(3)
        past.batch_repeat_interleave(2)
        past.reorder_cache(torch.arange(past.layers[0].keys.shape[0] - 1, -1, -1, device=torch_device))
        for layer in past.layers:
            for name in ("indexer_keys", "compressed_kv", "rope_keys"):
                self.assertEqual(getattr(layer, name).shape[0], 2 * self.model_tester.batch_size)
                self.assertEqual(getattr(layer, name).shape[1], 3)
        past.reset()
        for layer in past.layers:
            for name in ("indexer_keys", "compressed_kv", "rope_keys"):
                self.assertIsNone(getattr(layer, name))


if __name__ == "__main__":
    unittest.main()
