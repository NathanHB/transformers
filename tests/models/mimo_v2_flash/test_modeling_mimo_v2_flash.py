# Copyright 2025 Xiaomi Corporation and The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch MiMo-V2-Flash model."""

import unittest

from parameterized import parameterized

from transformers import is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import Cache, MiMoV2FlashConfig, MiMoV2FlashForCausalLM, MiMoV2FlashModel


class MiMoV2FlashModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = MiMoV2FlashModel

    def __init__(self, parent):
        super().__init__(parent=parent)
        self.hidden_act = "silu"
        self.head_dim = 8
        self.v_head_dim = 8
        self.swa_num_attention_heads = self.num_attention_heads
        self.swa_num_key_value_heads = self.num_key_value_heads
        self.swa_head_dim = 8
        self.swa_v_head_dim = 8
        self.sliding_window = 32
        self.n_routed_experts = 8
        self.n_group = 1
        self.topk_group = 1
        self.routed_scaling_factor = 1.0
        self.layer_types = ["full_attention", "sliding_attention"]
        self.mlp_layer_types = ["dense", "sparse"]


@require_torch
class MiMoV2FlashModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = MiMoV2FlashModelTester
    # The released attention sinks are explicitly frozen parameters.
    test_all_params_have_gradient = False
    model_split_percents = [0.5, 0.8, 0.9]

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        self.assertIsInstance(past_key_values, Cache)
        self.assertEqual(len(past_key_values), config.num_hidden_layers)
        for layer_idx, layer in enumerate(past_key_values.layers):
            if config.layer_types[layer_idx] == "sliding_attention":
                num_kv_heads = config.swa_num_key_value_heads
                head_dim = config.swa_head_dim
                value_head_dim = config.swa_v_head_dim
                cached_length = min(seq_length, config.sliding_window - 1)
            else:
                num_kv_heads = config.num_key_value_heads
                head_dim = config.head_dim
                value_head_dim = config.v_head_dim
                cached_length = seq_length
            self.assertEqual(layer.keys.shape, (batch_size, num_kv_heads, cached_length, head_dim))
            self.assertEqual(layer.values.shape, (batch_size, num_kv_heads, cached_length, value_head_dim))

    @parameterized.expand([("linear",), ("dynamic",), ("yarn",)])
    @unittest.skip("The common config helper does not handle nested per-layer-type RoPE parameters.")
    def test_model_rope_scaling_from_config(self, scaling_type):
        pass

    def test_model_rope_scaling_frequencies(self):
        """Checks RoPE scaling on both per-layer rotary tables."""
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        base_model = self.model_tester.base_model_class(config)
        rope_class = type(base_model.rotary_emb)
        scaling_factor = 10
        short_input_length = 10
        long_input_length = int(config.max_position_embeddings * 1.5)
        x = torch.randn(1, dtype=torch.float32, device=torch_device)
        short_positions = torch.arange(short_input_length, dtype=torch.long, device=torch_device).unsqueeze(0)
        long_positions = torch.arange(long_input_length, dtype=torch.long, device=torch_device).unsqueeze(0)

        for layer_type in ("full_attention", "sliding_attention"):
            rope_params = {"rope_type": "default", "rope_theta": 10_000.0}
            config.rope_parameters = {name: rope_params.copy() for name in config.layer_types}
            original_rope = rope_class(config=config).to(torch_device)
            original_cos_short, original_sin_short = original_rope(x, short_positions, layer_type=layer_type)
            original_cos_long, original_sin_long = original_rope(x, long_positions, layer_type=layer_type)
            torch.testing.assert_close(original_cos_short, original_cos_long[:, :short_input_length])
            torch.testing.assert_close(original_sin_short, original_sin_long[:, :short_input_length])

            rope_params = {"rope_type": "linear", "factor": scaling_factor, "rope_theta": 10_000.0}
            config.rope_parameters = {name: rope_params.copy() for name in config.layer_types}
            linear_rope = rope_class(config=config).to(torch_device)
            linear_cos, linear_sin = linear_rope(x, long_positions, layer_type=layer_type)
            for new_position in range(0, long_input_length, scaling_factor):
                original_position = new_position // scaling_factor
                torch.testing.assert_close(linear_cos[:, new_position], original_cos_long[:, original_position])
                torch.testing.assert_close(linear_sin[:, new_position], original_sin_long[:, original_position])

            rope_params = {"rope_type": "dynamic", "factor": scaling_factor, "rope_theta": 10_000.0}
            config.rope_parameters = {name: rope_params.copy() for name in config.layer_types}
            dynamic_rope = rope_class(config=config).to(torch_device)
            dynamic_cos_short, dynamic_sin_short = dynamic_rope(x, short_positions, layer_type=layer_type)
            dynamic_cos_long, dynamic_sin_long = dynamic_rope(x, long_positions, layer_type=layer_type)
            torch.testing.assert_close(dynamic_cos_short, original_cos_short)
            torch.testing.assert_close(dynamic_sin_short, original_sin_short)
            with self.assertRaises(AssertionError):
                torch.testing.assert_close(dynamic_cos_long, original_cos_long)
            with self.assertRaises(AssertionError):
                torch.testing.assert_close(dynamic_sin_long, original_sin_long)

            rope_params = {"rope_type": "yarn", "factor": scaling_factor, "rope_theta": 10_000.0}
            config.rope_parameters = {name: rope_params.copy() for name in config.layer_types}
            yarn_rope = rope_class(config=config).to(torch_device)
            yarn_cos_short, yarn_sin_short = yarn_rope(x, short_positions, layer_type=layer_type)
            with self.assertRaises(AssertionError):
                torch.testing.assert_close(yarn_cos_short, original_cos_short)
            with self.assertRaises(AssertionError):
                torch.testing.assert_close(yarn_sin_short, original_sin_short)

    def test_released_config_is_standardized(self):
        config = MiMoV2FlashConfig(
            num_hidden_layers=2,
            hybrid_layer_pattern=[0, 1],
            moe_layer_freq=[0, 1],
            layernorm_epsilon=1e-5,
            rope_theta=5_000_000,
            swa_rope_theta=10_000,
            partial_rotary_factor=0.334,
            routed_scaling_factor=None,
            n_shared_experts=None,
            scoring_func="sigmoid",
            topk_method="noaux_tc",
            attention_chunk_size=128,
            sliding_window_size=128,
        )
        self.assertEqual(config.layer_types, ["full_attention", "sliding_attention"])
        self.assertEqual(config.mlp_layer_types, ["dense", "sparse"])
        self.assertEqual(config.rms_norm_eps, 1e-5)
        self.assertIsNone(config.routed_scaling_factor)
        self.assertEqual(config.rope_parameters["full_attention"]["rope_theta"], 5_000_000)
        self.assertEqual(config.rope_parameters["sliding_attention"]["rope_theta"], 10_000)
        for old_name in (
            "hybrid_layer_pattern",
            "moe_layer_freq",
            "layernorm_epsilon",
            "rope_theta",
            "swa_rope_theta",
            "partial_rotary_factor",
            "n_shared_experts",
            "scoring_func",
            "topk_method",
            "attention_chunk_size",
            "sliding_window_size",
        ):
            self.assertFalse(hasattr(config, old_name), old_name)

    def test_left_padding_does_not_leak_into_real_tokens(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiMoV2FlashForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[1, 2, 3, 4, 5]], device=torch_device)
        padded_ids = torch.tensor([[0, 0, 1, 2, 3, 4, 5]], device=torch_device)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1]], device=torch_device)
        # Padding does not shift default positions. Use the corresponding positions in the unpadded reference.
        position_ids = torch.arange(2, 7, device=torch_device).unsqueeze(0)
        with torch.no_grad():
            padded_logits = model(padded_ids, attention_mask=attention_mask, use_cache=False).logits[:, 2:]
            logits = model(input_ids, position_ids=position_ids, use_cache=False).logits
        torch.testing.assert_close(padded_logits, logits, atol=1e-6, rtol=1e-6)

    def test_greedy_generation_with_and_without_cache(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiMoV2FlashForCausalLM(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:1].to(torch_device)
        with torch.no_grad():
            cached = model.generate(input_ids, max_new_tokens=30, do_sample=False, use_cache=True)
            uncached = model.generate(input_ids, max_new_tokens=30, do_sample=False, use_cache=False)
        self.assertTrue(torch.equal(cached, uncached))
