# Copyright 2025 Xiaomi Corporation and the HuggingFace Inc. team. All rights reserved.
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


if is_torch_available():
    import torch

    from transformers import AutoConfig, MiMoV2FlashConfig, MiMoV2FlashModel
    from transformers.cache_utils import Cache


from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


class MiMoV2FlashModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = MiMoV2FlashModel

    def __init__(self, parent):
        super().__init__(parent=parent)
        self.head_dim = 16
        self.v_head_dim = 8
        self.swa_num_attention_heads = 2
        self.swa_num_key_value_heads = 1
        self.swa_head_dim = 16
        self.swa_v_head_dim = 8
        self.hidden_act = "silu"
        self.sliding_window = 128
        self.layer_types = ["full_attention", "sliding_attention"]
        self.mlp_layer_types = ["dense", "sparse"]
        # The released eager path uses sinks but its SDPA path ignores them. Keep the common
        # backend-equivalence tests sink-free and exercise sinks in a dedicated test below.
        self.add_full_attention_sink_bias = False
        self.add_swa_attention_sink_bias = False
        self.rope_parameters = {
            "full_attention": {
                "rope_type": "default",
                "rope_theta": 5_000_000.0,
                "partial_rotary_factor": 0.5,
            },
            "sliding_attention": {
                "rope_type": "default",
                "rope_theta": 10_000.0,
                "partial_rotary_factor": 0.5,
            },
        }


@require_torch
class MiMoV2FlashModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = MiMoV2FlashModelTester
    model_split_percents = [0.5, 0.8]
    test_all_params_have_gradient = False

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        self.assertIsInstance(past_key_values, Cache)
        for layer_idx, layer in enumerate(past_key_values.layers):
            is_swa = config.layer_types[layer_idx] == "sliding_attention"
            num_key_value_heads = config.swa_num_key_value_heads if is_swa else config.num_key_value_heads
            head_dim = config.swa_head_dim if is_swa else config.head_dim
            v_head_dim = config.swa_v_head_dim if is_swa else config.v_head_dim
            common_shape = (batch_size, num_key_value_heads, seq_length)
            self.assertEqual(layer.keys.shape, common_shape + (head_dim,))
            self.assertEqual(layer.values.shape, common_shape + (v_head_dim,))

    @parameterized.expand([("linear",), ("dynamic",), ("yarn",)])
    @unittest.skip("The common flat-RoPE test does not apply to nested per-layer-type rope_parameters.")
    def test_model_rope_scaling_from_config(self, scaling_type):
        pass

    def test_model_rope_scaling_frequencies(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        rope_class = type(self.model_tester.base_model_class(config).rotary_emb)
        partial_rotary_factor = config.rope_parameters["full_attention"]["partial_rotary_factor"]

        def set_rope_params(rope_params):
            config.rope_parameters = {
                layer_type: {**rope_params, "partial_rotary_factor": partial_rotary_factor}
                for layer_type in config.layer_types
            }

        scaling_factor = 10
        short_input_length = 10
        long_input_length = int(config.max_position_embeddings * 1.5)
        x = torch.randn(1, dtype=torch.float32, device=torch_device)
        short_positions = torch.arange(short_input_length, device=torch_device).unsqueeze(0)
        long_positions = torch.arange(long_input_length, device=torch_device).unsqueeze(0)

        set_rope_params({"rope_type": "default", "rope_theta": 10_000.0})
        original_rope = rope_class(config).to(torch_device)
        original_cos_short, original_sin_short = original_rope(x, short_positions, "full_attention")
        original_cos_long, original_sin_long = original_rope(x, long_positions, "full_attention")
        torch.testing.assert_close(original_cos_short, original_cos_long[:, :short_input_length])
        torch.testing.assert_close(original_sin_short, original_sin_long[:, :short_input_length])

        set_rope_params({"rope_type": "linear", "factor": scaling_factor, "rope_theta": 10_000.0})
        linear_rope = rope_class(config).to(torch_device)
        linear_cos_short, linear_sin_short = linear_rope(x, short_positions, "full_attention")
        linear_cos_long, linear_sin_long = linear_rope(x, long_positions, "full_attention")
        torch.testing.assert_close(linear_cos_short, linear_cos_long[:, :short_input_length])
        torch.testing.assert_close(linear_sin_short, linear_sin_long[:, :short_input_length])
        for new_position in range(0, long_input_length, scaling_factor):
            original_position = new_position // scaling_factor
            torch.testing.assert_close(linear_cos_long[:, new_position], original_cos_long[:, original_position])
            torch.testing.assert_close(linear_sin_long[:, new_position], original_sin_long[:, original_position])

        set_rope_params({"rope_type": "dynamic", "factor": scaling_factor, "rope_theta": 10_000.0})
        dynamic_rope = rope_class(config).to(torch_device)
        dynamic_cos_short, dynamic_sin_short = dynamic_rope(x, short_positions, "full_attention")
        dynamic_cos_long, dynamic_sin_long = dynamic_rope(x, long_positions, "full_attention")
        torch.testing.assert_close(dynamic_cos_short, original_cos_short)
        torch.testing.assert_close(dynamic_sin_short, original_sin_short)
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(dynamic_cos_long, original_cos_long)
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(dynamic_sin_long, original_sin_long)
        self.assertTrue((dynamic_rope.full_attention_inv_freq <= original_rope.full_attention_inv_freq).all())

        set_rope_params({"rope_type": "yarn", "factor": scaling_factor, "rope_theta": 10_000.0})
        yarn_rope = rope_class(config).to(torch_device)
        yarn_cos_short, yarn_sin_short = yarn_rope(x, short_positions, "full_attention")
        yarn_cos_long, yarn_sin_long = yarn_rope(x, long_positions, "full_attention")
        torch.testing.assert_close(yarn_cos_short, yarn_cos_long[:, :short_input_length])
        torch.testing.assert_close(yarn_sin_short, yarn_sin_long[:, :short_input_length])
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(yarn_cos_short, original_cos_short)
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(yarn_sin_short, original_sin_short)
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(yarn_cos_long, original_cos_long)
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(yarn_sin_long, original_sin_long)

    def test_attention_sink_bias_is_used_by_eager_attention(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.layer_types = ["full_attention", "full_attention"]
        config.mlp_layer_types = ["dense", "dense"]
        config.add_full_attention_sink_bias = True
        config._attn_implementation = "eager"
        model = self.model_tester.causal_lm_class._from_config(config, attn_implementation="eager").to(torch_device)
        model.eval()
        input_ids = inputs_dict["input_ids"].to(torch_device)

        with torch.no_grad():
            baseline = model(input_ids).logits
            for layer in model.model.layers:
                layer.self_attn.attention_sink_bias.fill_(1.0)
            with_sinks = model(input_ids).logits

        self.assertFalse(torch.allclose(baseline, with_sinks))

    def test_sliding_attention_mask_is_used(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.layer_types = ["sliding_attention", "full_attention"]
        config.sliding_window = 3
        config._attn_implementation = "eager"

        model = self.model_tester.base_model_class._from_config(config, attn_implementation="eager").to(torch_device)
        model.eval()
        with torch.no_grad():
            outputs = model(input_ids=inputs_dict["input_ids"].to(torch_device), output_attentions=True)

        sliding_attention = outputs.attentions[0]
        self.assertTrue(torch.all(sliding_attention[:, :, -1, : -config.sliding_window] == 0))

    def test_left_padding_uses_standard_attention_and_position_conventions(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = self.model_tester.causal_lm_class._from_config(config, attn_implementation="eager").to(torch_device)
        model.eval()

        input_ids = inputs_dict["input_ids"].to(torch_device)[:1, :5]
        left_padding = torch.zeros(1, 2, dtype=input_ids.dtype, device=torch_device)
        padded_ids = torch.cat([left_padding, input_ids], dim=1)
        padded_mask = torch.cat([torch.zeros_like(left_padding), torch.ones_like(input_ids)], dim=1)
        position_ids = torch.arange(input_ids.shape[1], device=torch_device).unsqueeze(0)
        padded_position_ids = torch.cat([torch.zeros_like(left_padding), position_ids], dim=1)

        with torch.no_grad():
            unpadded_logits = model(input_ids, position_ids=position_ids, use_cache=False).logits
            padded_logits = model(
                padded_ids,
                attention_mask=padded_mask,
                position_ids=padded_position_ids,
                use_cache=False,
            ).logits

        torch.testing.assert_close(padded_logits[:, 2:], unpadded_logits, rtol=1e-5, atol=1e-5)

    def test_released_config_is_standardized_without_duplicate_fields(self):
        config = AutoConfig.for_model(
            "mimo_v2_flash",
            vocab_size=101,
            hidden_size=32,
            num_hidden_layers=2,
            layernorm_epsilon=1e-4,
            n_routed_experts=8,
            n_shared_experts=None,
            hybrid_layer_pattern=[0, 1],
            moe_layer_freq=[0, 1],
            rope_theta=5_000_000,
            swa_rope_theta=10_000,
            partial_rotary_factor=0.5,
            sliding_window_size=128,
            attention_chunk_size=128,
        )

        self.assertIsInstance(config, MiMoV2FlashConfig)
        self.assertEqual(config.rms_norm_eps, 1e-4)
        self.assertEqual(config.num_experts, 8)
        self.assertEqual(config.layer_types, ["full_attention", "sliding_attention"])
        self.assertEqual(config.mlp_layer_types, ["dense", "sparse"])
        self.assertEqual(config.rope_parameters["full_attention"]["rope_theta"], 5_000_000)
        self.assertEqual(config.rope_parameters["sliding_attention"]["rope_theta"], 10_000)
        for original_name in (
            "layernorm_epsilon",
            "n_routed_experts",
            "n_shared_experts",
            "hybrid_layer_pattern",
            "moe_layer_freq",
            "rope_theta",
            "swa_rope_theta",
            "partial_rotary_factor",
            "sliding_window_size",
            "attention_chunk_size",
        ):
            self.assertFalse(hasattr(config, original_name))

    def test_cached_and_uncached_left_padded_generation_match(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = self.model_tester.causal_lm_class(config).to(torch_device).eval()
        input_ids = inputs_dict["input_ids"].to(torch_device)[:1, :4]
        padding = torch.zeros_like(input_ids[:, :2])
        padded_ids = torch.cat([padding, input_ids], dim=1)
        attention_mask = torch.cat([padding, torch.ones_like(input_ids)], dim=1)

        with torch.no_grad():
            cached = model.generate(
                padded_ids, attention_mask=attention_mask, max_new_tokens=4, do_sample=False, use_cache=True
            )
            uncached = model.generate(
                padded_ids, attention_mask=attention_mask, max_new_tokens=4, do_sample=False, use_cache=False
            )

        self.assertEqual(cached.tolist(), uncached.tolist())
