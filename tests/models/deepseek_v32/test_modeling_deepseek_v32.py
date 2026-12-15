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

import tempfile
import unittest
from types import SimpleNamespace

from transformers import AutoConfig, Cache, FineGrainedFP8Config, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import DeepseekV32ForCausalLM, DeepseekV32Model
    from transformers.integrations.finegrained_fp8 import Fp8Dequantize


class DeepseekV32ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = DeepseekV32Model

    def __init__(self, parent):
        super().__init__(
            parent=parent,
            hidden_size=128,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=4,
            hidden_act="silu",
            attention_probs_dropout_prob=0.0,
            initializer_range=0.01,
            n_routed_experts=8,
            n_shared_experts=1,
            routed_scaling_factor=2.5,
            kv_lora_rank=64,
            q_lora_rank=64,
            qk_nope_head_dim=64,
            qk_rope_head_dim=32,
            v_head_dim=64,
            n_group=2,
            topk_group=1,
            num_experts_per_tok=2,
            first_k_dense_replace=1,
            index_n_heads=4,
            index_head_dim=64,
            index_topk=4,
            moe_intermediate_size=32,
        )


@require_torch
class DeepseekV32ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = DeepseekV32ModelTester
    test_all_params_have_gradient = False
    model_split_percents = [0.5, 0.7, 0.8]

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        self.assertIsInstance(past_key_values, Cache)
        expected_common_shape = (batch_size, config.num_key_value_heads, seq_length)
        expected_key_shape = expected_common_shape + (config.qk_nope_head_dim + config.qk_rope_head_dim,)
        expected_value_shape = expected_common_shape + (config.v_head_dim,)
        for layer in past_key_values.layers:
            self.assertEqual(layer.keys.shape, expected_key_shape)
            self.assertEqual(layer.values.shape, expected_value_shape)
            self.assertEqual(layer.indexer_keys.shape, (batch_size, seq_length, config.index_head_dim))

    def test_router_correction_bias_at_small_hidden_size(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = DeepseekV32Model(config)
        sparse_layers = [layer for layer in model.layers if hasattr(layer.mlp, "gate")]
        self.assertEqual(len(sparse_layers), config.num_hidden_layers - config.first_k_dense_replace)
        for layer in sparse_layers:
            self.assertEqual(layer.mlp.gate.e_score_correction_bias.shape, (config.n_routed_experts,))

    def test_left_padding_and_cache_match_unpadded(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = DeepseekV32ForCausalLM(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:2].to(torch_device)
        with torch.no_grad():
            expected = model(input_ids, use_cache=False).logits
            padding = torch.full((2, 3), config.pad_token_id, dtype=torch.long, device=torch_device)
            padded_ids = torch.cat([padding, input_ids], dim=1)
            attention_mask = torch.cat([torch.zeros_like(padding), torch.ones_like(input_ids)], dim=1)
            actual = model(padded_ids, attention_mask=attention_mask, use_cache=False).logits[:, 3:]
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)

        with torch.no_grad():
            uncached = model(input_ids, use_cache=False)
            next_token = uncached.logits[:, -1].argmax(-1, keepdim=True)
            cached = model(input_ids, use_cache=True)
            cached_next = model(next_token, past_key_values=cached.past_key_values, use_cache=True)
            uncached_next = model(torch.cat([input_ids, next_token], dim=1), use_cache=False)
        torch.testing.assert_close(cached_next.logits[:, -1], uncached_next.logits[:, -1], rtol=2e-5, atol=2e-5)

    def test_fp8_block_dequantization_with_partial_tiles(self):
        weight = torch.arange(35 * 39, dtype=torch.float32).view(35, 39) / 100
        scale = torch.rand(3, 3) + 0.5
        expanded = scale.repeat_interleave(16, 0).repeat_interleave(16, 1)[:35, :39]
        quantizer = SimpleNamespace(
            quantization_config=FineGrainedFP8Config(weight_block_size=(16, 16), dequantize=True)
        )
        actual = Fp8Dequantize(quantizer)._dequantize_one(
            weight.to(torch.float8_e4m3fn), scale, output_dtype=torch.float32
        )
        expected = weight.to(torch.float8_e4m3fn).float() * expanded
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_released_fp8_config_dequantizes_by_default(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.quantization_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
        with tempfile.TemporaryDirectory() as checkpoint_dir:
            config.save_pretrained(checkpoint_dir)
            converted = AutoConfig.from_pretrained(checkpoint_dir)
            self.assertTrue(converted.quantization_config["dequantize"])


@require_torch
@slow
class DeepseekV32IntegrationTest(unittest.TestCase):
    def test_released_config_parameter_count(self):
        config = AutoConfig.from_pretrained("deepseek-ai/DeepSeek-V3.2-Exp", revision="194c67e12b1b")
        with torch.device("meta"):
            model = DeepseekV32ForCausalLM(config)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 671_877_929_216)
