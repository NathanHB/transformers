# Copyright 2024 The OpenBMB team and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch MiniCPM3 model."""

import copy
import math
import tempfile
import unittest

from transformers import AutoConfig, AutoModelForCausalLM, Cache, MiniCPM3Config, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import MiniCPM3ForCausalLM, MiniCPM3Model
    from transformers.models.minicpm3.modeling_minicpm3 import MiniCPM3RotaryEmbedding


class MiniCPM3ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = MiniCPM3Model

    def __init__(
        self,
        parent,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        q_lora_rank=24,
        kv_lora_rank=16,
        scale_emb=12,
        dim_model_base=16,
        scale_depth=1.4,
        tie_word_embeddings=True,
    ):
        super().__init__(parent=parent)
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.scale_emb = scale_emb
        self.dim_model_base = dim_model_base
        self.scale_depth = scale_depth
        self.tie_word_embeddings = tie_word_embeddings


@require_torch
class MiniCPM3ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = MiniCPM3ModelTester
    model_split_percents = [0.5, 0.7, 0.8]
    training_overfit_steps = 500

    @staticmethod
    def _prepare_config_headdim(config, requested_dim):
        config = copy.deepcopy(config)
        config.attention_dropout = 0.0
        if requested_dim > config.qk_rope_head_dim:
            config.qk_rope_head_dim = requested_dim
            config.qk_nope_head_dim = max(config.qk_nope_head_dim, requested_dim)
            config.v_head_dim = max(config.v_head_dim, requested_dim)
            config.head_dim = requested_dim
            config.q_lora_rank = max(config.q_lora_rank, requested_dim * 4)
            config.kv_lora_rank = max(config.kv_lora_rank, requested_dim * 2)
            config.hidden_size = max(config.hidden_size, config.num_attention_heads * requested_dim)
        return config

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        self.assertIsInstance(past_key_values, Cache)
        expected_common_shape = (batch_size, config.num_key_value_heads, seq_length)
        expected_key_shape = expected_common_shape + (config.qk_nope_head_dim + config.qk_rope_head_dim,)
        expected_value_shape = expected_common_shape + (config.v_head_dim,)

        for layer in past_key_values.layers:
            self.assertEqual(layer.keys.shape, expected_key_shape)
            self.assertEqual(layer.values.shape, expected_value_shape)

    def test_minicpm3_scaling_and_norm_epsilon(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiniCPM3ForCausalLM(config).to(torch_device).eval()
        input_ids = inputs["input_ids"].to(torch_device)

        with torch.no_grad():
            embeddings = model.model.embed_tokens(input_ids)
            expected_embeddings = (
                torch.nn.functional.embedding(input_ids, model.model.embed_tokens.weight, model.model.padding_idx)
                * config.scale_emb
            )
            torch.testing.assert_close(embeddings, expected_embeddings)

            outputs = model.model(input_ids=input_ids, use_cache=False)
            logits = model(input_ids=input_ids, use_cache=False).logits
            expected_logits = model.lm_head(
                outputs.last_hidden_state / (config.hidden_size / config.dim_model_base)
            ).float()
            torch.testing.assert_close(logits, expected_logits)

        expected_residual_multiplier = config.scale_depth / math.sqrt(config.num_hidden_layers)
        for layer in model.model.layers:
            self.assertEqual(layer.residual_multiplier, expected_residual_multiplier)
            self.assertEqual(layer.self_attn.q_a_layernorm.variance_epsilon, 1e-6)
            self.assertEqual(layer.self_attn.kv_a_layernorm.variance_epsilon, 1e-6)
            self.assertEqual(layer.input_layernorm.variance_epsilon, config.rms_norm_eps)
            self.assertEqual(layer.post_attention_layernorm.variance_epsilon, config.rms_norm_eps)

    def test_left_padding_uses_standard_attention_mask(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiniCPM3ForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[3, 17, 9, 42, 5], [7, 31, 12, 66, 2]], device=torch_device)
        left_ids = torch.tensor([[0, 0, 3, 17, 9, 42, 5], [0, 0, 7, 31, 12, 66, 2]], device=torch_device)
        left_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 1]], device=torch_device)

        with torch.no_grad():
            unpadded_logits = model(input_ids=input_ids, use_cache=False).logits
            padded_logits = model(input_ids=left_ids, attention_mask=left_mask, use_cache=False).logits

        # Padding changes no position IDs or residual states. It only masks attention scores;
        # RoPE makes the common real-token suffix invariant to the shared position offset.
        torch.testing.assert_close(padded_logits[0, 2:], unpadded_logits[0], rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(padded_logits[1, 2:], unpadded_logits[1], rtol=2e-5, atol=2e-5)

    def test_longrope_matches_original_frequency_computation(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.max_position_embeddings = 16
        config.rope_parameters = {
            "rope_type": "longrope",
            "rope_theta": 10000.0,
            "short_factor": [1.0, 1.25, 1.5, 2.0],
            "long_factor": [1.0, 1.5, 2.0, 3.0],
            "original_max_position_embeddings": 8,
        }
        rotary = MiniCPM3RotaryEmbedding(config).to(torch_device)
        hidden_states = torch.zeros(1, 1, 16, config.hidden_size, device=torch_device)
        position_ids = torch.arange(16, device=torch_device).unsqueeze(0)

        with torch.no_grad():
            cos, sin = rotary(hidden_states, position_ids)

        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, config.qk_rope_head_dim, 2, dtype=torch.float32) / config.qk_rope_head_dim)
        )
        positions = torch.arange(16, dtype=torch.float32)
        ext_factors = torch.tensor(config.rope_parameters["long_factor"], dtype=torch.float32)
        freqs = torch.outer(positions, 1.0 / ext_factors) * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        scale = math.sqrt(1 + math.log(2) / math.log(8))
        expected_cos = (emb.cos() * scale).unsqueeze(0).to(torch_device)
        expected_sin = (emb.sin() * scale).unsqueeze(0).to(torch_device)
        torch.testing.assert_close(cos, expected_cos, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(sin, expected_sin, rtol=1e-6, atol=1e-6)

    def test_released_config_and_direct_checkpoint_loading(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiniCPM3ForCausalLM(config).to(torch_device).eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir, safe_serialization=False)
            loaded_config = AutoConfig.from_pretrained(tmpdir)
            self.assertIsInstance(loaded_config, MiniCPM3Config)
            loaded_model = AutoModelForCausalLM.from_pretrained(tmpdir, attn_implementation="eager").to(torch_device)
            self.assertIsInstance(loaded_model, MiniCPM3ForCausalLM)
            self.assertEqual(set(model.state_dict()), set(loaded_model.state_dict()))
            for name, weight in model.state_dict().items():
                torch.testing.assert_close(weight, loaded_model.state_dict()[name])

    def test_released_parameter_count(self):
        config = MiniCPM3Config()
        with torch.device("meta"):
            model = MiniCPM3ForCausalLM(config)
        self.assertEqual(model.num_parameters(), 4_073_875_968)


if __name__ == "__main__":
    unittest.main()
