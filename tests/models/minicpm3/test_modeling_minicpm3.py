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
"""Testing suite for the PyTorch MiniCPM3 model."""

import copy
import unittest

from transformers import AutoTokenizer, is_torch_available
from transformers.testing_utils import require_torch, require_torch_accelerator, slow, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import Cache, MiniCPM3Config, MiniCPM3ForCausalLM, MiniCPM3Model


class MiniCPM3ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = MiniCPM3Model

    def __init__(
        self,
        parent,
        kv_lora_rank=8,
        q_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        scale_emb=1,
        dim_model_base=16,
        scale_depth=1.4,
    ):
        super().__init__(parent=parent)
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.scale_emb = scale_emb
        self.dim_model_base = dim_model_base
        self.scale_depth = scale_depth
        factors = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7]
        self.rope_parameters = {"rope_type": "default", "rope_theta": 10000.0}
        self.longrope_parameters = {
            "rope_type": "longrope",
            "rope_theta": 10000.0,
            "short_factor": factors,
            "long_factor": [2 * factor for factor in factors],
            "original_max_position_embeddings": self.max_position_embeddings,
            "factor": 1.0,
        }


@require_torch
class MiniCPM3ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = MiniCPM3ModelTester
    model_split_percents = [0.5, 0.7, 0.8]
    training_overfit_steps = 500

    # used in `test_torch_compile_for_training`
    _torch_compile_train_cls = MiniCPM3ForCausalLM if is_torch_available() else None

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        self.assertIsInstance(past_key_values, Cache)

        expected_common_shape = (batch_size, config.num_attention_heads, seq_length)
        expected_key_shape = expected_common_shape + (config.qk_nope_head_dim + config.qk_rope_head_dim,)
        expected_value_shape = expected_common_shape + (config.v_head_dim,)

        for layer in past_key_values.layers:
            self.assertEqual(layer.keys.shape, expected_key_shape)
            self.assertEqual(layer.values.shape, expected_value_shape)

    def test_embedding_scale(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.scale_emb = 12
        model = MiniCPM3Model(config).to(torch_device).eval()
        input_ids = torch.tensor([[1, 2, 3, 4, 5]], device=torch_device)
        with torch.no_grad():
            inputs_embeds = model.embed_tokens(input_ids) * config.scale_emb
            output_from_ids = model(input_ids=input_ids)
            output_from_embeds = model(inputs_embeds=inputs_embeds)
        torch.testing.assert_close(output_from_ids.last_hidden_state, output_from_embeds.last_hidden_state)

    def test_latent_attention_norm_epsilon(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiniCPM3Model(config)
        attention = model.layers[0].self_attn
        self.assertEqual(attention.q_a_layernorm.variance_epsilon, 1e-6)
        self.assertEqual(attention.kv_a_layernorm.variance_epsilon, 1e-6)
        self.assertEqual(model.layers[0].input_layernorm.variance_epsilon, config.rms_norm_eps)

    def test_legacy_remote_config_dimensions(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config_dict = config.to_dict()
        config_dict["head_dim"] = 999
        config_dict["v_head_dim"] = 999
        config_dict["rope_scaling"] = {"type": "longrope", **self.model_tester.longrope_parameters}
        config = MiniCPM3Config.from_dict(config_dict)
        self.assertEqual(config.head_dim, config.qk_rope_head_dim)
        self.assertEqual(config.v_head_dim, config.hidden_size // config.num_attention_heads)
        self.assertEqual(config.rope_parameters["rope_type"], "longrope")
        self.assertNotIn("type", config.rope_parameters)

    def test_left_padding_only_masks_attention(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.num_hidden_layers = 2
        config.rope_parameters = copy.deepcopy(self.model_tester.longrope_parameters)
        model = MiniCPM3ForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[0, 0, 3, 4, 5]], device=torch_device)
        changed_padding = torch.tensor([[1, 2, 3, 4, 5]], device=torch_device)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1]], device=torch_device)
        position_ids = torch.arange(input_ids.shape[1], device=torch_device).unsqueeze(0)

        with torch.no_grad():
            output = model(input_ids, attention_mask=attention_mask)
            output_changed_padding = model(changed_padding, attention_mask=attention_mask)
            output_explicit_positions = model(input_ids, attention_mask=attention_mask, position_ids=position_ids)

        torch.testing.assert_close(output.logits[:, 2:], output_changed_padding.logits[:, 2:])
        torch.testing.assert_close(output.logits, output_explicit_positions.logits)


@slow
@require_torch_accelerator
class MiniCPM3IntegrationTest(unittest.TestCase):
    def test_openbmb_checkpoint_without_remote_code(self):
        checkpoint = "openbmb/MiniCPM3-4B"
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        model = MiniCPM3ForCausalLM.from_pretrained(
            checkpoint,
            device_map=torch_device,
            dtype=torch.bfloat16,
        )
        inputs = tokenizer("MiniCPM3 is", return_tensors="pt").to(model.device)
        generated = model.generate(**inputs, max_new_tokens=10, do_sample=False)
        self.assertEqual(generated.shape, (1, inputs.input_ids.shape[1] + 10))
        self.assertIsInstance(tokenizer.decode(generated[0]), str)
