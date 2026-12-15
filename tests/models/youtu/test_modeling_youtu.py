# Copyright 2025 Tencent Youtu Lab and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Youtu model."""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import AutoConfig, AutoModelForCausalLM, is_torch_available
from transformers.testing_utils import require_torch

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch
    from safetensors.torch import save_file

    from transformers import Cache, YoutuConfig, YoutuForCausalLM, YoutuModel
    from transformers.models.youtu.convert_youtu_weights_to_hf import convert_youtu_checkpoint


class YoutuModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = YoutuModel

    def __init__(self, parent):
        super().__init__(parent=parent, hidden_act="silu")
        self.kv_lora_rank = 16
        self.q_lora_rank = 16
        self.qk_nope_head_dim = 16
        self.qk_rope_head_dim = 16
        self.v_head_dim = 16
        self.rope_interleave = True


@require_torch
class YoutuModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = YoutuModelTester
    model_split_percents = [0.5, 0.7, 0.8]

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        self.assertIsInstance(past_key_values, Cache)
        expected_common_shape = (batch_size, config.num_key_value_heads, seq_length)
        expected_key_shape = expected_common_shape + (config.qk_nope_head_dim + config.qk_rope_head_dim,)
        expected_value_shape = expected_common_shape + (config.v_head_dim,)
        for layer in past_key_values.layers:
            self.assertEqual(layer.keys.shape, expected_key_shape)
            self.assertEqual(layer.values.shape, expected_value_shape)

    def test_convert_released_config_without_weights(self):
        original_config = YoutuConfig().to_dict()
        for key in ("dtype", "head_dim", "model_type", "qk_head_dim", "rope_parameters", "transformers_version"):
            original_config.pop(key, None)
        original_config.update(
            auto_map={"AutoConfig": "configuration_youtu.YoutuConfig"},
            initializer_range=None,
            embedding_initializer_range=None,
            model_type="youtu_llm",
            rope_scaling=None,
            rope_theta=1600000,
            torch_dtype="bfloat16",
        )
        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            with open(Path(input_dir) / "config.json", "w") as file:
                json.dump(original_config, file)
            convert_youtu_checkpoint(input_dir, output_dir)

            self.assertEqual([path.name for path in Path(output_dir).iterdir()], ["config.json"])
            config = AutoConfig.from_pretrained(output_dir)
            self.assertIsInstance(config, YoutuConfig)
            self.assertEqual(config.model_type, "youtu")
            self.assertEqual(config.rope_parameters, {"rope_type": "default", "rope_theta": 1600000})
            self.assertIsNone(config.initializer_range)
            self.assertIsNone(config.embedding_initializer_range)
            self.assertNotIn("auto_map", config.to_dict())
            self.assertNotIn("rope_scaling", config.to_dict())
            self.assertNotIn("rope_theta", config.to_dict())
            with torch.device("meta"):
                model = YoutuForCausalLM(config)
            self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 1_961_560_064)

    def test_convert_released_weights(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        config.tie_word_embeddings = True
        model = YoutuForCausalLM(config).eval()
        state_dict = model.state_dict()
        del state_dict["lm_head.weight"]

        original_config = config.to_dict()
        for key in ("dtype", "model_type", "rope_parameters", "transformers_version"):
            original_config.pop(key, None)
        original_config.update(
            auto_map={"AutoConfig": "configuration_youtu.YoutuConfig"},
            model_type="youtu_llm",
            rope_scaling=None,
            rope_theta=config.rope_parameters["rope_theta"],
            torch_dtype="float32",
        )

        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            with open(Path(input_dir) / "config.json", "w") as file:
                json.dump(original_config, file)
            save_file(state_dict, str(Path(input_dir) / "model.safetensors"))
            convert_youtu_checkpoint(input_dir, output_dir)
            converted_model = AutoModelForCausalLM.from_pretrained(
                output_dir, attn_implementation="eager", dtype=torch.float32
            ).eval()

        with torch.no_grad():
            expected = model(**inputs, use_cache=False).logits
            actual = converted_model(**inputs, use_cache=False).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
