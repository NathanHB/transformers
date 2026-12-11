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
"""Testing suite for the PyTorch Youtu model."""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import Cache, is_torch_available
from transformers.testing_utils import require_torch

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch
    from safetensors.torch import save_file

    from transformers import AutoConfig, AutoModelForCausalLM, YoutuConfig, YoutuForCausalLM, YoutuModel


class YoutuModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = YoutuModel

    def __init__(
        self,
        parent,
        kv_lora_rank=16,
        q_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
    ):
        super().__init__(parent=parent, hidden_act="silu")
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim


@require_torch
class YoutuModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = YoutuModelTester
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

    @unittest.skip(reason="SDPA cannot dispatch on Flash Attention with different QK and value head dimensions")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    def test_left_padding_matches_unpadded_at_real_positions(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.attention_dropout = 0.0
        config._attn_implementation = "eager"
        model = self.model_tester.causal_lm_class(config).eval()

        input_ids = torch.tensor([[2, 3, 4, 5]])
        padded_ids = torch.tensor([[0, 0, 2, 3, 4, 5]])
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
        with torch.no_grad():
            unpadded = model(input_ids=input_ids, position_ids=torch.arange(2, 6).unsqueeze(0), use_cache=False).logits
            padded = model(
                input_ids=padded_ids,
                attention_mask=attention_mask,
                position_ids=torch.arange(6).unsqueeze(0),
                use_cache=False,
            ).logits
        torch.testing.assert_close(padded[:, 2:], unpadded, rtol=1e-5, atol=1e-5)

    def test_config_only_conversion_and_full_parameter_count(self):
        from transformers.models.youtu.convert_youtu_checkpoint import convert_youtu_checkpoint

        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source"
            output = Path(tmpdir) / "output"
            source.mkdir()
            (source / "config.json").write_text(json.dumps({"model_type": "youtu_llm"}))
            convert_youtu_checkpoint(source, output)

            self.assertEqual([path.name for path in output.iterdir()], ["config.json"])
            config = AutoConfig.from_pretrained(output)
            self.assertIsInstance(config, YoutuConfig)
            with torch.device("meta"):
                model = YoutuForCausalLM(config)
            self.assertEqual(model.num_parameters(), 1_961_560_064)

    def test_checkpoint_conversion(self):
        from transformers.models.youtu.convert_youtu_checkpoint import convert_youtu_checkpoint

        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.tie_word_embeddings = True
        config._attn_implementation = "eager"
        model = YoutuForCausalLM(config).eval()
        state_dict = model.state_dict()
        del state_dict["lm_head.weight"]

        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source"
            output = Path(tmpdir) / "output"
            source.mkdir()
            config_dict = config.to_dict()
            config_dict["model_type"] = "youtu_llm"
            config_dict["auto_map"] = {"AutoModelForCausalLM": "modeling_youtu.YoutuForCausalLM"}
            config_dict["rope_theta"] = config_dict["rope_parameters"]["rope_theta"]
            config_dict["rope_scaling"] = None
            del config_dict["rope_parameters"]
            (source / "config.json").write_text(json.dumps(config_dict))
            (source / "generation_config.json").write_text(
                json.dumps({"do_sample": True, "top_k": 20, "use_cache": False})
            )
            save_file(state_dict, source / "model.safetensors")

            convert_youtu_checkpoint(source, output)
            converted = AutoModelForCausalLM.from_pretrained(output, attn_implementation="eager").eval()
            self.assertTrue(converted.generation_config.do_sample)
            self.assertEqual(converted.generation_config.top_k, 20)
            self.assertFalse(converted.generation_config.use_cache)
            with torch.no_grad():
                expected = model(**inputs, use_cache=False).logits
                actual = converted(**inputs, use_cache=False).logits
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
