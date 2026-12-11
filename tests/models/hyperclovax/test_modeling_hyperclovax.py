# Copyright 2026 NAVER Corp. and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch HyperCLOVAX model."""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import AutoModelForCausalLM, is_torch_available
from transformers.testing_utils import require_torch

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import HyperCLOVAXConfig, HyperCLOVAXForCausalLM, HyperCLOVAXModel
    from transformers.models.hyperclovax.convert_hyperclovax_to_hf import convert_hyperclovax_checkpoint


class HyperCLOVAXModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = HyperCLOVAXModel

    def __init__(self, parent):
        super().__init__(parent=parent)
        self.hidden_act = "silu"
        self.num_key_value_heads = 2
        self.attention_dropout = 0.0
        self.embedding_multiplier = 1.0
        self.logits_scaling = 1.0
        self.attention_multiplier = self.head_dim**-0.5
        self.residual_multiplier = 1.0
        self.use_post_norm = True


@require_torch
class HyperCLOVAXModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = HyperCLOVAXModelTester
    model_split_percents = [0.5, 0.7, 0.8]
    _torch_compile_train_cls = HyperCLOVAXForCausalLM if is_torch_available() else None

    def test_left_padding_with_cache(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        torch.manual_seed(0)
        model = HyperCLOVAXForCausalLM(config).eval()
        input_ids = torch.tensor([[0, 0, 4, 5, 6], [3, 4, 5, 6, 7]])
        attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])

        with torch.no_grad():
            full_logits = model(input_ids, attention_mask=attention_mask, use_cache=False).logits
            past_key_values = None
            cached_logits = []
            for index in range(input_ids.shape[1]):
                outputs = model(
                    input_ids[:, index : index + 1],
                    attention_mask=attention_mask[:, : index + 1],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                cached_logits.append(outputs.logits)
                past_key_values = outputs.past_key_values

        cached_logits = torch.cat(cached_logits, dim=1)
        real_tokens = attention_mask.bool()
        torch.testing.assert_close(cached_logits[real_tokens], full_logits[real_tokens], atol=1e-5, rtol=1e-5)

    def test_config_only_conversion(self):
        original_config = {
            "architectures": ["HyperCLOVAXForCausalLM"],
            "auto_map": {"AutoConfig": "configuration_hyperclovax.HyperCLOVAXConfig"},
            "model_type": "hyperclovax",
            "vocab_size": 99,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "max_position_embeddings": 128,
            "rope_theta": 100000000,
            "rope_scaling": None,
            "attention_multiplier": 0.0078125,
            "embedding_multiplier": 10.0,
            "residual_multiplier": 1.0,
            "logits_scaling": 0.125,
            "use_post_norm": True,
            "pretraining_tp": 1,
            "attn_pdrop": 0.0,
            "embd_pdrop": 0.0,
            "resid_pdrop": 0.0,
            "summary_first_dropout": 0.0,
            "end_token_id": 98,
        }
        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            with open(Path(input_dir) / "config.json", "w") as file:
                json.dump(original_config, file)
            convert_hyperclovax_checkpoint(input_dir, output_dir)

            self.assertEqual([path.name for path in Path(output_dir).iterdir()], ["config.json"])
            config = HyperCLOVAXConfig.from_pretrained(output_dir)
            self.assertEqual(config.rope_parameters["rope_theta"], 100000000)
            self.assertEqual(config.rope_parameters["rope_type"], "default")
            for field in ("auto_map", "pretraining_tp", "end_token_id"):
                self.assertFalse(hasattr(config, field))
            self.assertNotIn("rope_theta", config.to_dict())
            self.assertNotIn("rope_scaling", config.to_dict())

    def test_checkpoint_conversion(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        torch.manual_seed(0)
        model = HyperCLOVAXForCausalLM(config).eval()
        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            model.save_pretrained(input_dir)
            convert_hyperclovax_checkpoint(input_dir, output_dir)
            converted_model = AutoModelForCausalLM.from_pretrained(output_dir, attn_implementation="eager").eval()

        with torch.no_grad():
            expected = model(**inputs, use_cache=False).logits
            actual = converted_model(**inputs, use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_released_parameter_count(self):
        config = HyperCLOVAXConfig(
            vocab_size=110592,
            hidden_size=6144,
            intermediate_size=14336,
            num_hidden_layers=38,
            num_attention_heads=48,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=131072,
            rope_parameters={"rope_theta": 100000000, "rope_type": "default"},
            use_post_norm=True,
            pad_token_id=100257,
            bos_token_id=100257,
            eos_token_id=100257,
        )
        with torch.device("meta"):
            model = HyperCLOVAXForCausalLM(config)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 14_748_112_896)


if __name__ == "__main__":
    unittest.main()
