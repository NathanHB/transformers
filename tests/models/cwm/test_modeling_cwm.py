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
"""Testing suite for the PyTorch CWM model."""

import gc
import tempfile
import unittest
from pathlib import Path

from transformers import AutoConfig, AutoModelForCausalLM, CwmConfig, is_torch_available, set_seed
from transformers.models.cwm.convert_cwm_to_hf import convert_cwm_checkpoint
from transformers.testing_utils import (
    cleanup,
    require_read_token,
    require_torch,
    require_torch_accelerator,
    slow,
    torch_device,
)

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import CwmForCausalLM, CwmModel, LlamaForCausalLM


class CwmModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = CwmModel


@require_torch
class CwmModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = CwmModelTester
    pipeline_model_mapping = (
        {"feature-extraction": CwmModel, "text-generation": CwmForCausalLM} if is_torch_available() else {}
    )

    def test_default_layer_pattern(self):
        config = CwmConfig(num_hidden_layers=7)
        self.assertEqual(
            config.layer_types,
            [
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
        )


@require_torch
class CwmIntegrationTest(unittest.TestCase):
    model_id = "facebook/cwm"
    revision = "35e58094e5"

    def get_config(self):
        return CwmConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=128,
            rope_scaling={
                "factor": 4.0,
                "high_freq_factor": 4.0,
                "low_freq_factor": 1.0,
                "original_max_position_embeddings": 32,
                "rope_type": "llama3",
            },
            sliding_window=2,
        )

    def get_model(self):
        set_seed(0)
        config = self.get_config()
        config._attn_implementation = "eager"
        return CwmForCausalLM(config).eval()

    def test_sliding_window_attention_mask(self):
        model = self.get_model()
        input_ids = torch.tensor([[3, 17, 42, 9, 5, 61, 7]])
        sliding_window = model.config.sliding_window
        sliding_mask = torch.zeros((input_ids.shape[1], input_ids.shape[1]), dtype=torch.bool)
        for index in range(input_ids.shape[1]):
            sliding_mask[index, max(0, index - sliding_window + 1) : index + 1] = True

        with torch.no_grad():
            attentions = model(input_ids, output_attentions=True, use_cache=False).attentions
        for layer_attention, layer_type in zip(attentions, model.config.layer_types):
            if layer_type == "sliding_attention":
                self.assertTrue((layer_attention[:, :, ~sliding_mask] == 0).all())
            else:
                self.assertFalse((layer_attention[:, :, ~sliding_mask] == 0).all())

    def test_left_padding_with_real_positions(self):
        model = self.get_model()
        sequences = [[3, 17, 42], [7, 8, 9, 5, 61]]
        input_ids = torch.tensor([[0, 0] + sequences[0], sequences[1]])
        attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
        position_ids = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 0)

        with torch.no_grad():
            padded_logits = model(
                input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
            ).logits
            expected = [model(torch.tensor([sequence]), use_cache=False).logits[0] for sequence in sequences]

        for batch_index, sequence in enumerate(sequences):
            torch.testing.assert_close(
                padded_logits[batch_index, -len(sequence) :], expected[batch_index], rtol=1e-5, atol=1e-5
            )

    def test_left_padded_cached_and_uncached_greedy_generation(self):
        model = self.get_model()
        input_ids = torch.tensor([[0, 0, 3, 17, 42], [7, 8, 9, 5, 61]])
        # Zero is a valid token in this synthetic checkpoint, so set the mask explicitly.
        attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])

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
        self.assertEqual(cached.tolist(), uncached.tolist())

    def test_hub_checkpoint_conversion(self):
        model = self.get_model()
        input_ids = torch.tensor([[3, 17, 42, 9]])
        with torch.no_grad():
            expected = model(input_ids, use_cache=False).logits

        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source"
            converted = Path(tmpdir) / "converted"
            config_only = Path(tmpdir) / "config-only-source"
            config_only_output = Path(tmpdir) / "config-only-output"
            model.config.model_type = "llama"
            model.config.architectures = ["LlamaForCausalLM"]
            model.save_pretrained(source)
            config_only.mkdir()
            (config_only / "config.json").write_text((source / "config.json").read_text())

            convert_cwm_checkpoint(config_only, config_only_output)
            self.assertEqual([path.name for path in config_only_output.iterdir()], ["config.json"])
            converted_config = AutoConfig.from_pretrained(config_only_output)
            self.assertIsInstance(converted_config, CwmConfig)
            self.assertEqual(converted_config.model_type, "cwm")
            self.assertFalse(hasattr(converted_config, "pretraining_tp"))

            convert_cwm_checkpoint(source, converted)
            converted_model = AutoModelForCausalLM.from_pretrained(converted, attn_implementation="eager")
            self.assertIsInstance(converted_model, CwmForCausalLM)
            with torch.no_grad():
                actual = converted_model(input_ids, use_cache=False).logits
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@require_torch_accelerator
@require_read_token
class CwmReleasedIntegrationTest(unittest.TestCase):
    model_id = "facebook/cwm"
    revision = "35e58094e5"

    def tearDown(self):
        cleanup(torch_device, gc_collect=True)

    @slow
    def test_released_logits_and_greedy_generation(self):
        input_ids = [128000, 1525, 306, 4658, 278, 6593, 310, 2834, 338]
        reference = LlamaForCausalLM.from_pretrained(
            self.model_id,
            revision=self.revision,
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="eager",
        )
        input_ids = torch.tensor([input_ids], device=reference.device)
        with torch.no_grad():
            expected_logits = reference(input_ids, logits_to_keep=2, use_cache=False).logits[..., :30].float().cpu()
            expected_generation = reference.generate(input_ids, max_new_tokens=8, do_sample=False).cpu()
        del reference
        gc.collect()

        model = CwmForCausalLM.from_pretrained(
            self.model_id,
            revision=self.revision,
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation="eager",
        )
        input_ids = input_ids.to(model.device)
        with torch.no_grad():
            actual_logits = model(input_ids, logits_to_keep=2, use_cache=False).logits[..., :30].float().cpu()
            actual_generation = model.generate(input_ids, max_new_tokens=8, do_sample=False).cpu()

        torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-4, atol=1e-4)
        self.assertEqual(actual_generation.tolist(), expected_generation.tolist())
