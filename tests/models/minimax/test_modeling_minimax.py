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
"""Testing suite for the PyTorch MiniMax model."""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import MiniMaxConfig, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch
    from safetensors.torch import save_file

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, MiniMaxForCausalLM, MiniMaxModel
    from transformers.models.minimax.convert_minimax_text_01_to_hf import convert_checkpoint


class MiniMaxModelTester(CausalLMModelTester):
    config_class = MiniMaxConfig
    if is_torch_available():
        base_model_class = MiniMaxModel
        causal_lm_class = MiniMaxForCausalLM

    def __init__(self, parent):
        super().__init__(
            parent,
            hidden_size=24,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=32,
            hidden_act="silu",
        )
        self.head_dim = 8
        self.rotary_dim = 4
        self.num_local_experts = 4
        self.layer_types = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
        self.rope_theta = 10000.0
        self.layernorm_full_attention_alpha = 1.3
        self.layernorm_full_attention_beta = 0.9
        self.layernorm_linear_attention_alpha = 1.2
        self.layernorm_linear_attention_beta = 0.8
        self.layernorm_mlp_alpha = 1.1
        self.layernorm_mlp_beta = 0.7
        self.shared_intermediate_size = 0

    def get_config(self):
        layer_types = self.layer_types
        self.layer_types = [layer_types[layer_idx % len(layer_types)] for layer_idx in range(self.num_hidden_layers)]
        try:
            return super().get_config()
        finally:
            self.layer_types = layer_types


@require_torch
class MiniMaxModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = MiniMaxModelTester
    all_model_classes = (MiniMaxModel, MiniMaxForCausalLM) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": MiniMaxModel, "text-generation": MiniMaxForCausalLM} if is_torch_available() else {}
    )

    def _check_past_key_values_for_generate(self, batch_size, decoder_past_key_values, cache_length, config):
        self.assertEqual(len(decoder_past_key_values.key_cache), config.num_hidden_layers)
        for layer_idx, layer_type in enumerate(config.layer_types):
            key = decoder_past_key_values.key_cache[layer_idx]
            value = decoder_past_key_values.value_cache[layer_idx]
            state = decoder_past_key_values.get_linear_state(layer_idx)
            if layer_type == "linear_attention":
                self.assertEqual(key.numel(), 0)
                self.assertEqual(value.numel(), 0)
                self.assertEqual(
                    state.shape,
                    (batch_size, config.num_attention_heads, config.head_dim, config.head_dim),
                )
                self.assertEqual(state.dtype, torch.float32)
            else:
                expected_shape = (batch_size, config.num_key_value_heads, cache_length, config.head_dim)
                self.assertEqual(key.shape, expected_shape)
                self.assertEqual(value.shape, expected_shape)
                self.assertIsNone(state)

    def test_attention_outputs(self):
        layer_types = self.model_tester.layer_types
        self.model_tester.layer_types = ["full_attention"] * self.model_tester.num_hidden_layers
        try:
            super().test_attention_outputs()
        finally:
            self.model_tester.layer_types = layer_types

    def test_past_key_values_format(self):
        batch_size = self.model_tester.batch_size
        seq_length = self.model_tester.seq_length
        cache_shapes = []
        for layer_type in self.model_tester.layer_types:
            if layer_type == "linear_attention":
                cache_shapes.append([(0,), (0,)])
            else:
                shape = (batch_size, self.model_tester.num_key_value_heads, seq_length, self.model_tester.head_dim)
                cache_shapes.append([shape, shape])
        super().test_past_key_values_format(custom_all_cache_shapes=cache_shapes)

    def test_cached_and_uncached_next_token(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiniMaxForCausalLM(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:1]
        attention_mask = torch.ones_like(input_ids)
        with torch.no_grad():
            full_logits = model(input_ids, attention_mask=attention_mask, use_cache=False).logits[:, -1]
            prefill = model(input_ids[:, :-1], use_cache=True)
            cached = model(
                input_ids[:, -1:],
                attention_mask=attention_mask,
                past_key_values=prefill.past_key_values,
                use_cache=True,
            ).logits[:, 0]
        torch.testing.assert_close(cached, full_logits, rtol=1e-5, atol=2e-5)

    def test_lightning_attention_multiple_blocks(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiniMaxForCausalLM(config).to(torch_device).eval()
        input_ids = torch.randint(0, config.vocab_size, (1, 260), device=torch_device)
        with torch.no_grad():
            full_logits = model(input_ids, use_cache=False).logits[:, -1]
            prefill = model(input_ids[:, :-1], use_cache=True)
            cached_logits = model(input_ids[:, -1:], past_key_values=prefill.past_key_values, use_cache=True).logits[
                :, 0
            ]
        torch.testing.assert_close(cached_logits, full_logits, rtol=2e-5, atol=5e-5)

    def test_left_padding_does_not_leak_into_real_tokens(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiniMaxForCausalLM(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:1]
        padding = torch.zeros((1, 3), dtype=input_ids.dtype, device=input_ids.device)
        padded_ids = torch.cat((padding, input_ids), dim=1)
        padded_mask = padded_ids.ne(config.pad_token_id).long()
        padded_positions = padded_mask.cumsum(-1) - 1
        padded_positions = padded_positions.masked_fill(padded_mask == 0, 0)
        with torch.no_grad():
            unpadded = model(input_ids, use_cache=False).logits
            padded = model(
                padded_ids,
                attention_mask=padded_mask,
                position_ids=padded_positions,
                use_cache=False,
            ).logits[:, 3:]
        torch.testing.assert_close(padded, unpadded, rtol=2e-5, atol=5e-5)

    def test_default_positions_are_not_shifted_for_padding(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiniMaxForCausalLM(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:1]
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1]], device=input_ids.device)
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        with torch.no_grad():
            default = model(input_ids, attention_mask=attention_mask, use_cache=False).logits
            explicit = model(input_ids, attention_mask=attention_mask, position_ids=positions, use_cache=False).logits
        torch.testing.assert_close(default, explicit, rtol=0, atol=0)

    def test_router_logits_and_aux_loss(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.output_router_logits = True
        model = MiniMaxForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model(**inputs)
        self.assertEqual(len(outputs.router_logits), config.num_hidden_layers)
        self.assertEqual(
            outputs.router_logits[0].shape,
            (self.model_tester.batch_size * self.model_tester.seq_length, config.num_local_experts),
        )
        self.assertTrue(torch.isfinite(outputs.aux_loss))

    def test_conversion_config_and_weights(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = MiniMaxForCausalLM(config).to(torch_device).eval()
        source_config = config.to_dict()
        source_config["model_type"] = "minimax_text_01"
        source_config["architectures"] = ["MiniMaxText01ForCausalLM"]
        source_config["attn_type_list"] = [0 if layer == "linear_attention" else 1 for layer in config.layer_types]
        source_config["auto_map"] = {"AutoConfig": "configuration_minimax_text_01.MiniMaxText01Config"}
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as output_dir:
            with Path(source_dir, "config.json").open("w") as file:
                json.dump(source_config, file)
            save_file(model.state_dict(), str(Path(source_dir, "model.safetensors")))

            native_config = AutoConfig.from_pretrained(source_dir)
            self.assertEqual(native_config.model_type, "minimax")
            self.assertFalse(hasattr(native_config, "attn_type_list"))
            self.assertFalse(hasattr(native_config, "auto_map"))
            native_model = AutoModelForCausalLM.from_pretrained(source_dir).to(torch_device).eval()
            with torch.no_grad():
                native_logits = native_model(**inputs).logits
                expected = model(**inputs).logits
            torch.testing.assert_close(native_logits, expected, rtol=0, atol=0)

            convert_checkpoint(source_dir, output_dir)

            converted_config = AutoConfig.from_pretrained(output_dir)
            self.assertIsInstance(converted_config, MiniMaxConfig)
            self.assertEqual(converted_config.layer_types, config.layer_types)
            self.assertFalse(hasattr(converted_config, "attn_type_list"))
            self.assertFalse(hasattr(converted_config, "auto_map"))
            converted_model = AutoModelForCausalLM.from_pretrained(output_dir).to(torch_device).eval()
            with torch.no_grad():
                expected = model(**inputs).logits
                actual = converted_model(**inputs).logits
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_conversion_config_only(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        source_config = config.to_dict()
        source_config["model_type"] = "minimax_text_01"
        source_config["attn_type_list"] = [0 if layer == "linear_attention" else 1 for layer in config.layer_types]
        with tempfile.TemporaryDirectory() as source_dir, tempfile.TemporaryDirectory() as output_dir:
            with Path(source_dir, "config.json").open("w") as file:
                json.dump(source_config, file)
            convert_checkpoint(source_dir, output_dir)
            self.assertTrue(Path(output_dir, "config.json").is_file())
            self.assertEqual({path.name for path in Path(output_dir).iterdir()}, {"config.json"})
            converted = AutoConfig.from_pretrained(output_dir)
            self.assertEqual(converted.num_hidden_layers, config.num_hidden_layers)


@require_torch
class MiniMaxIntegrationTest(unittest.TestCase):
    model_id = "MiniMaxAI/MiniMax-Text-01"
    revision = "c07865bfdb4d"
    expected_logits = None
    expected_generation = None

    @slow
    def test_released_checkpoint_logits_and_generation(self):
        if self.expected_logits is None or self.expected_generation is None:
            self.skipTest("Expected values must be filled from a full-weight run of the original implementation.")

        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            revision=self.revision,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            low_cpu_mem_usage=True,
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        tokenizer.padding_side = "left"
        inputs = tokenizer(["MiniMax combines", "Hello"], return_tensors="pt", padding=True)
        inputs = {name: tensor.to(model.device) for name, tensor in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs, use_cache=False).logits
            generated = model.generate(**inputs, max_new_tokens=8, do_sample=False)

        torch.testing.assert_close(
            logits[:, -1, :4].float().cpu(),
            self.expected_logits,
            rtol=1e-3,
            atol=1e-3,
        )
        self.assertEqual(generated.cpu().tolist(), self.expected_generation)


if __name__ == "__main__":
    unittest.main()
