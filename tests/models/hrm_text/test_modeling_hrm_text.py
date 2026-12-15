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
"""Testing suite for the PyTorch HRM-Text model."""

import copy
import unittest

from transformers import is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import HrmTextForCausalLM, HrmTextModel


class HrmTextModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = HrmTextModel

    def __init__(self, parent):
        super().__init__(parent=parent, batch_size=3, hidden_act="silu", intermediate_size=64)
        self.num_layers_per_stack = 2
        self.H_cycles = 2
        self.L_cycles = 3
        self.L_bp_steps = [0, 3]
        self.num_hidden_layers = self.num_layers_per_stack
        self.expected_num_hidden_layers = 1 + self.num_layers_per_stack * self.H_cycles * (self.L_cycles + 1)
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.embedding_scale = self.hidden_size**0.5
        self.prefix_lm = True
        self.attention_dropout = 0.0


@require_torch
class HrmTextModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = HrmTextModelTester
    # The original architecture deliberately uses truncated backpropagation through its reasoning cycles.
    test_all_params_have_gradient = False
    training_overfit_steps = 400
    # Accelerate infers `z_L_init` instead of `model.z_L_init` for this nested root buffer.
    test_cpu_offload = False
    test_disk_offload_bin = False
    test_disk_offload_safetensors = False

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        config = copy.deepcopy(config)
        config.num_hidden_layers = config.num_cache_layers
        super()._check_past_key_values_for_generate(batch_size, past_key_values, seq_length, config)

    @unittest.skip("z_L_init is a persistent, randomly initialized model state, not a deterministic buffer")
    def test_init_weights_can_init_buffers(self):
        pass

    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True
        config._attn_implementation = "eager"
        seq_len = self.model_tester.seq_length

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = False
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            config = model.config
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            self.assertEqual(len(outputs.attentions), config.num_cache_layers)
            self.assertListEqual(
                list(outputs.attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len]
            )

            del inputs_dict["output_attentions"]
            config.output_attentions = True
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            self.assertEqual(len(outputs.attentions), config.num_cache_layers)
            out_len = len(outputs)

            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = True
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            self.assertEqual(out_len + 1, len(outputs))
            self.assertEqual(len(outputs.attentions), config.num_cache_layers)
            self.assertListEqual(
                list(outputs.attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len]
            )

    def _prepare_config_and_inputs_for_retain_grad_hidden_states_attentions(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.L_bp_steps = [config.L_cycles] * config.H_cycles
        return config, inputs

    def test_prefix_mask_and_causal_default(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = HrmTextForCausalLM(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:1]
        prefix_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        prefix_mask[:, :4] = True

        with torch.no_grad():
            default_logits = model(input_ids, use_cache=False).logits
            causal_logits = model(input_ids, prefix_mask=prefix_mask & False, use_cache=False).logits
            prefix_logits = model(input_ids, prefix_mask=prefix_mask, use_cache=False).logits
            cached_logits = model(input_ids, use_cache=True).logits

        torch.testing.assert_close(default_logits, causal_logits, rtol=0, atol=0)
        torch.testing.assert_close(default_logits, cached_logits, rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.allclose(default_logits, prefix_logits))

    def test_left_padding_matches_unpadded(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        input_ids = inputs["input_ids"][:1]
        prefix_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        prefix_mask[:, :3] = True
        left_padding = 2
        padded_ids = torch.cat([torch.zeros_like(input_ids[:, :left_padding]), input_ids], dim=1)
        attention_mask = torch.cat([torch.zeros_like(input_ids[:, :left_padding]), torch.ones_like(input_ids)], dim=1)
        padded_prefix = torch.cat([torch.zeros_like(prefix_mask[:, :left_padding]), prefix_mask], dim=1)
        model = HrmTextForCausalLM(config).to(torch_device).eval()

        for attn_implementation in ("eager", "sdpa"):
            with self.subTest(attn_implementation=attn_implementation):
                model.set_attn_implementation(attn_implementation)
                with torch.no_grad():
                    unpadded = model(input_ids, prefix_mask=prefix_mask, use_cache=False).logits
                    padded = model(
                        padded_ids,
                        attention_mask=attention_mask,
                        prefix_mask=padded_prefix,
                        use_cache=False,
                    ).logits
                torch.testing.assert_close(padded[:, left_padding:], unpadded, rtol=2e-5, atol=2e-5)

    def test_recurrent_cache_matches_full_forward(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = HrmTextForCausalLM(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:1, :5]
        prefix_mask = torch.ones_like(input_ids, dtype=torch.bool)

        with torch.no_grad():
            output = model(input_ids, prefix_mask=prefix_mask, use_cache=True)
            past_key_values = output.past_key_values
            next_token = output.logits[:, -1:].argmax(-1)
            full_ids = input_ids
            full_prefix = prefix_mask
            for _ in range(4):
                full_ids = torch.cat([full_ids, next_token], dim=1)
                full_prefix = torch.cat([full_prefix, torch.zeros_like(next_token, dtype=torch.bool)], dim=1)
                expected = model(full_ids, prefix_mask=full_prefix, use_cache=False).logits[:, -1:]
                actual = model(next_token, past_key_values=past_key_values, use_cache=True)
                past_key_values = actual.past_key_values
                torch.testing.assert_close(actual.logits, expected, rtol=2e-5, atol=2e-5)
                next_token = actual.logits.argmax(-1)

        self.assertEqual(len(past_key_values), config.num_cache_layers)
        self.assertTrue(all(layer.keys.shape[-2] == full_ids.shape[1] for layer in past_key_values.layers))
