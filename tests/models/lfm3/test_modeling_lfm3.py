# Copyright 2026 The HuggingFace Team. All rights reserved.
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
"""Testing suite for the PyTorch LFM3 model."""

import copy
import unittest

from transformers import is_torch_available
from transformers.testing_utils import require_torch, require_torch_accelerator, slow, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import AutoModelForCausalLM, AutoTokenizer, Lfm3ForCausalLM, Lfm3Model


class Lfm3ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = Lfm3Model

    def __init__(
        self,
        parent,
        num_hidden_layers=2,
        layer_types=["full_attention", "conv"],
        sliding_window=3,
        conv_L_cache=7,
        rope_parameters={
            "full_attention": {"rope_type": "default", "rope_theta": 1_000_000.0, "partial_rotary_factor": 1.0},
        },
    ):
        super().__init__(parent, num_hidden_layers=num_hidden_layers)
        self.layer_types = layer_types
        self.sliding_window = sliding_window
        self.conv_L_cache = conv_L_cache
        self.rope_parameters = copy.deepcopy(rope_parameters)


@require_torch
class Lfm3ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = Lfm3ModelTester
    # Used in `test_torch_compile_for_training`.
    _torch_compile_train_cls = Lfm3ForCausalLM if is_torch_available() else None

    def _get_conv_state_shape(self, batch_size: int, config):
        return (batch_size, config.hidden_size, config.conv_L_cache)

    def test_attention_outputs(self):
        """LFM3 alternates between full/sliding attention and short-convolution layers."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True
        config._attn_implementation = "eager"
        seq_len = getattr(self.model_tester, "seq_length", None)
        num_attention_layers = sum(layer in config._attention_layer_types for layer in config.layer_types)

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = False
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            attentions = outputs.attentions
            self.assertEqual(len(attentions), num_attention_layers)

            del inputs_dict["output_attentions"]
            config.output_attentions = True
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            attentions = outputs.attentions
            self.assertEqual(len(attentions), num_attention_layers)
            self.assertListEqual(list(attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len])
            out_len = len(outputs)

            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = True
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
                self_attentions = outputs.attentions

            self.assertEqual(out_len + 1, len(outputs))
            self.assertEqual(len(self_attentions), num_attention_layers)
            self.assertListEqual(list(self_attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len])

    def test_left_padding_and_cache(self):
        """Padding cannot enter convolution windows, and cached decode matches the full forward."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = self.model_tester.causal_lm_class(config).to(torch_device).eval()
        real_ids = inputs_dict["input_ids"][:2, :4]
        left_ids = torch.nn.functional.pad(real_ids, (3, 0), value=config.pad_token_id)
        attention_mask = torch.nn.functional.pad(torch.ones_like(real_ids), (3, 0), value=0)
        other_pad_ids = left_ids.masked_fill(attention_mask == 0, 17)

        with torch.no_grad():
            outputs = model(input_ids=left_ids, attention_mask=attention_mask, use_cache=False)
            other_outputs = model(input_ids=other_pad_ids, attention_mask=attention_mask, use_cache=False)
            torch.testing.assert_close(outputs.logits[:, 3:], other_outputs.logits[:, 3:], rtol=1e-5, atol=1e-5)

            cached = model(input_ids=left_ids[:, :-1], attention_mask=attention_mask[:, :-1], use_cache=True)
            cached_logits = [cached.logits]
            past_key_values = cached.past_key_values
            for index in range(left_ids.shape[1] - 1, left_ids.shape[1]):
                step = model(
                    input_ids=left_ids[:, index : index + 1],
                    attention_mask=attention_mask[:, : index + 1],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                cached_logits.append(step.logits)
                past_key_values = step.past_key_values

        torch.testing.assert_close(outputs.logits[:, 3:], torch.cat(cached_logits, dim=1)[:, 3:], rtol=2e-5, atol=2e-5)

    def test_partial_rotary_embedding_layout(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.num_hidden_layers = 3
        config.layer_types = ["full_attention", "conv", "sliding_attention"]
        config.rope_parameters = copy.deepcopy(config.rope_parameters)
        config.rope_parameters["full_attention"]["partial_rotary_factor"] = 0.5
        config.rope_parameters["sliding_attention"] = {"rope_type": "default", "rope_theta": 10_000.0}
        model = self.model_tester.base_model_class(config)
        full_inv_freq = model.rotary_emb.full_attention_inv_freq
        sliding_inv_freq = model.rotary_emb.sliding_attention_inv_freq

        rotated_dims = int(config.rope_parameters["full_attention"]["partial_rotary_factor"] * config.head_dim)
        self.assertTrue(torch.all(full_inv_freq[rotated_dims // 2 :] == 0))
        self.assertTrue(torch.all(full_inv_freq[: rotated_dims // 2] != 0))
        self.assertTrue(torch.all(sliding_inv_freq != 0))


@require_torch_accelerator
@slow
class Lfm3IntegrationTest(unittest.TestCase):
    def test_released_checkpoint_matches_original(self):
        model_id = "LiquidAI/LFM3-1.7B"
        revision = "0dc4268b5614"
        model = Lfm3ForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map="auto"
        ).eval()
        original = AutoModelForCausalLM.from_pretrained(
            model_id, revision=revision, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
        inputs = tokenizer(
            ["Hello", "What is C. elegans?"], return_tensors="pt", padding=True, add_special_tokens=True
        ).to(model.device)

        with torch.no_grad():
            actual = model(**inputs, use_cache=False).logits
            expected = original(**inputs, use_cache=False).logits
            torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)
            actual_ids = model.generate(**inputs, max_new_tokens=8, do_sample=False)
            expected_ids = original.generate(**inputs, max_new_tokens=8, do_sample=False)

        self.assertTrue(torch.equal(actual_ids, expected_ids))


if __name__ == "__main__":
    unittest.main()
