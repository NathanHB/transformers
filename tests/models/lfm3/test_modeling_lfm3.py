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

import unittest

from transformers import is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import Lfm3Config, Lfm3ForCausalLM, Lfm3Model


class Lfm3ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = Lfm3Model

    def __init__(
        self,
        parent,
        layer_types=["full_attention", "sliding_attention"],
        num_hidden_layers=2,
        sliding_window=512,
    ):
        rope_parameters = {
            "full_attention": {"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 1.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
        }
        super().__init__(
            parent,
            layer_types=layer_types,
            num_hidden_layers=num_hidden_layers,
            sliding_window=sliding_window,
            rope_parameters=rope_parameters,
        )
        self.layer_types = layer_types


@require_torch
class Lfm3ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = Lfm3ModelTester
    _torch_compile_train_cls = Lfm3ForCausalLM if is_torch_available() else None

    def _get_conv_state_shape(self, batch_size: int, config):
        return (batch_size, config.hidden_size, config.conv_L_cache)

    @staticmethod
    def _set_hybrid_layer_types(config):
        config.num_hidden_layers = 4
        config.layer_types = ["conv", "full_attention", "sliding_attention", "conv"]
        config.sliding_window = 4

    def test_attention_outputs(self):
        """LFM3 alternates between full-attention, sliding-attention, and short-conv layers."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        self._set_hybrid_layer_types(config)
        config.return_dict = True
        config._attn_implementation = "eager"
        seq_len = getattr(self.model_tester, "seq_length", None)
        num_attention_layers = sum(layer in config._attention_layer_types for layer in config.layer_types)

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = False
            config.return_dict = True
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            config = model.config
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

    def test_left_padding(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        self._set_hybrid_layer_types(config)
        model = Lfm3ForCausalLM._from_config(config, attn_implementation="eager").to(torch_device).eval()
        input_ids = inputs_dict["input_ids"][:2, :5]
        padded_input_ids = torch.cat((input_ids.new_zeros(2, 3), input_ids), dim=1)
        attention_mask = torch.cat((input_ids.new_zeros(2, 3), input_ids.new_ones(2, 5)), dim=1)

        with torch.no_grad():
            unpadded_logits = model(input_ids, use_cache=False).logits
            padded_logits = model(padded_input_ids, attention_mask=attention_mask, use_cache=False).logits

        torch.testing.assert_close(padded_logits[:, 3:], unpadded_logits, atol=1e-5, rtol=1e-5)

    def test_cache_matches_full_forward(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        self._set_hybrid_layer_types(config)
        model = Lfm3ForCausalLM._from_config(config, attn_implementation="eager").to(torch_device).eval()
        input_ids = inputs_dict["input_ids"][:2]

        with torch.no_grad():
            full_logits = model(input_ids, use_cache=False).logits
            past_key_values = model(input_ids[:, :2], use_cache=True).past_key_values
            cached_logits = []
            for token_idx in range(2, input_ids.shape[1]):
                outputs = model(
                    input_ids[:, token_idx : token_idx + 1],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                cached_logits.append(outputs.logits)
                past_key_values = outputs.past_key_values

        torch.testing.assert_close(torch.cat(cached_logits, dim=1), full_logits[:, 2:], atol=1e-5, rtol=1e-5)

    def test_partial_rotary_embedding(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.rope_parameters["full_attention"]["partial_rotary_factor"] = 0.5
        model = Lfm3Model(config)
        inv_freq = model.rotary_emb.full_attention_inv_freq
        self.assertEqual(inv_freq.shape, (config.head_dim // 2,))
        torch.testing.assert_close(
            inv_freq[config.head_dim // 4 :], torch.zeros_like(inv_freq[config.head_dim // 4 :])
        )

    def test_released_config_parameter_count(self):
        with torch.device("meta"):
            model = Lfm3ForCausalLM(Lfm3Config())
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 1_728_801_536)


if __name__ == "__main__":
    unittest.main()
