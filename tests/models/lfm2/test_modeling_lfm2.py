# Copyright 2025 Liquid AI and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch LFM2 model."""

import unittest

from transformers import AutoTokenizer, Lfm2Config, is_torch_available
from transformers.cache_utils import Cache
from transformers.testing_utils import require_torch, slow, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import AutoModelForCausalLM, Lfm2ForCausalLM, Lfm2Model
    from transformers.models.lfm2.modeling_lfm2 import Lfm2Cache, Lfm2RotaryEmbedding


class Lfm2ModelTester(CausalLMModelTester):
    config_class = Lfm2Config
    if is_torch_available():
        base_model_class = Lfm2Model
        causal_lm_class = Lfm2ForCausalLM

    def __init__(self, parent):
        super().__init__(
            parent,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            hidden_act="silu",
        )
        self.block_dim = self.hidden_size
        self.block_ff_dim = 96
        self.block_multiple_of = 16
        self.conv_dim = self.hidden_size
        self.conv_L_cache = 3
        self.full_attn_idxs = [2, 3]
        self.config_num_hidden_layers = self.num_hidden_layers
        self.num_hidden_layers = len(self.full_attn_idxs)
        self.expected_num_hidden_layers = self.config_num_hidden_layers + 1

    def get_config(self):
        config = super().get_config()
        config.num_hidden_layers = self.config_num_hidden_layers
        return config


@require_torch
class Lfm2ModelTest(CausalLMModelTest, unittest.TestCase):
    all_model_classes = (Lfm2Model, Lfm2ForCausalLM) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": Lfm2Model, "text-generation": Lfm2ForCausalLM} if is_torch_available() else {}
    )
    model_tester_class = Lfm2ModelTester
    rotary_embedding_layer = Lfm2RotaryEmbedding if is_torch_available() else None
    fx_compatible = False

    def _check_attentions_for_generate(
        self, batch_size, attentions, prompt_length, output_length, config, decoder_past_key_values
    ):
        self.assertIsInstance(attentions, tuple)
        self.assertEqual(len(attentions), output_length - prompt_length)
        use_cache = decoder_past_key_values is not None

        for generated_length, iter_attentions in enumerate(attentions):
            model_input_length = 1 if use_cache and generated_length > 0 else prompt_length + generated_length
            expected_shape = (
                batch_size,
                config.num_attention_heads,
                model_input_length,
                prompt_length + generated_length,
            )
            self.assertEqual(len(iter_attentions), len(config.full_attn_idxs))
            for layer_attention in iter_attentions:
                self.assertEqual(layer_attention.shape, expected_shape)

    def _check_past_key_values_for_generate(self, batch_size, decoder_past_key_values, cache_length, config):
        self.assertIsInstance(decoder_past_key_values, Cache)
        attention_shape = (
            batch_size,
            config.num_key_value_heads,
            cache_length,
            config.hidden_size // config.num_attention_heads,
        )
        for layer_idx in config.full_attn_idxs:
            self.assertEqual(decoder_past_key_values[layer_idx][0].shape, attention_shape)
            self.assertEqual(decoder_past_key_values[layer_idx][1].shape, attention_shape)
        for layer_idx, layer_type in enumerate(config.layer_types):
            if layer_type == "convolution":
                self.assertEqual(
                    decoder_past_key_values.conv_cache[layer_idx].shape,
                    (batch_size, config.conv_dim, config.conv_L_cache),
                )

    def test_past_key_values_format(self, custom_all_cache_shapes=None):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        attention_shape = (
            self.model_tester.batch_size,
            config.num_key_value_heads,
            self.model_tester.seq_length,
            config.hidden_size // config.num_attention_heads,
        )
        all_cache_shapes = [
            [attention_shape, attention_shape] if layer_type == "full_attention" else [(0,), (0,)]
            for layer_type in config.layer_types
        ]
        super().test_past_key_values_format(custom_all_cache_shapes=all_cache_shapes)

    def test_left_padding_does_not_leak_into_convolution(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        input_ids = inputs_dict["input_ids"][:2].clone()
        short = input_ids[0:1, 1:]
        long = input_ids[1:2]
        padding = torch.full((1, 1), config.pad_token_id, dtype=input_ids.dtype, device=input_ids.device)
        padded_ids = torch.cat([torch.cat([padding, short], dim=1), long], dim=0)
        padded_mask = torch.cat(
            [torch.cat([torch.zeros_like(padding), torch.ones_like(short)], dim=1), torch.ones_like(long)], dim=0
        )

        model = self.model_tester.causal_lm_class(config).to(torch_device).eval()
        with torch.no_grad():
            padded_logits = model(padded_ids, attention_mask=padded_mask, use_cache=False).logits
            short_logits = model(
                short,
                position_ids=torch.arange(1, self.model_tester.seq_length, device=torch_device).unsqueeze(0),
                use_cache=False,
            ).logits
            long_logits = model(long, use_cache=False).logits

        torch.testing.assert_close(padded_logits[0, 1:], short_logits[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(padded_logits[1], long_logits[0], rtol=1e-5, atol=1e-5)

        cached = model.generate(
            padded_ids,
            attention_mask=padded_mask,
            max_new_tokens=4,
            min_new_tokens=4,
            do_sample=False,
            use_cache=True,
            eos_token_id=None,
        )
        uncached = model.generate(
            padded_ids,
            attention_mask=padded_mask,
            max_new_tokens=4,
            min_new_tokens=4,
            do_sample=False,
            use_cache=False,
            eos_token_id=None,
        )
        self.assertTrue(torch.equal(cached, uncached))

    def test_custom_cache_is_created(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = self.model_tester.causal_lm_class(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model(**inputs_dict, use_cache=True)
        self.assertIsInstance(outputs.past_key_values, Lfm2Cache)
        self.assertEqual(outputs.past_key_values.get_seq_length(), self.model_tester.seq_length)

    @unittest.skip(reason="Lfm2Cache cannot restore earlier convolution states when cropping")
    def test_prompt_lookup_decoding_matches_greedy_search(self):
        pass

    @unittest.skip(reason="Lfm2Cache cannot restore earlier convolution states when cropping")
    def test_contrastive_generate_low_memory(self):
        pass

    @unittest.skip(reason="Lfm2Cache cannot restore earlier convolution states when cropping")
    def test_contrastive_generate_dict_outputs_use_cache(self):
        pass

    @unittest.skip(reason="Lfm2Cache cannot restore earlier convolution states when cropping")
    def test_assisted_decoding_sample(self):
        pass

    @unittest.skip(reason="Lfm2Cache cannot restore earlier convolution states when cropping")
    def test_assisted_decoding_matches_greedy_search_0_random(self):
        pass

    @unittest.skip(reason="Lfm2Cache cannot restore earlier convolution states when cropping")
    def test_assisted_decoding_matches_greedy_search_1_same(self):
        pass


@require_torch
class Lfm2IntegrationTest(unittest.TestCase):
    @slow
    def test_model_from_pretrained(self):
        checkpoint = "LiquidAI/LFM2-1.2B"
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16).to(torch_device).eval()
        input_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is C. elegans?"}],
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(torch_device)
        output = model.generate(input_ids, do_sample=False, max_new_tokens=8)
        self.assertEqual(output.shape, (1, input_ids.shape[1] + 8))
        self.assertTrue(torch.equal(output[:, : input_ids.shape[1]], input_ids))
