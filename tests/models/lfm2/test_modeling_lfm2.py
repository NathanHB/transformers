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

import json
import tempfile
import unittest
from pathlib import Path

import pytest

from transformers import AutoConfig, AutoModelForCausalLM, Lfm2Config, is_torch_available
from transformers.cache_utils import Cache
from transformers.models.lfm2.convert_lfm2_to_hf import convert_lfm2_checkpoint
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import Lfm2ForCausalLM, Lfm2Model
    from transformers.models.lfm2.modeling_lfm2 import Lfm2RotaryEmbedding


class Lfm2ModelTester(CausalLMModelTester):
    config_class = Lfm2Config
    if is_torch_available():
        base_model_class = Lfm2Model
        causal_lm_class = Lfm2ForCausalLM

    def __init__(self, parent):
        super().__init__(parent)
        self.hidden_act = "silu"
        self.num_key_value_heads = 1
        self.rms_norm_eps = 1e-5
        self.rope_theta = 1000000.0
        self.attention_bias = False
        self.attention_dropout = 0.0
        self.conv_dim = self.hidden_size
        self.conv_kernel_size = 3
        self.conv_bias = False
        self.layer_types = ["conv", "full_attention"]
        self.tie_word_embeddings = True

    def get_config(self):
        if self.num_hidden_layers == 1:
            self.layer_types = ["full_attention"]
        else:
            self.layer_types = ["conv"] * self.num_hidden_layers
            self.layer_types[-1] = "full_attention"
        return super().get_config()


@require_torch
class Lfm2ModelTest(CausalLMModelTest, unittest.TestCase):
    all_model_classes = (Lfm2Model, Lfm2ForCausalLM) if is_torch_available() else ()
    model_tester_class = Lfm2ModelTester
    rotary_embedding_layer = Lfm2RotaryEmbedding if is_torch_available() else None
    pipeline_model_mapping = (
        {"feature-extraction": Lfm2Model, "text-generation": Lfm2ForCausalLM} if is_torch_available() else {}
    )

    def is_pipeline_test_to_skip(
        self,
        pipeline_test_case_name,
        config_class,
        model_architecture,
        tokenizer_name,
        image_processor_name,
        feature_extractor_name,
        processor_name,
    ):
        return True

    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True
        config._attn_implementation = "eager"
        expected_num_attentions = config.layer_types.count("full_attention")

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            self.assertEqual(len(outputs.attentions), expected_num_attentions)
            self.assertEqual(
                outputs.attentions[0].shape[-3:],
                (
                    config.num_attention_heads,
                    self.model_tester.seq_length,
                    self.model_tester.seq_length,
                ),
            )

    def _check_attentions_for_generate(
        self, batch_size, attentions, prompt_length, output_length, config, decoder_past_key_values
    ):
        self.assertEqual(len(attentions), output_length - prompt_length)
        use_cache = decoder_past_key_values is not None
        for generated_length, iter_attentions in enumerate(attentions):
            if use_cache and generated_length > 0:
                model_input_length = 1
            else:
                model_input_length = prompt_length + generated_length
            expected_shape = (
                batch_size,
                config.num_attention_heads,
                model_input_length,
                prompt_length + generated_length,
            )
            self.assertEqual(len(iter_attentions), config.layer_types.count("full_attention"))
            for layer_attention in iter_attentions:
                self.assertEqual(layer_attention.shape, expected_shape)

    def _check_past_key_values_for_generate(self, batch_size, decoder_past_key_values, cache_length, config):
        self.assertIsInstance(decoder_past_key_values, Cache)
        attention_cache_shape = (
            batch_size,
            config.num_key_value_heads,
            cache_length,
            config.hidden_size // config.num_attention_heads,
        )
        conv_cache_shape = (batch_size, config.conv_dim, config.conv_kernel_size)
        for layer_idx, layer_type in enumerate(config.layer_types):
            if layer_type == "full_attention":
                self.assertEqual(decoder_past_key_values[layer_idx][0].shape, attention_cache_shape)
                self.assertEqual(decoder_past_key_values[layer_idx][1].shape, attention_cache_shape)
                self.assertEqual(decoder_past_key_values.conv_cache[layer_idx].numel(), 0)
            else:
                self.assertEqual(decoder_past_key_values[layer_idx][0].numel(), 0)
                self.assertEqual(decoder_past_key_values[layer_idx][1].numel(), 0)
                self.assertEqual(decoder_past_key_values.conv_cache[layer_idx].shape, conv_cache_shape)

    @pytest.mark.generate
    def test_past_key_values_format(self, custom_all_cache_shapes=None):
        for model_class in self.all_generative_model_classes:
            config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
            model = model_class(config).to(torch_device).eval()
            outputs = model(**inputs, use_cache=True)
            self._check_past_key_values_for_generate(
                inputs["input_ids"].shape[0], outputs.past_key_values, inputs["input_ids"].shape[1], config
            )

    def test_left_padding_convolution_equivalence(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = self.all_generative_model_classes[0](config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:1]
        pad_length = 3
        padding = torch.zeros(1, pad_length, dtype=torch.long, device=input_ids.device)
        padded_input_ids = torch.cat((padding, input_ids), dim=1)
        padded_mask = torch.cat((padding, torch.ones_like(input_ids)), dim=1)
        compact_position_ids = torch.arange(pad_length, pad_length + input_ids.shape[1], device=input_ids.device)[None]

        with torch.no_grad():
            compact_logits = model(input_ids, position_ids=compact_position_ids, use_cache=False).logits
            padded_logits = model(padded_input_ids, attention_mask=padded_mask, use_cache=False).logits
        torch.testing.assert_close(compact_logits, padded_logits[:, pad_length:], rtol=1e-5, atol=1e-5)

    @pytest.mark.generate
    def test_left_padding_cached_generation_matches_uncached(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = self.all_generative_model_classes[0](config).to(torch_device).eval()
        input_ids = torch.tensor([[0, 0, 1, 2, 3], [0, 4, 3, 2, 1]], device=torch_device)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 1]], device=torch_device)
        with torch.no_grad():
            cached = model.generate(
                input_ids, attention_mask=attention_mask, max_new_tokens=5, do_sample=False, use_cache=True
            )
            uncached = model.generate(
                input_ids, attention_mask=attention_mask, max_new_tokens=5, do_sample=False, use_cache=False
            )
        self.assertTrue(torch.equal(cached, uncached))

    def test_config_only_conversion_and_parameter_count(self):
        original_config = {
            "architectures": ["LFM2ForCausalLM"],
            "model_type": "lfm2",
            "vocab_size": 65536,
            "hidden_size": 2048,
            "num_hidden_layers": 16,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 7,
            "max_position_embeddings": 128000,
            "norm_eps": 1e-5,
            "initializer_range": 0.02,
            "rope_theta": 1000000.0,
            "torch_dtype": "bfloat16",
            "use_cache": True,
            "conv_bias": False,
            "conv_dim": 2048,
            "conv_L_cache": 3,
            "block_dim": 2048,
            "block_ff_dim": 12288,
            "block_multiple_of": 256,
            "block_ffn_dim_multiplier": 1.0,
            "block_auto_adjust_ff_dim": True,
            "full_attn_idxs": [2, 5, 8, 10, 12, 14],
            "block_mlp_init_scale": 1.0,
            "conv_dim_out": 2048,
        }
        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            with (Path(input_dir) / "config.json").open("w") as file:
                json.dump(original_config, file)
            convert_lfm2_checkpoint(input_dir, output_dir)
            self.assertEqual([path.name for path in Path(output_dir).iterdir()], ["config.json"])
            config = AutoConfig.from_pretrained(output_dir)
            self.assertEqual(config.intermediate_size, 8192)
            self.assertEqual(config.torch_dtype, torch.bfloat16)
            self.assertNotIn("full_attn_idxs", config.to_dict())
            self.assertNotIn("block_ff_dim", config.to_dict())
            with torch.device("meta"):
                model = AutoModelForCausalLM.from_config(config)
            self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 1170340608)
