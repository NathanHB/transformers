# coding=utf-8
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch OLMo 2 (November 2024) model."""

import unittest

from transformers import Olmo1124Config, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...models.gemma.test_modeling_gemma import GemmaModelTester
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import Olmo1124ForCausalLM, Olmo1124Model


@require_torch
class Olmo1124ModelTester(GemmaModelTester):
    config_class = Olmo1124Config
    if is_torch_available():
        model_class = Olmo1124Model
        for_causal_lm_class = Olmo1124ForCausalLM

    def get_config(self):
        return self.config_class(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            intermediate_size=self.intermediate_size,
            hidden_act=self.hidden_act,
            attention_dropout=self.attention_probs_dropout_prob,
            residual_dropout=self.hidden_dropout_prob,
            embedding_dropout=self.hidden_dropout_prob,
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            pad_token_id=self.pad_token_id,
            eos_token_id=self.vocab_size - 1,
        )


@require_torch
class Olmo1124ModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    all_model_classes = (Olmo1124Model, Olmo1124ForCausalLM) if is_torch_available() else ()
    all_generative_model_classes = (Olmo1124ForCausalLM,) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": Olmo1124Model, "text-generation": Olmo1124ForCausalLM} if is_torch_available() else {}
    )
    test_headmasking = False
    test_pruning = False
    fx_compatible = False
    model_split_percents = [0.5, 0.7, 0.8]

    def setUp(self):
        self.model_tester = Olmo1124ModelTester(
            self,
            hidden_act="silu",
            num_key_value_heads=4,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        self.config_tester = ConfigTester(self, config_class=Olmo1124Config, hidden_size=37)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model(*config_and_inputs)

    def test_logits_to_keep(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = Olmo1124ForCausalLM(config).to(torch_device)
        model.eval()
        with torch.no_grad():
            all_logits = model(**inputs).logits
            last_logits = model(**inputs, logits_to_keep=1).logits
            last_logits_alias = model(**inputs, num_logits_to_keep=1).logits
        self.assertEqual(last_logits.shape, (self.model_tester.batch_size, 1, config.vocab_size))
        self.assertTrue(torch.equal(last_logits, all_logits[:, -1:]))
        self.assertTrue(torch.equal(last_logits, last_logits_alias))

    def test_generation_does_not_compact_left_padding_positions(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = Olmo1124ForCausalLM(config).to(torch_device)
        input_ids = torch.tensor([[0, 0, 3, 4, 5]], device=torch_device)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1]], device=torch_device)
        cache_position = torch.arange(input_ids.shape[1], device=torch_device)
        model_inputs = model.prepare_inputs_for_generation(
            input_ids,
            attention_mask=attention_mask,
            cache_position=cache_position,
        )
        self.assertTrue(torch.equal(model_inputs["position_ids"], cache_position.unsqueeze(0)))

        model.eval()
        with torch.no_grad():
            implicit_positions = model(input_ids, attention_mask=attention_mask).logits
            explicit_positions = model(
                input_ids,
                attention_mask=attention_mask,
                position_ids=cache_position.unsqueeze(0),
            ).logits
        self.assertTrue(torch.equal(implicit_positions, explicit_positions))

    def test_left_padding_does_not_leak_into_real_tokens(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = Olmo1124ForCausalLM(config).to(torch_device)
        model.eval()
        input_ids = torch.tensor([[0, 0, 3, 4, 5]], device=torch_device)
        other_padding_ids = torch.tensor([[1, 2, 3, 4, 5]], device=torch_device)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1]], device=torch_device)
        with torch.no_grad():
            logits = model(input_ids, attention_mask=attention_mask).logits
            other_padding_logits = model(other_padding_ids, attention_mask=attention_mask).logits
        torch.testing.assert_close(logits[:, 2:], other_padding_logits[:, 2:], rtol=0, atol=0)
