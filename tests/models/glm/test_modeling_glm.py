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
"""Testing suite for the PyTorch GLM model."""

import unittest

from transformers import GlmConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import GlmForCausalLM, GlmModel


class GlmModelTester:
    def __init__(
        self,
        parent,
        batch_size=13,
        seq_length=7,
        is_training=True,
        use_input_mask=True,
        use_labels=True,
        vocab_size=99,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=37,
        hidden_act="silu",
        attention_dropout=0.0,
        max_position_embeddings=512,
        initializer_range=0.02,
        num_labels=3,
        pad_token_id=0,
        scope=None,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.is_training = is_training
        self.use_input_mask = use_input_mask
        self.use_labels = use_labels
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.attention_dropout = attention_dropout
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.num_labels = num_labels
        self.pad_token_id = pad_token_id
        self.scope = scope

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        input_mask = None
        if self.use_input_mask:
            input_mask = torch.tril(torch.ones_like(input_ids).to(torch_device))
        token_labels = None
        if self.use_labels:
            token_labels = ids_tensor([self.batch_size, self.seq_length], self.num_labels)
        return self.get_config(), input_ids, input_mask, token_labels

    def get_config(self):
        return GlmConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            hidden_act=self.hidden_act,
            attention_dropout=self.attention_dropout,
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            pad_token_id=self.pad_token_id,
        )

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, input_mask, _ = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids, "attention_mask": input_mask}

    def create_and_check_model(self, config, input_ids, input_mask, token_labels):
        model = GlmModel(config=config).to(torch_device)
        model.eval()
        result = model(input_ids, attention_mask=input_mask)
        result = model(input_ids)
        self.parent.assertEqual(result.last_hidden_state.shape, (self.batch_size, self.seq_length, self.hidden_size))

    def create_and_check_for_causal_lm(self, config, input_ids, input_mask, token_labels):
        model = GlmForCausalLM(config=config).to(torch_device)
        model.eval()
        result = model(input_ids, attention_mask=input_mask, labels=token_labels)
        self.parent.assertEqual(result.logits.shape, (self.batch_size, self.seq_length, self.vocab_size))


@require_torch
class GlmModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    all_model_classes = (GlmModel, GlmForCausalLM) if is_torch_available() else ()
    all_generative_model_classes = (GlmForCausalLM,) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": GlmModel, "text-generation": GlmForCausalLM} if is_torch_available() else {}
    )
    test_headmasking = False
    test_pruning = False
    fx_compatible = False
    model_split_percents = [0.5, 0.7, 0.8]

    def setUp(self):
        self.model_tester = GlmModelTester(self)
        self.config_tester = ConfigTester(self, config_class=GlmConfig, hidden_size=37)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    def test_for_causal_lm(self):
        self.model_tester.create_and_check_for_causal_lm(*self.model_tester.prepare_config_and_inputs())

    @unittest.skip(
        reason="GLM uses grouped-query attention, so its cache has num_key_value_heads rather than num_attention_heads"
    )
    def test_past_key_values_format(self):
        pass

    def test_left_padding_uses_mask_only_for_attention_scores(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.attention_dropout = 0.0
        model = GlmForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[0, 0, 1, 2, 3], [4, 5, 6, 7, 8]], device=torch_device)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], device=torch_device)

        with torch.no_grad():
            padded = model(input_ids, attention_mask=attention_mask).logits
            explicit_positions = model(
                input_ids,
                attention_mask=attention_mask,
                position_ids=torch.arange(5, device=torch_device).unsqueeze(0),
            ).logits
            unpadded_same_positions = model(
                input_ids[:1, 2:], position_ids=torch.arange(2, 5, device=torch_device).unsqueeze(0)
            ).logits

        self.assertTrue(torch.equal(padded, explicit_positions))
        torch.testing.assert_close(padded[0, 2:], unpadded_same_positions[0], atol=1e-5, rtol=1e-5)

    def test_greedy_generation_with_and_without_cache(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.attention_dropout = 0.0
        model = GlmForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]], device=torch_device)
        with torch.no_grad():
            without_cache = model.generate(
                input_ids, max_new_tokens=30, min_new_tokens=30, do_sample=False, use_cache=False
            )
            with_cache = model.generate(
                input_ids, max_new_tokens=30, min_new_tokens=30, do_sample=False, use_cache=True
            )
        self.assertTrue(torch.equal(without_cache, with_cache))
