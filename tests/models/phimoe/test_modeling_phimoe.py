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
"""Testing suite for the PyTorch Phi-3.5-MoE model."""

import unittest

from transformers import PhimoeConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import PhimoeForCausalLM, PhimoeForSequenceClassification, PhimoeModel
    from transformers.models.phimoe.modeling_phimoe import PhimoeSparseMoeBlock


class PhimoeModelTester:
    def __init__(
        self,
        parent,
        batch_size=3,
        seq_length=7,
        is_training=True,
        use_input_mask=True,
        use_labels=True,
        vocab_size=99,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=24,
        hidden_act="silu",
        max_position_embeddings=128,
        original_max_position_embeddings=64,
        initializer_range=0.02,
        num_labels=3,
        pad_token_id=0,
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
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.original_max_position_embeddings = original_max_position_embeddings
        self.initializer_range = initializer_range
        self.num_labels = num_labels
        self.pad_token_id = pad_token_id

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        input_mask = None
        if self.use_input_mask:
            input_mask = torch.tril(torch.ones_like(input_ids).to(torch_device))

        sequence_labels = None
        token_labels = None
        if self.use_labels:
            sequence_labels = ids_tensor([self.batch_size], self.num_labels)
            token_labels = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)

        config = self.get_config()
        return config, input_ids, input_mask, sequence_labels, token_labels

    def get_config(self):
        head_dim = self.hidden_size // self.num_attention_heads
        return PhimoeConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            hidden_act=self.hidden_act,
            max_position_embeddings=self.max_position_embeddings,
            original_max_position_embeddings=self.original_max_position_embeddings,
            initializer_range=self.initializer_range,
            pad_token_id=self.pad_token_id,
            eos_token_id=None,
            attention_bias=True,
            lm_head_bias=True,
            num_experts_per_tok=2,
            num_local_experts=4,
            router_jitter_noise=0.01,
            input_jitter_noise=0.01,
            rope_scaling={
                "type": "longrope",
                "short_factor": [1.0] * (head_dim // 2),
                "long_factor": [2.0] * (head_dim // 2),
                "short_mscale": 1.2,
                "long_mscale": 1.3,
                "original_max_position_embeddings": self.original_max_position_embeddings,
            },
        )

    def create_and_check_model(self, config, input_ids, input_mask, sequence_labels, token_labels):
        model = PhimoeModel(config=config).to(torch_device)
        model.eval()
        result = model(input_ids, attention_mask=input_mask)
        result = model(input_ids)
        self.parent.assertEqual(result.last_hidden_state.shape, (self.batch_size, self.seq_length, self.hidden_size))

    def create_and_check_for_causal_lm(self, config, input_ids, input_mask, sequence_labels, token_labels):
        model = PhimoeForCausalLM(config=config).to(torch_device)
        model.eval()
        result = model(input_ids, attention_mask=input_mask, labels=token_labels)
        self.parent.assertEqual(result.logits.shape, (self.batch_size, self.seq_length, self.vocab_size))

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, input_mask, _, _ = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids, "attention_mask": input_mask}


@require_torch
class PhimoeModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    all_model_classes = (
        (PhimoeModel, PhimoeForCausalLM, PhimoeForSequenceClassification) if is_torch_available() else ()
    )
    all_generative_model_classes = (PhimoeForCausalLM,) if is_torch_available() else ()
    pipeline_model_mapping = (
        {
            "feature-extraction": PhimoeModel,
            "text-classification": PhimoeForSequenceClassification,
            "text-generation": PhimoeForCausalLM,
            "zero-shot": PhimoeForSequenceClassification,
        }
        if is_torch_available()
        else {}
    )
    test_headmasking = False
    test_pruning = False

    def is_pipeline_test_to_skip(self, *args, **kwargs):
        return True

    def setUp(self):
        self.model_tester = PhimoeModelTester(self)
        self.config_tester = ConfigTester(self, config_class=PhimoeConfig, hidden_size=37)

    def test_config(self):
        self.config_tester.run_common_tests()

    @unittest.skip(reason="Phimoe uses grouped-query attention, so K/V caches have fewer heads than queries")
    def test_past_key_values_format(self):
        pass

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    def test_for_causal_lm(self):
        self.model_tester.create_and_check_for_causal_lm(*self.model_tester.prepare_config_and_inputs())

    def test_phimoe_sequence_classification(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.num_labels = 3
        labels = ids_tensor([self.model_tester.batch_size], config.num_labels)
        model = PhimoeForSequenceClassification(config).to(torch_device).eval()
        result = model(**inputs, labels=labels)
        self.assertEqual(result.logits.shape, (self.model_tester.batch_size, config.num_labels))

    def test_sparsemixer_top2_and_threshold(self):
        scores = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        weights, selected = PhimoeSparseMoeBlock.sparsemixer(scores, top_k=2, jitter_eps=0.0, training=False)
        self.assertEqual(selected.tolist(), [[0, 1]])
        self.assertTrue(torch.equal(weights, torch.ones_like(weights)))

        # A large jitter threshold admits experts whose logits are close to each selected maximum.
        weights, selected = PhimoeSparseMoeBlock.sparsemixer(scores, top_k=2, jitter_eps=2.0, training=False)
        self.assertEqual(selected.tolist(), [[0, 1]])
        self.assertTrue(torch.all(weights > 0))
        self.assertTrue(torch.all(weights <= 1))

    def test_sparsemixer_backward(self):
        scores = torch.tensor([[3.0, 2.0, 1.0, 0.0], [0.0, 1.0, 3.0, 2.0]], requires_grad=True)
        weights, selected = PhimoeSparseMoeBlock.sparsemixer(scores, top_k=2, jitter_eps=0.1, training=True)
        self.assertEqual(selected.shape, (2, 2))
        weights.sum().backward()
        self.assertIsNotNone(scores.grad)
        self.assertTrue(torch.isfinite(scores.grad).all())

    def test_left_padding_with_real_positions(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.input_jitter_noise = 0.0
        torch.manual_seed(42)
        model = PhimoeForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[5, 11, 17, 23], [7, 13, 19, 29]], device=torch_device)
        padded_ids = torch.tensor([[0, 0, 5, 11, 17, 23], [0, 0, 7, 13, 19, 29]], device=torch_device)
        attention_mask = padded_ids.ne(0).long()
        position_ids = torch.arange(input_ids.shape[1], device=torch_device).unsqueeze(0).expand(2, -1)
        padded_position_ids = attention_mask.cumsum(-1) - 1

        with torch.no_grad():
            expected = model(input_ids, position_ids=position_ids, use_cache=False).logits
            actual = model(
                padded_ids,
                attention_mask=attention_mask,
                position_ids=padded_position_ids,
                use_cache=False,
            ).logits[:, -input_ids.shape[1] :]

        self.assertTrue(torch.allclose(actual, expected, atol=1e-5, rtol=1e-5))

    def test_default_positions_are_not_shifted_for_padding(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.input_jitter_noise = 0.0
        torch.manual_seed(42)
        model = PhimoeForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[0, 0, 5, 11], [0, 0, 7, 13]], device=torch_device)
        attention_mask = input_ids.ne(0).long()
        position_ids = torch.arange(input_ids.shape[1], device=torch_device).unsqueeze(0)

        with torch.no_grad():
            expected = model(
                input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
            ).logits
            actual = model(input_ids, attention_mask=attention_mask, use_cache=False).logits

        self.assertTrue(torch.equal(actual, expected))

    def test_eager_sliding_window_mask(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        config.sliding_window = 4
        model = PhimoeModel(config).to(torch_device).eval()
        inputs = torch.zeros(1, 7, config.hidden_size, device=torch_device)
        cache_position = torch.arange(7, device=torch_device)
        mask = model._update_causal_mask(None, inputs, cache_position, None, False)
        min_dtype = torch.finfo(inputs.dtype).min
        expected_last_row = torch.tensor([min_dtype, min_dtype, 0, 0, 0, 0, 0], device=torch_device)
        self.assertTrue(torch.equal(mask[0, 0, -1], expected_last_row))

    def test_logits_to_keep(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = PhimoeForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            all_logits = model(**inputs, use_cache=False).logits
            last_logits = model(**inputs, use_cache=False, logits_to_keep=1).logits
            last_logits_standard_name = model(**inputs, use_cache=False, num_logits_to_keep=1).logits
        self.assertTrue(torch.allclose(last_logits, all_logits[:, -1:], atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.equal(last_logits, last_logits_standard_name))

    def test_load_balancing_loss(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = PhimoeForCausalLM(config).to(torch_device)
        model.train()
        result = model(**inputs, labels=inputs["input_ids"], output_router_logits=True)
        self.assertIsNotNone(result.aux_loss)
        self.assertTrue(torch.isfinite(result.aux_loss))
        (result.loss + result.aux_loss).backward()


if __name__ == "__main__":
    unittest.main()
