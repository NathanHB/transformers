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

import gc
import unittest

from transformers import PhimoeConfig, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import AutoModelForCausalLM, PhimoeForCausalLM, PhimoeForSequenceClassification, PhimoeModel


class PhimoeModelTester:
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
        num_key_value_heads=4,
        intermediate_size=37,
        max_position_embeddings=512,
        original_max_position_embeddings=512,
        initializer_range=0.02,
        num_labels=3,
        pad_token_id=0,
        num_local_experts=4,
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
        self.max_position_embeddings = max_position_embeddings
        self.original_max_position_embeddings = original_max_position_embeddings
        self.initializer_range = initializer_range
        self.num_labels = num_labels
        self.pad_token_id = pad_token_id
        self.num_local_experts = num_local_experts

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        input_mask = None
        if self.use_input_mask:
            input_mask = torch.tril(torch.ones_like(input_ids).to(torch_device))
        token_labels = None
        if self.use_labels:
            token_labels = ids_tensor([self.batch_size, self.seq_length], self.num_labels)
        config = self.get_config()
        return config, input_ids, input_mask, token_labels

    def get_config(self):
        return PhimoeConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            intermediate_size=self.intermediate_size,
            hidden_act="silu",
            max_position_embeddings=self.max_position_embeddings,
            original_max_position_embeddings=self.original_max_position_embeddings,
            initializer_range=self.initializer_range,
            pad_token_id=self.pad_token_id,
            num_experts_per_tok=2,
            num_local_experts=self.num_local_experts,
            router_jitter_noise=0.01,
            input_jitter_noise=0.01,
            attention_bias=True,
            lm_head_bias=True,
            rope_scaling={
                "type": "longrope",
                "short_factor": [1.0] * 4,
                "long_factor": [2.0] * 4,
                "short_mscale": 1.0,
                "long_mscale": 1.0,
                "original_max_position_embeddings": self.original_max_position_embeddings,
            },
        )

    def create_and_check_model(self, config, input_ids, input_mask, token_labels):
        model = PhimoeModel(config=config).to(torch_device).eval()
        result = model(input_ids, attention_mask=input_mask)
        result = model(input_ids)
        self.parent.assertEqual(result.last_hidden_state.shape, (self.batch_size, self.seq_length, self.hidden_size))

    def create_and_check_for_causal_lm(self, config, input_ids, input_mask, token_labels):
        model = PhimoeForCausalLM(config=config).to(torch_device).eval()
        result = model(input_ids, attention_mask=input_mask, labels=token_labels)
        self.parent.assertEqual(result.logits.shape, (self.batch_size, self.seq_length, self.vocab_size))

    def create_and_check_decoder_model_past_large_inputs(self, config, input_ids, input_mask, token_labels):
        model = PhimoeForCausalLM(config=config).to(torch_device).eval()
        outputs = model(input_ids, attention_mask=input_mask, use_cache=True)
        next_tokens = ids_tensor((self.batch_size, 3), config.vocab_size)
        next_mask = torch.ones((self.batch_size, 3), dtype=input_mask.dtype, device=input_mask.device)
        next_input_ids = torch.cat([input_ids, next_tokens], dim=-1)
        next_attention_mask = torch.cat([input_mask, next_mask], dim=-1)

        output_from_no_past = model(next_input_ids, attention_mask=next_attention_mask).logits[:, -3:]
        output_from_past = model(
            next_tokens,
            attention_mask=next_attention_mask,
            past_key_values=outputs.past_key_values,
        ).logits
        self.parent.assertTrue(torch.allclose(output_from_past, output_from_no_past, atol=1e-4, rtol=1e-4))

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, input_mask, token_labels = self.prepare_config_and_inputs()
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

    def setUp(self):
        self.model_tester = PhimoeModelTester(self)
        self.config_tester = ConfigTester(self, config_class=PhimoeConfig)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    def test_for_causal_lm(self):
        self.model_tester.create_and_check_for_causal_lm(*self.model_tester.prepare_config_and_inputs())

    def test_decoder_model_past_large_inputs(self):
        self.model_tester.create_and_check_decoder_model_past_large_inputs(
            *self.model_tester.prepare_config_and_inputs()
        )

    def test_phimoe_sequence_classification(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.num_labels = 3
        labels = ids_tensor([self.model_tester.batch_size], config.num_labels)
        model = PhimoeForSequenceClassification(config).to(torch_device).eval()
        result = model(**inputs, labels=labels)
        self.assertEqual(result.logits.shape, (self.model_tester.batch_size, config.num_labels))

    def test_logits_to_keep(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = PhimoeForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            full_logits = model(**inputs).logits
            last_logits = model(**inputs, logits_to_keep=2).logits
        self.assertEqual(last_logits.shape, (self.model_tester.batch_size, 2, config.vocab_size))
        torch.testing.assert_close(last_logits, full_logits[:, -2:])

    def test_eager_attention_uses_sliding_window(self):
        config = self.model_tester.get_config()
        config._attn_implementation = "eager"
        config.sliding_window = 2
        model = PhimoeModel(config)
        input_tensor = torch.zeros(1, 5, config.hidden_size)
        mask = model._update_causal_mask(None, input_tensor, torch.arange(5), None, False)
        self.assertTrue((mask[0, 0, -1, :2] == torch.finfo(mask.dtype).min).all())
        self.assertTrue((mask[0, 0, -1, 2:] == 0).all())

    def test_sparse_mixer_two_stage_weights(self):
        config = self.model_tester.get_config()
        model = PhimoeModel(config)
        scores = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        weights, selected = model.layers[0].block_sparse_moe.sparsemixer(
            scores, top_k=2, jitter_eps=0.01, training=False
        )
        self.assertEqual(selected.tolist(), [[3, 2]])
        torch.testing.assert_close(weights, torch.ones_like(weights))

    def test_long_rope_switches_factors_at_original_context_length(self):
        config = self.model_tester.get_config()
        config.max_position_embeddings = 32
        config.original_max_position_embeddings = 8
        config.rope_scaling = {
            "type": "longrope",
            "short_factor": [1.0] * 4,
            "long_factor": [2.0] * 4,
            "short_mscale": 1.1,
            "long_mscale": 1.2,
            "original_max_position_embeddings": 8,
        }
        model = PhimoeModel(config)
        rotary = model.layers[0].self_attn.rotary_emb
        x = torch.zeros(1, config.num_key_value_heads, 9, config.hidden_size // config.num_attention_heads)
        short_cos, short_sin = rotary(x, seq_len=8)
        long_cos, long_sin = rotary(x, seq_len=9)
        self.assertEqual(short_cos.shape, (8, 8))
        self.assertEqual(long_cos.shape, (9, 8))
        self.assertFalse(torch.allclose(short_cos[-1], long_cos[-1]))
        self.assertFalse(torch.allclose(short_sin[-1], long_sin[-1]))

    def test_left_padding_and_position_ids(self):
        config = self.model_tester.get_config()
        config.num_hidden_layers = 1
        model = PhimoeForCausalLM(config).to(torch_device).eval()
        short_ids = torch.tensor([[2, 3, 4, 5]], device=torch_device)
        long_ids = torch.tensor([[8, 9, 10, 11, 12, 13]], device=torch_device)
        padded_ids = torch.tensor([[0, 0, 2, 3, 4, 5], [8, 9, 10, 11, 12, 13]], device=torch_device)
        mask = padded_ids.ne(0).long()

        with torch.no_grad():
            default_positions = model(padded_ids, attention_mask=mask).logits
            explicit_positions = model(
                padded_ids,
                attention_mask=mask,
                position_ids=torch.arange(padded_ids.shape[1], device=torch_device).unsqueeze(0),
            ).logits
            torch.testing.assert_close(default_positions, explicit_positions)

            shifted_positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
            padded = model(padded_ids, attention_mask=mask, position_ids=shifted_positions).logits
            short = model(short_ids).logits
            long = model(long_ids).logits
            torch.testing.assert_close(padded[0, 2:], short[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(padded[1], long[0], atol=1e-5, rtol=1e-5)

    def test_grouped_query_cache_format(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.num_key_value_heads = 2
        model = PhimoeForCausalLM(config).to(torch_device).eval()
        past_key_values = model(**inputs, use_cache=True).past_key_values
        self.assertEqual(len(past_key_values), config.num_hidden_layers)
        batch_size, sequence_length = inputs["input_ids"].shape
        head_dim = config.hidden_size // config.num_attention_heads
        for key, value in past_key_values:
            self.assertEqual(key.shape, (batch_size, config.num_key_value_heads, sequence_length, head_dim))
            self.assertEqual(value.shape, (batch_size, config.num_key_value_heads, sequence_length, head_dim))

    def test_load_balancing_loss(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.output_router_logits = True
        model = PhimoeForCausalLM(config).to(torch_device).eval()
        result = model(**inputs)
        self.assertEqual(len(result.router_logits), config.num_hidden_layers)
        self.assertEqual(
            result.router_logits[0].shape,
            (self.model_tester.batch_size * self.model_tester.seq_length, config.num_local_experts),
        )
        self.assertTrue(torch.isfinite(result.aux_loss))
        result.aux_loss.backward()


@slow
@require_torch
class PhimoeIntegrationTest(unittest.TestCase):
    def test_matches_original_checkpoint(self):
        checkpoint = "microsoft/Phi-3.5-MoE-instruct"
        revision = "a722adb01351"
        input_ids = torch.tensor([[0, 0, 1212, 318, 281], [1672, 2643, 290, 428, 318]])
        attention_mask = input_ids.ne(0).long()

        original = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            revision=revision,
            trust_remote_code=True,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        ).eval()
        with torch.no_grad():
            expected_logits = original(input_ids, attention_mask=attention_mask, use_cache=False).logits
            expected_sequences = original.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=5,
                do_sample=False,
                use_cache=True,
            )
        del original
        gc.collect()

        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            revision=revision,
            trust_remote_code=False,
            torch_dtype=torch.float32,
            attn_implementation="eager",
        ).eval()
        with torch.no_grad():
            actual_logits = model(input_ids, attention_mask=attention_mask, use_cache=False).logits
            actual_sequences = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=5,
                do_sample=False,
                use_cache=True,
            )
        torch.testing.assert_close(actual_logits, expected_logits, atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.equal(actual_sequences, expected_sequences))
