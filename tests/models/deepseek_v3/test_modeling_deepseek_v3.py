# coding=utf-8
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
"""Testing suite for the PyTorch DeepSeek-V3 model."""

import unittest

from transformers import DeepseekV3Config, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import DeepseekV3ForCausalLM, DeepseekV3ForSequenceClassification, DeepseekV3Model


class DeepseekV3ModelTester:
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
        num_hidden_layers=3,
        num_attention_heads=4,
        intermediate_size=48,
        moe_intermediate_size=12,
        n_shared_experts=1,
        n_routed_experts=8,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        kv_lora_rank=16,
        q_lora_rank=12,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        hidden_act="silu",
        max_position_embeddings=128,
        initializer_range=0.02,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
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
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.n_group = n_group
        self.topk_group = topk_group
        self.num_experts_per_tok = num_experts_per_tok
        self.first_k_dense_replace = first_k_dense_replace
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        input_mask = None
        if self.use_input_mask:
            input_mask = torch.tril(torch.ones_like(input_ids).to(torch_device))
        token_labels = ids_tensor([self.batch_size, self.seq_length], self.vocab_size) if self.use_labels else None
        config = self.get_config()
        return config, input_ids, input_mask, token_labels

    def get_config(self):
        return DeepseekV3Config(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            moe_intermediate_size=self.moe_intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            n_shared_experts=self.n_shared_experts,
            n_routed_experts=self.n_routed_experts,
            n_group=self.n_group,
            topk_group=self.topk_group,
            num_experts_per_tok=self.num_experts_per_tok,
            first_k_dense_replace=self.first_k_dense_replace,
            kv_lora_rank=self.kv_lora_rank,
            q_lora_rank=self.q_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            hidden_act=self.hidden_act,
            max_position_embeddings=self.max_position_embeddings,
            rope_scaling={
                "type": "yarn",
                "factor": 4.0,
                "original_max_position_embeddings": 32,
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
            },
            initializer_range=self.initializer_range,
            pad_token_id=self.pad_token_id,
            bos_token_id=self.bos_token_id,
            eos_token_id=self.eos_token_id,
        )

    def create_and_check_model(self, config, input_ids, input_mask, token_labels):
        model = DeepseekV3Model(config=config).to(torch_device).eval()
        result = model(input_ids, attention_mask=input_mask)
        result = model(input_ids)
        self.parent.assertEqual(result.last_hidden_state.shape, (self.batch_size, self.seq_length, self.hidden_size))

    def create_and_check_for_causal_lm(self, config, input_ids, input_mask, token_labels):
        model = DeepseekV3ForCausalLM(config=config).to(torch_device).eval()
        result = model(input_ids, attention_mask=input_mask, labels=token_labels)
        self.parent.assertEqual(result.logits.shape, (self.batch_size, self.seq_length, self.vocab_size))
        self.parent.assertIsNotNone(result.loss)

    def create_and_check_decoder_model_past_large_inputs(self, config, input_ids, input_mask, token_labels):
        model = DeepseekV3ForCausalLM(config=config).to(torch_device).eval()
        outputs = model(input_ids, attention_mask=input_mask, use_cache=True)
        past_key_values = outputs.past_key_values
        next_tokens = ids_tensor((self.batch_size, 3), config.vocab_size)
        next_mask = torch.ones_like(next_tokens)
        next_input_ids = torch.cat([input_ids, next_tokens], dim=-1)
        next_attention_mask = torch.cat([input_mask, next_mask], dim=-1)
        output_from_no_past = model(next_input_ids, attention_mask=next_attention_mask).logits[:, -3:]
        output_from_past = model(
            next_tokens, attention_mask=next_attention_mask, past_key_values=past_key_values
        ).logits
        self.parent.assertTrue(torch.allclose(output_from_past, output_from_no_past, atol=1e-4, rtol=1e-4))

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, input_mask, token_labels = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids, "attention_mask": input_mask}


@require_torch
class DeepseekV3ModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    all_model_classes = (
        (DeepseekV3Model, DeepseekV3ForCausalLM, DeepseekV3ForSequenceClassification) if is_torch_available() else ()
    )
    pipeline_model_mapping = (
        {
            "feature-extraction": DeepseekV3Model,
            "text-generation": DeepseekV3ForCausalLM,
            "text-classification": DeepseekV3ForSequenceClassification,
        }
        if is_torch_available()
        else {}
    )
    test_headmasking = False
    test_pruning = False
    # The no-auxiliary-loss router bias only affects discrete expert selection, and unused experts have no gradient.
    test_all_params_have_gradient = False
    fx_compatible = False

    def setUp(self):
        self.model_tester = DeepseekV3ModelTester(self)
        self.config_tester = ConfigTester(self, config_class=DeepseekV3Config, hidden_size=37)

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

    def test_past_key_values_format(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = DeepseekV3ForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            past_key_values = model(**inputs, use_cache=True).past_key_values
        key_shape = (
            self.model_tester.batch_size,
            config.num_attention_heads,
            self.model_tester.seq_length,
            config.qk_nope_head_dim + config.qk_rope_head_dim,
        )
        value_shape = (*key_shape[:-1], config.v_head_dim)
        self.assertEqual(len(past_key_values), config.num_hidden_layers)
        for key_states, value_states in past_key_values:
            self.assertEqual(key_states.shape, key_shape)
            self.assertEqual(value_states.shape, value_shape)

    def _check_past_key_values_for_generate(self, batch_size, decoder_past_key_values, cache_length, config):
        key_shape = (
            batch_size,
            config.num_attention_heads,
            cache_length,
            config.qk_nope_head_dim + config.qk_rope_head_dim,
        )
        value_shape = (*key_shape[:-1], config.v_head_dim)
        if hasattr(decoder_past_key_values, "key_cache"):
            self.assertListEqual(
                [key.shape for key in decoder_past_key_values.key_cache],
                [key_shape] * len(decoder_past_key_values.key_cache),
            )
            self.assertListEqual(
                [value.shape for value in decoder_past_key_values.value_cache],
                [value_shape] * len(decoder_past_key_values.value_cache),
            )
        else:
            self.assertListEqual(
                [layer_past[0].shape for layer_past in decoder_past_key_values],
                [key_shape] * len(decoder_past_key_values),
            )
            self.assertListEqual(
                [layer_past[1].shape for layer_past in decoder_past_key_values],
                [value_shape] * len(decoder_past_key_values),
            )

    def test_left_padding_uses_standard_attention_mask(self):
        config, input_ids, _, _ = self.model_tester.prepare_config_and_inputs()
        config._attn_implementation = "eager"
        model = DeepseekV3ForCausalLM(config).to(torch_device).eval()
        input_ids = input_ids[:1, :5]
        padding = torch.full((1, 3), config.pad_token_id, dtype=input_ids.dtype, device=input_ids.device)
        padded_ids = torch.cat((padding, input_ids), dim=1)
        attention_mask = padded_ids.ne(config.pad_token_id).long()
        # Explicit real-token positions make this an invariance check. The default remains 0..seq_len-1.
        position_ids = attention_mask.cumsum(-1) - 1
        position_ids = position_ids.masked_fill(attention_mask == 0, 0)
        with torch.no_grad():
            expected = model(input_ids, use_cache=False).logits
            actual = model(
                padded_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
            ).logits[:, -input_ids.shape[1] :]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_hidden_states_and_attentions(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = DeepseekV3Model(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True, output_attentions=True)
        self.assertEqual(len(outputs.hidden_states), config.num_hidden_layers + 1)
        self.assertEqual(len(outputs.attentions), config.num_hidden_layers)
        self.assertEqual(
            outputs.attentions[0].shape,
            (
                self.model_tester.batch_size,
                config.num_attention_heads,
                self.model_tester.seq_length,
                self.model_tester.seq_length,
            ),
        )
