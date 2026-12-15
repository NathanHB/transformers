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
"""Testing suite for the PyTorch Nemotron-H model."""

import gc
import unittest

import pytest

from transformers import NemotronHConfig, is_torch_available
from transformers.testing_utils import require_torch, require_torch_accelerator, slow, torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import NemotronHForCausalLM, NemotronHModel
    from transformers.models.nemotron_h.modeling_nemotron_h import HybridMambaAttentionDynamicCache


class NemotronHModelTester:
    config_class = NemotronHConfig
    if is_torch_available():
        model_class = NemotronHModel
        for_causal_lm_class = NemotronHForCausalLM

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
        layer_types=None,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        hidden_act="relu2",
        attention_dropout=0.0,
        max_position_embeddings=128,
        initializer_range=0.02,
        pad_token_id=0,
        mamba_n_heads=4,
        mamba_d_head=8,
        mamba_n_groups=2,
        mamba_d_state=8,
        mamba_d_conv=4,
        mamba_chunk_size=4,
        n_routed_experts=8,
        moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=32,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        num_labels=3,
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
        self.layer_types = layer_types or ["moe", "attention"]
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.attention_dropout = attention_dropout
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.pad_token_id = pad_token_id
        self.mamba_n_heads = mamba_n_heads
        self.mamba_d_head = mamba_d_head
        self.mamba_n_groups = mamba_n_groups
        self.mamba_d_state = mamba_d_state
        self.mamba_d_conv = mamba_d_conv
        self.mamba_chunk_size = mamba_chunk_size
        self.n_routed_experts = n_routed_experts
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.n_group = n_group
        self.topk_group = topk_group
        self.num_labels = num_labels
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

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, input_mask, _ = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids, "attention_mask": input_mask}

    def get_config(self, **kwargs):
        return self.config_class(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            layer_types=self.layer_types,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            hidden_act=self.hidden_act,
            attention_dropout=self.attention_dropout,
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            pad_token_id=self.pad_token_id,
            mamba_n_heads=self.mamba_n_heads,
            mamba_d_head=self.mamba_d_head,
            mamba_n_groups=self.mamba_n_groups,
            mamba_d_state=self.mamba_d_state,
            mamba_d_conv=self.mamba_d_conv,
            mamba_chunk_size=self.mamba_chunk_size,
            n_routed_experts=self.n_routed_experts,
            moe_intermediate_size=self.moe_intermediate_size,
            moe_shared_expert_intermediate_size=self.moe_shared_expert_intermediate_size,
            num_experts_per_tok=self.num_experts_per_tok,
            n_group=self.n_group,
            topk_group=self.topk_group,
            **kwargs,
        )

    def create_and_check_model(self, config, input_ids, input_mask, token_labels):
        model = self.model_class(config=config).to(torch_device).eval()
        result = model(input_ids, attention_mask=input_mask)
        result = model(input_ids)
        self.parent.assertEqual(result.last_hidden_state.shape, (self.batch_size, self.seq_length, self.hidden_size))

    def create_and_check_for_causal_lm(self, config, input_ids, input_mask, token_labels):
        model = self.for_causal_lm_class(config=config).to(torch_device).eval()
        result = model(input_ids, attention_mask=input_mask, labels=token_labels)
        result = model(input_ids, attention_mask=input_mask)
        result = model(input_ids, labels=token_labels)
        result = model(input_ids)
        self.parent.assertEqual(result.logits.shape, (self.batch_size, self.seq_length, self.vocab_size))

    def create_and_check_decoder_model_past_large_inputs(self, config, input_ids, input_mask, token_labels):
        config.num_hidden_layers = 4
        config.layer_types = ["mamba", "moe", "mlp", "attention"]
        model = self.for_causal_lm_class(config=config).to(torch_device).eval()
        input_mask = torch.ones_like(input_ids)
        past_key_values = HybridMambaAttentionDynamicCache(
            config, input_ids.shape[0], model.dtype, device=model.device
        )
        outputs = model(input_ids, attention_mask=input_mask, past_key_values=past_key_values, use_cache=True)

        next_tokens = ids_tensor((self.batch_size, 3), config.vocab_size)
        next_input_ids = torch.cat([input_ids, next_tokens], dim=-1)
        next_mask = torch.ones_like(next_input_ids)
        output_from_no_past = model(next_input_ids, attention_mask=next_mask, use_cache=False).logits[:, -3:]
        output_from_past = model(
            next_tokens,
            attention_mask=next_mask,
            past_key_values=outputs.past_key_values,
            cache_position=torch.arange(
                input_ids.shape[1], input_ids.shape[1] + next_tokens.shape[1], device=model.device
            ),
            use_cache=True,
        ).logits
        torch.testing.assert_close(output_from_past, output_from_no_past, atol=1e-4, rtol=1e-4)


@require_torch
class NemotronHModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    model_tester_class = NemotronHModelTester
    all_model_classes = (NemotronHModel, NemotronHForCausalLM) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": NemotronHModel, "text-generation": NemotronHForCausalLM} if is_torch_available() else {}
    )
    model_split_percents = [0.5, 0.85, 0.95]

    def setUp(self):
        self.model_tester = self.model_tester_class(self)
        self.config_tester = ConfigTester(self, config_class=NemotronHConfig, hidden_size=64)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    def test_for_causal_lm(self):
        self.model_tester.create_and_check_for_causal_lm(*self.model_tester.prepare_config_and_inputs())

    def test_all_block_types(self):
        config = self.model_tester.get_config()
        config.num_hidden_layers = 4
        config.layer_types = ["mamba", "moe", "mlp", "attention"]
        _, input_ids, input_mask, _ = self.model_tester.prepare_config_and_inputs()
        model = NemotronHForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model(input_ids, attention_mask=input_mask)
        self.assertEqual(outputs.logits.shape, (self.model_tester.batch_size, self.model_tester.seq_length, 99))

    def test_single_sequence_left_padding(self):
        config = self.model_tester.get_config()
        config.num_hidden_layers = 4
        config.layer_types = ["mamba", "moe", "mlp", "attention"]
        model = NemotronHForCausalLM(config).to(torch_device).eval()
        input_ids = ids_tensor((1, self.model_tester.seq_length), config.vocab_size)
        padding = 3
        padded_ids = torch.cat(
            [torch.zeros(1, padding, dtype=input_ids.dtype, device=input_ids.device), input_ids], dim=1
        )
        attention_mask = torch.cat(
            [torch.zeros(1, padding, dtype=torch.long, device=input_ids.device), torch.ones_like(input_ids)],
            dim=1,
        )
        with torch.no_grad():
            padded = model(padded_ids, attention_mask=attention_mask, use_cache=False).logits[:, padding:]
            unpadded = model(input_ids, use_cache=False).logits
            padded_generation = model.generate(padded_ids, attention_mask=attention_mask, max_new_tokens=5)
            unpadded_generation = model.generate(input_ids, max_new_tokens=5)
        torch.testing.assert_close(padded, unpadded, atol=1e-4, rtol=1e-4)
        self.assertTrue(torch.equal(padded_generation[:, padding:], unpadded_generation))

    def test_decoder_model_past_with_large_inputs(self):
        self.model_tester.create_and_check_decoder_model_past_large_inputs(
            *self.model_tester.prepare_config_and_inputs()
        )

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        self.assertIsInstance(past_key_values, HybridMambaAttentionDynamicCache)
        attention_shape = (batch_size, config.num_key_value_heads, seq_length, config.head_dim)
        conv_shape = (
            batch_size,
            config.mamba_n_heads * config.mamba_d_head + 2 * config.mamba_n_groups * config.mamba_d_state,
            config.mamba_d_conv,
        )
        ssm_shape = (batch_size, config.mamba_n_heads, config.mamba_d_head, config.mamba_d_state)
        for idx, layer_type in enumerate(config.layer_types):
            if layer_type == "mamba":
                self.assertEqual(past_key_values.conv_states[idx].shape, conv_shape)
                self.assertEqual(past_key_values.ssm_states[idx].shape, ssm_shape)
            elif layer_type == "attention":
                self.assertEqual(past_key_values.key_cache[idx].shape, attention_shape)
                self.assertEqual(past_key_values.value_cache[idx].shape, attention_shape)

    def _check_caches_are_equal(self, cache1, cache2):
        self.assertIsInstance(cache1, HybridMambaAttentionDynamicCache)
        self.assertIsInstance(cache2, HybridMambaAttentionDynamicCache)
        self.assertEqual(len(cache1), len(cache2))
        for idx in range(len(cache1)):
            torch.testing.assert_close(cache1.key_cache[idx], cache2.key_cache[idx])
            torch.testing.assert_close(cache1.value_cache[idx], cache2.value_cache[idx])
            torch.testing.assert_close(cache1.conv_states[idx], cache2.conv_states[idx])
            torch.testing.assert_close(cache1.ssm_states[idx], cache2.ssm_states[idx])

    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        expected_num_attentions = config.layer_types.count("attention")
        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class), output_attentions=True)
            self.assertEqual(len(outputs.attentions), expected_num_attentions)
            self.assertEqual(
                outputs.attentions[0].shape[-3:],
                (self.model_tester.num_attention_heads, self.model_tester.seq_length, self.model_tester.seq_length),
            )

    def test_batching_equivalence(self):
        use_input_mask = self.model_tester.use_input_mask
        self.model_tester.use_input_mask = False
        super().test_batching_equivalence()
        self.model_tester.use_input_mask = use_input_mask

    @pytest.mark.generate
    def test_left_padding_compatibility(self):
        super().test_left_padding_compatibility(unpadded_custom_inputs={"attention_mask": None})

    def test_reverse_loading_mapping(self, check_keys_were_modified=True):
        all_model_classes = self.all_model_classes
        self.all_model_classes = (NemotronHForCausalLM,)
        try:
            super().test_reverse_loading_mapping(check_keys_were_modified)
        finally:
            self.all_model_classes = all_model_classes

    def test_released_config_names_are_converted(self):
        config = NemotronHConfig.from_dict(
            {
                "model_type": "nemotron_h",
                "num_hidden_layers": 3,
                "hybrid_override_pattern": "ME*",
                "mamba_num_heads": 4,
                "mamba_head_dim": 8,
                "n_groups": 2,
                "ssm_state_size": 16,
                "conv_kernel": 4,
                "chunk_size": 8,
                "layer_norm_epsilon": 2e-5,
                "mlp_hidden_act": "relu2",
                "use_bias": False,
                "use_conv_bias": True,
                "norm_eps": 1e-3,
                "rope_theta": 10000,
            }
        )
        self.assertEqual(config.layer_types, ["mamba", "moe", "attention"])
        self.assertEqual((config.mamba_n_heads, config.mamba_d_head), (4, 8))
        self.assertEqual((config.mamba_n_groups, config.mamba_d_state), (2, 16))
        self.assertEqual(config.rms_norm_eps, 2e-5)
        serialized = config.to_dict()
        self.assertEqual(serialized["layer_types"], ["mamba", "moe", "attention"])
        self.assertEqual(serialized["mamba_n_heads"], 4)
        self.assertEqual(serialized["mamba_d_state"], 16)
        for original_name in ("hybrid_override_pattern", "mamba_num_heads", "ssm_state_size", "norm_eps"):
            self.assertNotIn(original_name, serialized)


@slow
@require_torch
@require_torch_accelerator
class NemotronHModelIntegrationTest(unittest.TestCase):
    def test_matches_released_implementation(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        checkpoint = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
        revision = "5a48de7e98cc"
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=revision)
        inputs = tokenizer(["The future of AI is"] * 2, return_tensors="pt").to(torch_device)

        reference = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            revision=revision,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        self.assertTrue(type(reference).__module__.startswith("transformers_modules"))
        with torch.no_grad():
            reference_logits = reference(**inputs, use_cache=False).logits.cpu()
            reference_generation = reference.generate(
                **inputs, max_new_tokens=5, do_sample=False, use_cache=False
            ).cpu()
        del reference
        gc.collect()
        torch.cuda.empty_cache()

        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            revision=revision,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        with torch.no_grad():
            logits = model(**inputs, use_cache=False).logits.cpu()
            generation = model.generate(**inputs, max_new_tokens=5, do_sample=False, use_cache=False).cpu()
        torch.testing.assert_close(logits, reference_logits, atol=2e-2, rtol=2e-2)
        self.assertTrue(torch.equal(generation, reference_generation))
