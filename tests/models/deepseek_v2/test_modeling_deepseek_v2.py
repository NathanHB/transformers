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
"""Testing suite for the PyTorch DeepSeek-V2 model."""

import copy
import tempfile
import unittest

from transformers import AutoConfig, DeepseekV2Config, is_torch_available, set_seed
from transformers.cache_utils import Cache
from transformers.testing_utils import (
    require_torch,
    require_torch_large_accelerator,
    require_torch_sdpa,
    slow,
    torch_device,
)

from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import DeepseekV2ForCausalLM, DeepseekV2Model
    from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2RotaryEmbedding


class DeepseekV2ModelTester:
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
        intermediate_size=37,
        moe_intermediate_size=12,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=2,
        n_routed_experts=8,
        routed_scaling_factor=16.0,
        kv_lora_rank=16,
        q_lora_rank=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        qk_nope_head_dim=16,
        topk_method="group_limited_greedy",
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        moe_layer_freq=1,
        first_k_dense_replace=2,
        norm_topk_prob=False,
        scoring_func="softmax",
        aux_loss_alpha=0.001,
        seq_aux=True,
        hidden_act="silu",
        max_position_embeddings=512,
        initializer_range=0.02,
        attention_dropout=0.1,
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
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.topk_method = topk_method
        self.n_group = n_group
        self.topk_group = topk_group
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_layer_freq = moe_layer_freq
        self.first_k_dense_replace = first_k_dense_replace
        self.norm_topk_prob = norm_topk_prob
        self.scoring_func = scoring_func
        self.aux_loss_alpha = aux_loss_alpha
        self.seq_aux = seq_aux
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.attention_dropout = attention_dropout
        self.num_labels = num_labels
        self.pad_token_id = pad_token_id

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
        return DeepseekV2Config(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            moe_intermediate_size=self.moe_intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            n_shared_experts=self.n_shared_experts,
            n_routed_experts=self.n_routed_experts,
            routed_scaling_factor=self.routed_scaling_factor,
            kv_lora_rank=self.kv_lora_rank,
            q_lora_rank=self.q_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            qk_nope_head_dim=self.qk_nope_head_dim,
            topk_method=self.topk_method,
            n_group=self.n_group,
            topk_group=self.topk_group,
            num_experts_per_tok=self.num_experts_per_tok,
            moe_layer_freq=self.moe_layer_freq,
            first_k_dense_replace=self.first_k_dense_replace,
            norm_topk_prob=self.norm_topk_prob,
            scoring_func=self.scoring_func,
            aux_loss_alpha=self.aux_loss_alpha,
            seq_aux=self.seq_aux,
            hidden_act=self.hidden_act,
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            use_cache=True,
            pad_token_id=self.pad_token_id,
            bos_token_id=1,
            eos_token_id=2,
            attention_dropout=self.attention_dropout,
        )

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, input_mask, _ = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids, "attention_mask": input_mask}

    def create_and_check_model(self, config, input_ids, input_mask, token_labels):
        model = DeepseekV2Model(config=config).to(torch_device).eval()
        result = model(input_ids, attention_mask=input_mask)
        result = model(input_ids)
        self.parent.assertEqual(result.last_hidden_state.shape, (self.batch_size, self.seq_length, self.hidden_size))


@require_torch
class DeepseekV2ModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    all_model_classes = (DeepseekV2Model, DeepseekV2ForCausalLM) if is_torch_available() else ()
    all_generative_model_classes = (DeepseekV2ForCausalLM,) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": DeepseekV2Model, "text-generation": DeepseekV2ForCausalLM}
        if is_torch_available()
        else {}
    )
    test_headmasking = False
    test_pruning = False
    fx_compatible = False
    model_split_percents = [0.5, 0.7, 0.8]
    _torch_compile_train_cls = DeepseekV2ForCausalLM if is_torch_available() else None

    def setUp(self):
        self.model_tester = DeepseekV2ModelTester(self)
        self.config_tester = ConfigTester(self, config_class=DeepseekV2Config, hidden_size=37)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    def _check_past_key_values_for_generate(self, batch_size, decoder_past_key_values, cache_length, config):
        self.assertIsInstance(decoder_past_key_values, (tuple, Cache))
        key_shape = (
            batch_size,
            config.num_key_value_heads,
            cache_length,
            config.qk_nope_head_dim + config.qk_rope_head_dim,
        )
        value_shape = (batch_size, config.num_key_value_heads, cache_length, config.v_head_dim)
        if isinstance(decoder_past_key_values, Cache):
            self.assertListEqual(
                [key.shape for key in decoder_past_key_values.key_cache],
                [key_shape] * len(decoder_past_key_values.key_cache),
            )
            self.assertListEqual(
                [value.shape for value in decoder_past_key_values.value_cache],
                [value_shape] * len(decoder_past_key_values.value_cache),
            )
        else:
            for layer_past in decoder_past_key_values:
                self.assertEqual(layer_past[0].shape, key_shape)
                self.assertEqual(layer_past[1].shape, value_shape)

    def test_past_key_values_format(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        batch_size, seq_length = inputs["input_ids"].shape
        key_shape = (
            batch_size,
            config.num_key_value_heads,
            seq_length,
            config.qk_nope_head_dim + config.qk_rope_head_dim,
        )
        value_shape = (batch_size, config.num_key_value_heads, seq_length, config.v_head_dim)
        all_cache_shapes = [[key_shape, value_shape] for _ in range(config.num_hidden_layers)]
        super().test_past_key_values_format(custom_all_cache_shapes=all_cache_shapes)

    def test_left_padding_uses_standard_attention_mask(self):
        config = self.model_tester.get_config()
        config.num_hidden_layers = 2
        config.first_k_dense_replace = 1
        config.attention_dropout = 0.0
        model = DeepseekV2ForCausalLM(config).to(torch_device).eval()
        tokens = torch.tensor([[4, 8, 15, 16, 23]], device=torch_device)
        padded_tokens = torch.tensor([[0, 0, 4, 8, 15, 16, 23]], device=torch_device)
        attention_mask = padded_tokens.ne(0).long()
        position_ids = torch.arange(2, 7, device=torch_device).unsqueeze(0)
        with torch.no_grad():
            unpadded = model(tokens, position_ids=position_ids, use_cache=False).logits
            padded = model(padded_tokens, attention_mask=attention_mask, use_cache=False).logits
        torch.testing.assert_close(padded[:, 2:], unpadded, rtol=1e-5, atol=1e-5)

    def test_released_config_fields_roundtrip(self):
        config = self.model_tester.get_config()
        config.rope_scaling = {
            "rope_type": "yarn",
            "factor": 40,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 0.707,
            "mscale_all_dim": 0.707,
            "original_max_position_embeddings": 4,
        }
        config.max_position_embeddings = 160
        with tempfile.TemporaryDirectory() as directory:
            config.save_pretrained(directory)
            loaded = AutoConfig.from_pretrained(directory)
        self.assertIsInstance(loaded, DeepseekV2Config)
        self.assertEqual(loaded.first_k_dense_replace, config.first_k_dense_replace)
        self.assertEqual(loaded.moe_layer_freq, config.moe_layer_freq)
        self.assertNotIn("type", loaded.rope_scaling)

    def test_training_auxiliary_loss_has_gradient(self):
        config = self.model_tester.get_config()
        config.num_hidden_layers = 2
        config.first_k_dense_replace = 1
        config.attention_dropout = 0.0
        model = DeepseekV2ForCausalLM(config).to(torch_device).train()
        input_ids = ids_tensor([2, 4], config.vocab_size)
        loss = model(input_ids=input_ids, labels=input_ids).loss
        loss.backward()
        self.assertIsNotNone(model.model.layers[1].mlp.gate.weight.grad)

    @require_torch_sdpa
    @slow
    def test_eager_matches_sdpa(self):
        config = self.model_tester.get_config()
        config.attention_dropout = 0.0
        input_ids = ids_tensor([2, 5], config.vocab_size)
        eager_config = copy.deepcopy(config)
        eager_config._attn_implementation = "eager"
        set_seed(42)
        eager = DeepseekV2ForCausalLM(eager_config).to(torch_device).eval()
        sdpa_config = copy.deepcopy(config)
        sdpa_config._attn_implementation = "sdpa"
        set_seed(42)
        sdpa = DeepseekV2ForCausalLM(sdpa_config).to(torch_device).eval()
        with torch.no_grad():
            eager_logits = eager(input_ids, use_cache=False).logits
            sdpa_logits = sdpa(input_ids, use_cache=False).logits
        torch.testing.assert_close(eager_logits, sdpa_logits, rtol=1e-5, atol=1e-5)

    def test_rope_scaling_variants(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        scaling_factor = 10.0
        short_length = 10
        long_length = int(config.max_position_embeddings * 1.5)
        x = torch.randn(1, dtype=torch.float32, device=torch_device)
        short_positions = torch.arange(short_length, device=torch_device).unsqueeze(0)
        long_positions = torch.arange(long_length, device=torch_device).unsqueeze(0)

        original = DeepseekV2RotaryEmbedding(config=config).to(torch_device)
        original_cos_short, original_sin_short = original(x, short_positions)
        original_cos_long, original_sin_long = original(x, long_positions)

        config.rope_scaling = {"type": "linear", "factor": scaling_factor}
        linear = DeepseekV2RotaryEmbedding(config=config).to(torch_device)
        linear_cos_long, linear_sin_long = linear(x, long_positions)
        for position in range(0, long_length, int(scaling_factor)):
            original_position = int(position // scaling_factor)
            torch.testing.assert_close(linear_cos_long[:, position], original_cos_long[:, original_position])
            torch.testing.assert_close(linear_sin_long[:, position], original_sin_long[:, original_position])

        config.rope_scaling = {"type": "yarn", "factor": scaling_factor}
        yarn = DeepseekV2RotaryEmbedding(config=config).to(torch_device)
        yarn_cos_short, yarn_sin_short = yarn(x, short_positions)
        yarn_cos_long, yarn_sin_long = yarn(x, long_positions)
        torch.testing.assert_close(yarn_cos_short, yarn_cos_long[:, :short_length])
        torch.testing.assert_close(yarn_sin_short, yarn_sin_long[:, :short_length])
        self.assertFalse(torch.allclose(yarn_cos_short, original_cos_short))
        self.assertFalse(torch.allclose(yarn_sin_long, original_sin_long))


@require_torch_large_accelerator
class DeepseekV2IntegrationTest(unittest.TestCase):
    @slow
    def test_released_checkpoint_logits_and_generation(self):
        expected_logits = None
        expected_generation = None
        if expected_logits is None or expected_generation is None:
            self.skipTest("Expected values must be generated with the original implementation and released weights")

        model = DeepseekV2ForCausalLM.from_pretrained(
            "deepseek-ai/DeepSeek-V2",
            revision="4461458f186c",
            torch_dtype=torch.bfloat16,
            device_map="auto",
        ).eval()
        input_ids = torch.tensor([[0, 0, 3, 7, 11], [5, 13, 17, 29, 37]], device=torch_device)
        attention_mask = input_ids.ne(0).long()
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            generation = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=8,
                do_sample=False,
                use_cache=True,
            )
        torch.testing.assert_close(logits[:, -1, :16].float().cpu(), expected_logits)
        self.assertTrue(torch.equal(generation.cpu(), expected_generation))
