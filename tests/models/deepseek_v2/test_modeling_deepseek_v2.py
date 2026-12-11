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
"""Testing suite for the PyTorch DeepseekV2 model."""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import DeepseekV2Config, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import DeepseekV2ForCausalLM, DeepseekV2Model
    from transformers.cache_utils import Cache
    from transformers.models.deepseek_v2.convert_deepseek_v2_to_hf import convert_deepseek_v2_checkpoint
    from transformers.models.deepseek_v2.modeling_deepseek_v2 import DeepseekV2RotaryEmbedding


class DeepseekV2ModelTester:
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
        intermediate_size=48,
        moe_intermediate_size=12,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_shared_experts=1,
        n_routed_experts=8,
        routed_scaling_factor=2.5,
        kv_lora_rank=16,
        q_lora_rank=16,
        qk_rope_head_dim=8,
        v_head_dim=8,
        qk_nope_head_dim=8,
        n_group=2,
        topk_group=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        norm_topk_prob=False,
        aux_loss_alpha=0.001,
        max_position_embeddings=128,
        initializer_range=0.02,
        attention_dropout=0.0,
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
        self.n_group = n_group
        self.topk_group = topk_group
        self.num_experts_per_tok = num_experts_per_tok
        self.first_k_dense_replace = first_k_dense_replace
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_alpha = aux_loss_alpha
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.attention_dropout = attention_dropout
        self.pad_token_id = pad_token_id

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
            topk_method="group_limited_greedy",
            n_group=self.n_group,
            topk_group=self.topk_group,
            num_experts_per_tok=self.num_experts_per_tok,
            moe_layer_freq=1,
            first_k_dense_replace=self.first_k_dense_replace,
            norm_topk_prob=self.norm_topk_prob,
            scoring_func="softmax",
            aux_loss_alpha=self.aux_loss_alpha,
            seq_aux=True,
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            attention_dropout=self.attention_dropout,
            pad_token_id=self.pad_token_id,
            bos_token_id=1,
            eos_token_id=2,
            rope_scaling={
                "rope_type": "yarn",
                "factor": 3.0,
                "original_max_position_embeddings": 32,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "mscale": 0.707,
                "mscale_all_dim": 0.707,
            },
        )

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        input_mask = None
        if self.use_input_mask:
            input_mask = torch.tril(torch.ones_like(input_ids).to(torch_device))
        config = self.get_config()
        return config, input_ids, input_mask

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, input_mask = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids, "attention_mask": input_mask}

    def create_and_check_model(self, config, input_ids, input_mask):
        model = DeepseekV2Model(config=config).to(torch_device)
        model.eval()
        result = model(input_ids, attention_mask=input_mask)
        result = model(input_ids)
        self.parent.assertEqual(
            result.last_hidden_state.shape,
            (self.batch_size, self.seq_length, self.hidden_size),
        )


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
        key_shape = (batch_size, config.num_key_value_heads, cache_length, config.qk_head_dim)
        value_shape = (batch_size, config.num_key_value_heads, cache_length, config.v_head_dim)
        if isinstance(decoder_past_key_values, Cache):
            key_cache = decoder_past_key_values.key_cache
            value_cache = decoder_past_key_values.value_cache
        else:
            self.assertTrue(all(isinstance(layer_past, tuple) for layer_past in decoder_past_key_values))
            key_cache = [layer_past[0] for layer_past in decoder_past_key_values]
            value_cache = [layer_past[1] for layer_past in decoder_past_key_values]
        self.assertListEqual([key.shape for key in key_cache], [key_shape] * len(key_cache))
        self.assertListEqual([value.shape for value in value_cache], [value_shape] * len(value_cache))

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

    def test_left_padding_does_not_affect_real_tokens(self):
        config = self.model_tester.get_config()
        model = DeepseekV2ForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[2, 3, 4, 5, 6, 7], [8, 0, 0, 9, 10, 11]], device=torch_device)
        changed_pad_ids = input_ids.clone()
        changed_pad_ids[1, 1:3] = torch.tensor([12, 13], device=torch_device)
        attention_mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1]], device=torch_device)

        with torch.no_grad():
            logits = model(input_ids, attention_mask=attention_mask).logits
            changed_logits = model(changed_pad_ids, attention_mask=attention_mask).logits

        torch.testing.assert_close(logits[1, 3:], changed_logits[1, 3:], atol=1e-5, rtol=1e-5)

    def test_yarn_uses_released_scaling_factor(self):
        config = self.model_tester.get_config()
        config.rope_scaling["factor"] = 3.0
        config.max_position_embeddings = 128
        config.rope_scaling["original_max_position_embeddings"] = 32
        rotary = DeepseekV2RotaryEmbedding(config)
        config.max_position_embeddings = 96
        same_scaling_rotary = DeepseekV2RotaryEmbedding(config)
        torch.testing.assert_close(rotary.inv_freq, same_scaling_rotary.inv_freq)
        config.rope_scaling["original_max_position_embeddings"] = 128
        changed_rotary = DeepseekV2RotaryEmbedding(config)
        self.assertFalse(torch.allclose(rotary.inv_freq, changed_rotary.inv_freq))

    @unittest.skip("SDPA's Flash backend does not support different key and value head dimensions")
    def test_sdpa_can_dispatch_on_flash(self):
        pass


@require_torch
class DeepseekV2ConversionTest(unittest.TestCase):
    def test_config_only_conversion(self):
        released_config = {
            "architectures": ["DeepseekV2ForCausalLM"],
            "model_type": "deepseek_v2",
            "auto_map": {"AutoConfig": "configuration_deepseek.DeepseekV2Config"},
            "hidden_size": 32,
            "intermediate_size": 48,
            "moe_intermediate_size": 12,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "n_shared_experts": 1,
            "n_routed_experts": 8,
            "n_group": 2,
            "topk_group": 1,
            "num_experts_per_tok": 2,
            "kv_lora_rank": 16,
            "q_lora_rank": 16,
            "qk_rope_head_dim": 8,
            "qk_nope_head_dim": 8,
            "v_head_dim": 8,
            "vocab_size": 99,
            "rope_scaling": {"type": "yarn", "factor": 3},
        }
        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            with open(Path(input_dir) / "config.json", "w") as file:
                json.dump(released_config, file)
            convert_deepseek_v2_checkpoint(input_dir, output_dir)
            self.assertEqual([path.name for path in Path(output_dir).iterdir()], ["config.json"])
            config = DeepseekV2Config.from_pretrained(output_dir)
            self.assertEqual(config.hidden_size, 32)
            self.assertEqual(config.rope_scaling["rope_type"], "yarn")
            self.assertNotIn("type", config.rope_scaling)
            self.assertFalse(hasattr(config, "auto_map"))
