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
"""Testing suite for the PyTorch LongCat-Flash model."""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, Cache, LongcatFlashConfig, is_torch_available
from transformers.testing_utils import (
    require_read_token,
    require_torch,
    require_torch_large_accelerator,
    slow,
    torch_device,
)

from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import LongcatFlashForCausalLM, LongcatFlashModel
    from transformers.models.longcat_flash.convert_longcat_flash_to_hf import convert_longcat_flash_checkpoint


class LongcatFlashModelTester:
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
        ffn_hidden_size=36,
        expert_ffn_hidden_size=12,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=4,
        routed_scaling_factor=6.0,
        kv_lora_rank=16,
        q_lora_rank=32,
        qk_rope_head_dim=16,
        v_head_dim=32,
        qk_nope_head_dim=16,
        moe_topk=2,
        zero_expert_num=2,
        zero_expert_type="identity",
        hidden_act="silu",
        max_position_embeddings=512,
        initializer_range=0.02,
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
        self.ffn_hidden_size = ffn_hidden_size
        self.expert_ffn_hidden_size = expert_ffn_hidden_size
        self.num_layers = num_layers
        self.num_hidden_layers = num_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.n_routed_experts = n_routed_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.moe_topk = moe_topk
        self.zero_expert_num = zero_expert_num
        self.zero_expert_type = zero_expert_type
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.pad_token_id = pad_token_id
        self.scope = scope

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        input_mask = None
        if self.use_input_mask:
            input_mask = torch.tril(torch.ones_like(input_ids).to(torch_device))
        token_labels = ids_tensor([self.batch_size, self.seq_length], self.vocab_size) if self.use_labels else None
        config = self.get_config()
        return config, input_ids, input_mask, token_labels

    def get_config(self):
        return LongcatFlashConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.ffn_hidden_size,
            moe_intermediate_size=self.expert_ffn_hidden_size,
            num_hidden_layers=self.num_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            n_routed_experts=self.n_routed_experts,
            routed_scaling_factor=self.routed_scaling_factor,
            kv_lora_rank=self.kv_lora_rank,
            q_lora_rank=self.q_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            qk_nope_head_dim=self.qk_nope_head_dim,
            num_experts_per_tok=self.moe_topk,
            zero_expert_num=self.zero_expert_num,
            zero_expert_type=self.zero_expert_type,
            hidden_act=self.hidden_act,
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            pad_token_id=self.pad_token_id,
        )

    def create_and_check_model(self, config, input_ids, input_mask, token_labels):
        model = LongcatFlashModel(config=config)
        model.to(torch_device)
        model.eval()
        result = model(input_ids, attention_mask=input_mask)
        self.parent.assertEqual(result.last_hidden_state.shape, (self.batch_size, self.seq_length, self.hidden_size))

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, input_mask, _ = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids, "attention_mask": input_mask}


@require_torch
class LongcatFlashModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    all_model_classes = (LongcatFlashModel, LongcatFlashForCausalLM) if is_torch_available() else ()
    all_generative_model_classes = (LongcatFlashForCausalLM,) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": LongcatFlashModel, "text-generation": LongcatFlashForCausalLM}
        if is_torch_available()
        else {}
    )
    test_headmasking = False
    test_pruning = False
    fx_compatible = False

    def setUp(self):
        self.model_tester = LongcatFlashModelTester(self)
        self.config_tester = ConfigTester(self, config_class=LongcatFlashConfig, hidden_size=37)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    def test_attention_outputs(self):
        num_hidden_layers = self.model_tester.num_hidden_layers
        self.model_tester.num_hidden_layers = 2 * num_hidden_layers
        try:
            super().test_attention_outputs()
        finally:
            self.model_tester.num_hidden_layers = num_hidden_layers

    def test_past_key_values_format(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        batch_size, seq_length = inputs["input_ids"].shape
        key_shape = (batch_size, config.num_attention_heads, seq_length, config.qk_head_dim)
        value_shape = (batch_size, config.num_attention_heads, seq_length, config.v_head_dim)
        all_cache_shapes = [[key_shape, value_shape] for _ in range(2 * config.num_hidden_layers)]
        super().test_past_key_values_format(custom_all_cache_shapes=all_cache_shapes)

    def _check_past_key_values_for_generate(self, batch_size, decoder_past_key_values, cache_length, config):
        self.assertIsInstance(decoder_past_key_values, (tuple, Cache))
        key_shape = (batch_size, config.num_key_value_heads, cache_length, config.qk_head_dim)
        value_shape = (batch_size, config.num_key_value_heads, cache_length, config.v_head_dim)
        if isinstance(decoder_past_key_values, Cache):
            self.assertListEqual(
                [layer.keys.shape for layer in decoder_past_key_values.layers],
                [key_shape] * len(decoder_past_key_values.layers),
            )
            self.assertListEqual(
                [layer.values.shape for layer in decoder_past_key_values.layers],
                [value_shape] * len(decoder_past_key_values.layers),
            )
        else:
            for layer_past_key_values in decoder_past_key_values:
                self.assertEqual(layer_past_key_values[0].shape, key_shape)
                self.assertEqual(layer_past_key_values[1].shape, value_shape)

    def test_left_padding_with_explicit_positions(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = LongcatFlashForCausalLM(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:1].to(torch_device)
        padding = torch.full((1, 2), config.pad_token_id, dtype=input_ids.dtype, device=torch_device)
        padded_ids = torch.cat((padding, input_ids), dim=1)
        attention_mask = torch.cat((torch.zeros_like(padding), torch.ones_like(input_ids)), dim=1)
        position_ids = torch.cat(
            (torch.zeros_like(padding), torch.arange(input_ids.shape[1], device=torch_device)[None]), dim=1
        )

        with torch.no_grad():
            logits = model(input_ids, use_cache=False).logits
            padded_logits = model(
                padded_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False
            ).logits
        torch.testing.assert_close(padded_logits[:, -input_ids.shape[1] :], logits, rtol=1e-5, atol=1e-5)

    def test_cached_and_uncached_greedy_generation(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = LongcatFlashForCausalLM(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:1].to(torch_device)
        cached = model.generate(input_ids, max_new_tokens=30, min_new_tokens=30, do_sample=False, use_cache=True)
        uncached = model.generate(input_ids, max_new_tokens=30, min_new_tokens=30, do_sample=False, use_cache=False)
        self.assertEqual(cached.shape, (1, input_ids.shape[1] + 30))
        self.assertTrue(torch.equal(cached, uncached))

    def test_conversion_with_and_without_weights(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = LongcatFlashForCausalLM(config).to(torch_device).eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            source = Path(tmpdir) / "source"
            converted = Path(tmpdir) / "converted"
            config_only = Path(tmpdir) / "config_only"
            model.save_pretrained(source)
            with (source / "config.json").open() as f:
                config_dict = json.load(f)
            config_dict["auto_map"] = {"AutoConfig": "configuration_longcat_flash.LongcatFlashConfig"}
            config_dict.pop("num_key_value_heads")
            with (source / "config.json").open("w") as f:
                json.dump(config_dict, f)

            convert_longcat_flash_checkpoint(str(source), str(converted))
            loaded = AutoModelForCausalLM.from_pretrained(converted).to(torch_device).eval()
            self.assertEqual(loaded.config.num_key_value_heads, loaded.config.num_attention_heads)
            with torch.no_grad():
                expected = model(**inputs).logits
                actual = loaded(**inputs).logits
            torch.testing.assert_close(actual, expected)

            for weight_file in source.glob("*.safetensors"):
                weight_file.unlink()
            convert_longcat_flash_checkpoint(str(source), str(config_only))
            self.assertEqual([path.name for path in config_only.iterdir()], ["config.json"])
            self.assertIsInstance(AutoConfig.from_pretrained(config_only), LongcatFlashConfig)


@require_torch
class LongcatFlashIntegrationTest(unittest.TestCase):
    EXPECTED_LOGITS = None
    EXPECTED_GENERATION = None

    @slow
    @require_read_token
    @require_torch_large_accelerator
    def test_logits_and_greedy_generation(self):
        if self.EXPECTED_LOGITS is None or self.EXPECTED_GENERATION is None:
            self.skipTest("Reference values require a run with the released checkpoint")

        checkpoint = "meituan-longcat/LongCat-Flash-Chat"
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision="426032a12477", padding_side="left")
        model = LongcatFlashForCausalLM.from_pretrained(
            checkpoint,
            revision="426032a12477",
            dtype=torch.bfloat16,
            device_map="auto",
        ).eval()
        prompts = ["LongCat-Flash is a", "Mixture-of-experts models route tokens to"]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

        with torch.no_grad():
            logits = model(**inputs).logits
            generated = model.generate(**inputs, max_new_tokens=8, do_sample=False)

        expected_logits = torch.tensor(self.EXPECTED_LOGITS, dtype=logits.dtype, device=logits.device)
        torch.testing.assert_close(logits[0, -1, : expected_logits.numel()], expected_logits)
        self.assertEqual(generated[:, -8:].tolist(), self.EXPECTED_GENERATION)
