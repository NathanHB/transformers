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

from transformers import AutoConfig, LongcatFlashConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import LongcatFlashForCausalLM, LongcatFlashModel, StaticCache
    from transformers.models.longcat_flash.convert_longcat_flash import convert_longcat_flash_checkpoint


class LongcatFlashModelTester(CausalLMModelTester):
    config_class = LongcatFlashConfig
    if is_torch_available():
        base_model_class = LongcatFlashModel
        causal_lm_class = LongcatFlashForCausalLM

    def __init__(
        self,
        parent,
        batch_size=3,
        seq_length=7,
        vocab_size=99,
        hidden_size=32,
        intermediate_size=37,
        moe_intermediate_size=12,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        n_routed_experts=4,
        zero_expert_num=2,
        moe_topk=3,
    ):
        super().__init__(
            parent=parent,
            batch_size=batch_size,
            seq_length=seq_length,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            moe_intermediate_size=moe_intermediate_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            hidden_act="silu",
            attention_probs_dropout_prob=0.0,
        )
        self.n_routed_experts = n_routed_experts
        self.zero_expert_num = zero_expert_num
        self.zero_expert_type = "identity"
        self.num_experts_per_tok = moe_topk
        self.routed_scaling_factor = 6.0
        self.kv_lora_rank = 8
        self.q_lora_rank = 16
        self.qk_rope_head_dim = 16
        self.v_head_dim = 16
        self.qk_nope_head_dim = 16
        self.mla_scale_q_lora = True
        self.mla_scale_kv_lora = True
        self.norm_topk_prob = False
        self.router_bias = False


@require_torch
class LongcatFlashModelTest(CausalLMModelTest, unittest.TestCase):
    all_model_classes = (LongcatFlashModel, LongcatFlashForCausalLM) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": LongcatFlashModel, "text-generation": LongcatFlashForCausalLM}
        if is_torch_available()
        else {}
    )
    model_tester_class = LongcatFlashModelTester
    fx_compatible = False
    _torch_compile_train_cls = None

    def test_attention_outputs(self):
        # Each decoder block records two attention sublayers instead of one.
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        for model_class in self.all_model_classes:
            model = model_class(config)
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class), output_attentions=True)
            self.assertEqual(len(outputs.attentions), 2 * self.model_tester.num_hidden_layers)
            for attentions in outputs.attentions:
                self.assertEqual(
                    attentions.shape,
                    (
                        self.model_tester.batch_size,
                        self.model_tester.num_attention_heads,
                        self.model_tester.seq_length,
                        self.model_tester.seq_length,
                    ),
                )

    def test_past_key_values_format(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        batch_size, seq_length = inputs["input_ids"].shape
        key_shape = (batch_size, config.num_key_value_heads, seq_length, config.qk_head_dim)
        value_shape = (batch_size, config.num_key_value_heads, seq_length, config.v_head_dim)
        for model_class in self.all_generative_model_classes:
            model = model_class(config).to(torch_device).eval()
            past_key_values = model(**inputs, use_cache=True).past_key_values
            self.assertEqual(len(past_key_values), 2 * config.num_hidden_layers)
            for layer in past_key_values.layers:
                self.assertEqual(layer.keys.shape, key_shape)
                self.assertEqual(layer.values.shape, value_shape)

    def _check_past_key_values_for_generate(self, batch_size, decoder_past_key_values, cache_length, config):
        key_shape = (batch_size, config.num_key_value_heads, cache_length, config.qk_head_dim)
        value_shape = (batch_size, config.num_key_value_heads, cache_length, config.v_head_dim)
        if hasattr(decoder_past_key_values, "layers"):
            keys = [layer.keys for layer in decoder_past_key_values.layers]
            values = [layer.values for layer in decoder_past_key_values.layers]
        else:
            keys = [layer[0] for layer in decoder_past_key_values]
            values = [layer[1] for layer in decoder_past_key_values]
        self.assertEqual(len(keys), 2 * config.num_hidden_layers)
        self.assertListEqual([key.shape for key in keys], [key_shape] * len(keys))
        self.assertListEqual([value.shape for value in values], [value_shape] * len(values))

    def test_left_padding_and_cache(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = LongcatFlashForCausalLM(config).to(torch_device).eval()
        sequences = [
            torch.arange(3, 9, device=torch_device),
            torch.arange(10, 14, device=torch_device),
        ]
        input_ids = torch.zeros((2, 6), dtype=torch.long, device=torch_device)
        attention_mask = torch.zeros((2, 6), dtype=torch.long, device=torch_device)
        for i, sequence in enumerate(sequences):
            left_padding = input_ids.shape[1] - len(sequence)
            input_ids[i, left_padding:] = sequence
            attention_mask[i, left_padding:] = 1
        position_ids = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 0)

        with torch.no_grad():
            padded = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            ).logits
            for i, sequence in enumerate(sequences):
                left_padding = input_ids.shape[1] - len(sequence)
                reference = model(input_ids=sequence.unsqueeze(0), use_cache=False).logits[0]
                torch.testing.assert_close(padded[i, left_padding:], reference, rtol=1e-5, atol=1e-5)

            full = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids)
            self.assertEqual(len(full.past_key_values), 2 * config.num_hidden_layers)
            next_token = torch.tensor([[11], [12]], device=torch_device)
            next_attention_mask = torch.cat((attention_mask, torch.ones_like(next_token)), dim=-1)
            next_position_ids = position_ids[:, -1:] + 1
            cached = model(
                input_ids=next_token,
                attention_mask=next_attention_mask,
                position_ids=next_position_ids,
                past_key_values=full.past_key_values,
            ).logits
            uncached = model(
                input_ids=torch.cat((input_ids, next_token), dim=-1),
                attention_mask=next_attention_mask,
                position_ids=torch.cat((position_ids, next_position_ids), dim=-1),
                logits_to_keep=1,
                use_cache=False,
            ).logits
            torch.testing.assert_close(cached, uncached, rtol=1e-5, atol=1e-5)

            static_cache = StaticCache(config=config, max_cache_len=input_ids.shape[1] + 1)
            model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=static_cache,
            )
            static_cached = model(
                input_ids=next_token,
                attention_mask=next_attention_mask,
                position_ids=next_position_ids,
                past_key_values=static_cache,
            ).logits
            torch.testing.assert_close(static_cached, uncached, rtol=1e-5, atol=1e-5)

    def test_config_only_conversion(self):
        config = self.model_tester.get_config()
        released_config = config.to_dict()
        released_config.pop("model_type")
        released_config["num_layers"] = released_config.pop("num_hidden_layers")
        released_config["ffn_hidden_size"] = released_config.pop("intermediate_size")
        released_config["expert_ffn_hidden_size"] = released_config.pop("moe_intermediate_size")
        released_config["moe_topk"] = released_config.pop("num_experts_per_tok")
        released_config["auto_map"] = {"AutoConfig": "configuration_longcat_flash.LongcatFlashConfig"}
        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            with (Path(input_dir) / "config.json").open("w") as config_file:
                json.dump(released_config, config_file)
            convert_longcat_flash_checkpoint(input_dir, output_dir)
            self.assertEqual([path.name for path in Path(output_dir).iterdir()], ["config.json"])
            converted = AutoConfig.from_pretrained(output_dir)
            self.assertIsInstance(converted, LongcatFlashConfig)
            self.assertNotIn("auto_map", converted.to_dict())
            self.assertEqual(converted.num_hidden_layers, config.num_hidden_layers)

    @unittest.skip("SDPA cannot dispatch to Flash Attention with different key and value head dimensions")
    def test_sdpa_can_dispatch_on_flash(self):
        pass
