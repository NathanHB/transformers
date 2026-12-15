# Copyright 2026 Moonshot AI and the HuggingFace Inc. team. All rights reserved.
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

import unittest

from transformers import is_torch_available
from transformers.testing_utils import (
    require_flash_linear_attention,
    require_torch,
    require_torch_multi_accelerator,
    slow,
    torch_device,
)


if is_torch_available():
    import torch

    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DynamicCache,
        KimiLinearConfig,
        KimiLinearForCausalLM,
        KimiLinearModel,
    )
    from transformers.conversion_mapping import get_model_conversion_mapping
    from transformers.initialization import no_init_weights
    from transformers.models.kimi_linear.modeling_kimi_linear import (
        chunk_kimi_delta_attention,
        recurrent_kimi_delta_attention,
    )

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_modeling_common import ids_tensor


class KimiLinearModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = KimiLinearModel

    def __init__(self, parent):
        super().__init__(parent=parent, batch_size=4)
        self.hidden_act = "silu"
        self.attention_probs_dropout_prob = 0.0
        self.layer_types = ["linear_attention", "full_attention"]
        self.linear_conv_kernel_dim = 4
        self.linear_head_dim = 8
        self.linear_num_heads = 2
        self.kv_lora_rank = 16
        self.q_lora_rank = None
        self.qk_nope_head_dim = 8
        self.qk_rope_head_dim = 8
        self.v_head_dim = 16
        self.num_experts = 4
        self.num_experts_per_tok = 2
        self.n_shared_experts = 1
        self.moe_intermediate_size = 8
        self.norm_topk_prob = True
        self.routed_scaling_factor = 2.446
        self.first_k_dense_replace = 1
        self.moe_layer_freq = 1
        self.n_group = 1
        self.topk_group = 1
        self.rms_norm_eps = 1e-5


@require_torch
class KimiLinearModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = KimiLinearModelTester

    def _get_conv_state_shape(self, batch_size: int, config):
        intermediate_size = 3 * config.linear_num_heads * config.linear_head_dim
        return (batch_size, intermediate_size, config.linear_conv_kernel_dim)

    def _get_recurrent_state_shape(self, batch_size: int, config):
        return (batch_size, config.linear_num_heads, config.linear_head_dim, config.linear_head_dim)

    def _get_attention_shape(self, batch_size: int, seq_length: int | None, config):
        if seq_length is not None and getattr(config, "kv_lora_rank", None) is not None:
            key_shape = (
                batch_size,
                config.num_attention_heads,
                seq_length,
                config.qk_nope_head_dim + config.qk_rope_head_dim,
            )
            value_shape = (batch_size, config.num_attention_heads, seq_length, config.v_head_dim)
            return key_shape, value_shape
        return super()._get_attention_shape(batch_size, seq_length, config)

    @unittest.skip("Hybrid linear-attention caches are not compatible with quantized KV caches.")
    def test_generate_with_quant_cache(self):
        pass

    @unittest.skip("Kimi MLA does not apply rotary position embeddings.")
    def test_model_rope_scaling_from_config(self, scaling_type):
        pass

    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True
        seq_len = self.model_tester.seq_length
        num_full_attention_layers = config.layer_types.count("full_attention")

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            model = model_class._from_config(config, attn_implementation="eager")
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            self.assertEqual(len(outputs.attentions), num_full_attention_layers)
            self.assertListEqual(
                list(outputs.attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len]
            )

    def test_linear_attention_multi_token_cached_forward_matches_single_token(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = KimiLinearModel._from_config(config).to(torch_device).eval()
        prompt = ids_tensor((1, 8), config.vocab_size).to(torch_device)
        next_token = ids_tensor((1, 1), config.vocab_size).to(torch_device)

        cache_single = DynamicCache(config=config)
        with torch.no_grad():
            model(input_ids=prompt, past_key_values=cache_single, use_cache=True)
            single_out = model(input_ids=next_token, past_key_values=cache_single, use_cache=True)

        distractors = ids_tensor((1, 7), config.vocab_size).to(torch_device)
        cache_multi = DynamicCache(config=config)
        with torch.no_grad():
            model(input_ids=prompt, past_key_values=cache_multi, use_cache=True)
            multi_out = model(
                input_ids=torch.cat([next_token, distractors], dim=1),
                past_key_values=cache_multi,
                use_cache=True,
            )
        torch.testing.assert_close(multi_out.last_hidden_state[:, 0], single_out.last_hidden_state[:, 0])

    def test_left_padding_matches_unpadded_with_and_without_cache(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = KimiLinearForCausalLM._from_config(config).to(torch_device).eval()
        unpadded_ids = torch.tensor([[3, 5, 7, 11], [23, 29, 31, 37]], device=torch_device)
        padded_ids = torch.tensor([[0, 0, 0, 3, 5, 7, 11], [23, 29, 31, 37, 41, 43, 47]], device=torch_device)
        padded_mask = padded_ids.ne(0).long()

        with torch.no_grad():
            expected = model(input_ids=unpadded_ids, use_cache=False).logits
            padded = model(input_ids=padded_ids, attention_mask=padded_mask, use_cache=False).logits
        torch.testing.assert_close(padded[0, 3:], expected[0], atol=3e-5, rtol=3e-5)

        with torch.no_grad():
            expected_cache = model(input_ids=unpadded_ids, use_cache=True)
            padded_cache = model(input_ids=padded_ids, attention_mask=padded_mask, use_cache=True)
            next_token = padded_cache.logits[:, -1].argmax(-1, keepdim=True)
            expected_next = model(
                input_ids=expected_cache.logits[:, -1].argmax(-1, keepdim=True),
                past_key_values=expected_cache.past_key_values,
                use_cache=True,
            ).logits
            padded_next = model(
                input_ids=next_token,
                attention_mask=torch.cat([padded_mask, torch.ones_like(next_token)], dim=-1),
                past_key_values=padded_cache.past_key_values,
                use_cache=True,
            ).logits
        torch.testing.assert_close(padded_next[0], expected_next[0], atol=3e-5, rtol=3e-5)

    def test_kda_chunked_matches_recurrent(self):
        torch.manual_seed(0)
        batch_size, sequence_length, num_heads, head_dim = 2, 70, 2, 8
        query = torch.randn(batch_size, sequence_length, num_heads, head_dim, device=torch_device)
        key = torch.randn(batch_size, sequence_length, num_heads, head_dim, device=torch_device)
        value = torch.randn(batch_size, sequence_length, num_heads, head_dim, device=torch_device)
        g = -torch.rand(batch_size, sequence_length, num_heads, head_dim, device=torch_device)
        beta = torch.rand(batch_size, sequence_length, num_heads, device=torch_device)
        initial_state = torch.randn(batch_size, num_heads, head_dim, head_dim, device=torch_device)

        chunk_out, chunk_state = chunk_kimi_delta_attention(
            query, key, value, g, beta, initial_state=initial_state, output_final_state=True
        )
        recurrent_out, recurrent_state = recurrent_kimi_delta_attention(
            query, key, value, g, beta, initial_state=initial_state, output_final_state=True
        )
        torch.testing.assert_close(chunk_out, recurrent_out, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(chunk_state, recurrent_state, atol=2e-4, rtol=2e-4)

    def test_router_logits_without_aux_loss(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = KimiLinearForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model(**inputs, output_router_logits=True)
        self.assertEqual(len(outputs.router_logits), 1)
        self.assertEqual(outputs.router_logits[0].shape[-1], config.num_experts)
        self.assertIsNone(outputs.aux_loss)

    def test_conversion_mapping_registered(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = KimiLinearForCausalLM(config)
        mappings = get_model_conversion_mapping(model)
        self.assertTrue(
            any(
                "self_attn.q_conv1d.weight" in mapping.source_patterns
                and "self_attn.conv1d.weight" in mapping.target_patterns
                for mapping in mappings
            )
        )
        self.assertTrue(
            any(
                ".block_sparse_moe.experts.*.w1.weight" in mapping.source_patterns
                and ".mlp.experts.gate_up_proj" in mapping.target_patterns
                for mapping in mappings
            )
        )

    def test_released_config_names_are_normalized(self):
        config = KimiLinearConfig(
            num_hidden_layers=2,
            num_experts_per_token=3,
            num_shared_experts=2,
            num_expert_group=2,
            linear_attn_config={
                "head_dim": 8,
                "num_heads": 2,
                "short_conv_kernel_size": 4,
                "kda_layers": [1],
                "full_attn_layers": [2],
            },
        )
        self.assertEqual(config.num_experts_per_tok, 3)
        self.assertEqual(config.n_shared_experts, 2)
        self.assertTrue(config.norm_topk_prob)
        self.assertEqual(config.n_group, 2)
        self.assertEqual(config.layer_types, ["linear_attention", "full_attention"])
        serialized = config.to_dict()
        for unused_name in ("linear_attn_config", "num_experts_per_token", "num_shared_experts"):
            self.assertNotIn(unused_name, serialized)
        self.assertNotIn("head_dim", serialized)

    def test_released_parameter_count(self):
        with no_init_weights(), torch.device("meta"):
            model = KimiLinearForCausalLM(KimiLinearConfig())
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 49_122_681_728)


@slow
@require_flash_linear_attention
@require_torch_multi_accelerator
class KimiLinearIntegrationTest(unittest.TestCase):
    def test_matches_remote_code_with_left_padding(self):
        checkpoint = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        inputs = tokenizer(
            ["Kimi Linear is a hybrid architecture.", "Linear attention reduces cache memory use."],
            return_tensors="pt",
            padding=True,
        )
        reference = AutoModelForCausalLM.from_pretrained(
            checkpoint, trust_remote_code=True, dtype=torch.float32, device_map="auto"
        ).eval()
        reference.config._attn_implementation = "eager"
        model = KimiLinearForCausalLM.from_pretrained(
            checkpoint, dtype=torch.float32, device_map="auto", attn_implementation="eager"
        ).eval()
        inputs = inputs.to(reference.device)

        with torch.no_grad():
            expected_logits = reference(**inputs, use_cache=False).logits
            actual_logits = model(**inputs, use_cache=False).logits
            expected_generation = reference.generate(**inputs, max_new_tokens=4, do_sample=False)
            actual_generation = model.generate(**inputs, max_new_tokens=4, do_sample=False)

        torch.testing.assert_close(actual_logits, expected_logits, atol=3e-4, rtol=3e-4)
        self.assertTrue(torch.equal(actual_generation, expected_generation))
