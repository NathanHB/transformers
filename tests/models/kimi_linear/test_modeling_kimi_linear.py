# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

from transformers import KimiLinearConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_modeling_common import ids_tensor


if is_torch_available():
    import torch

    from transformers import DynamicCache, KimiLinearForCausalLM, KimiLinearModel
    from transformers.models.kimi_linear.modeling_kimi_linear import (
        chunk_kimi_delta_attention,
        recurrent_kimi_delta_attention,
    )


class KimiLinearModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = KimiLinearModel

    def __init__(self, parent):
        super().__init__(parent=parent)
        self.attention_probs_dropout_prob = 0.0
        self.hidden_act = "silu"
        self.layer_types = ["linear_attention", "full_attention"]
        self.linear_conv_kernel_dim = 4
        self.linear_head_dim = 8
        self.linear_num_heads = 4
        self.kv_lora_rank = 16
        self.qk_nope_head_dim = 8
        self.qk_rope_head_dim = 4
        self.v_head_dim = 8
        self.num_experts = 8
        self.num_experts_per_tok = 2
        self.n_shared_experts = 1
        self.n_group = 2
        self.topk_group = 1
        self.moe_intermediate_size = 16
        self.routed_scaling_factor = 2.446
        self.first_k_dense_replace = 1
        self.moe_layer_freq = 1
        self.norm_topk_prob = True
        self.moe_router_activation_func = "sigmoid"


@require_torch
class KimiLinearModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = KimiLinearModelTester

    def _get_conv_state_shape(self, batch_size: int, config):
        return (batch_size, config.linear_num_heads * config.linear_head_dim, config.linear_conv_kernel_dim)

    def _get_recurrent_state_shape(self, batch_size: int, config):
        return (batch_size, config.linear_num_heads, config.linear_head_dim, config.linear_head_dim)

    def _get_attention_shape(self, batch_size: int, seq_length: int | None, config):
        key_shape = (
            batch_size,
            config.num_attention_heads,
            seq_length,
            config.qk_nope_head_dim + config.qk_rope_head_dim,
        )
        value_shape = (batch_size, config.num_attention_heads, seq_length, config.v_head_dim)
        return key_shape, value_shape

    @unittest.skip("Kimi Linear's hybrid linear-attention cache is not compatible with quantized cache.")
    def test_generate_with_quant_cache(self):
        pass

    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True
        seq_len = self.model_tester.seq_length
        expected_attentions = sum(layer == "full_attention" for layer in config.layer_types)

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            self.assertEqual(len(outputs.attentions), expected_attentions)
            self.assertListEqual(
                list(outputs.attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len]
            )

    def test_released_config_fields_are_consumed(self):
        config = KimiLinearConfig(
            num_hidden_layers=3,
            linear_attn_config={
                "kda_layers": [1, 3],
                "full_attn_layers": [2],
                "head_dim": 8,
                "num_heads": 4,
                "short_conv_kernel_size": 4,
            },
            num_experts_per_token=4,
            num_expert_group=2,
            num_shared_experts=2,
            moe_renormalize=False,
            head_dim=12,
            q_lora_rank=None,
            mla_use_nope=True,
            num_nextn_predict_layers=0,
            rope_theta=10000.0,
            rope_scaling=None,
            use_grouped_topk=True,
        )
        self.assertEqual(config.layer_types, ["linear_attention", "full_attention", "linear_attention"])
        self.assertEqual(config.num_experts_per_tok, 4)
        self.assertEqual(config.n_group, 2)
        self.assertEqual(config.n_shared_experts, 2)
        self.assertFalse(config.norm_topk_prob)
        for unused_name in (
            "linear_attn_config",
            "num_experts_per_token",
            "num_expert_group",
            "num_shared_experts",
            "moe_renormalize",
            "head_dim",
            "q_lora_rank",
            "mla_use_nope",
            "num_nextn_predict_layers",
            "rope_theta",
            "rope_scaling",
            "use_grouped_topk",
        ):
            self.assertFalse(hasattr(config, unused_name))

    def test_left_padding_matches_unpadded(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = KimiLinearForCausalLM(config).to(torch_device).eval()
        sequences = [[3, 4, 5], [6, 7, 8, 9, 10, 11], [12, 13, 14, 15]]
        max_length = max(map(len, sequences))
        input_ids = torch.zeros(len(sequences), max_length, dtype=torch.long, device=torch_device)
        attention_mask = torch.zeros_like(input_ids)
        for i, sequence in enumerate(sequences):
            input_ids[i, -len(sequence) :] = torch.tensor(sequence, device=torch_device)
            attention_mask[i, -len(sequence) :] = 1

        with torch.no_grad():
            padded_logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            for i, sequence in enumerate(sequences):
                logits = model(input_ids=input_ids[i, -len(sequence) :].unsqueeze(0), use_cache=False).logits[0]
                torch.testing.assert_close(padded_logits[i, -len(sequence) :], logits, atol=2e-5, rtol=2e-5)

    def test_left_padding_does_not_change_linear_attention_states(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = KimiLinearForCausalLM(config).to(torch_device).eval()
        sequence = [3, 4, 5, 6, 7, 8]
        input_ids = torch.tensor(sequence, device=torch_device).unsqueeze(0)
        padded_ids = torch.cat([torch.zeros(1, 3, dtype=torch.long, device=torch_device), input_ids], dim=1)
        attention_mask = torch.cat(
            [torch.zeros(1, 3, dtype=torch.long, device=torch_device), torch.ones_like(input_ids)], dim=1
        )
        with torch.no_grad():
            reference = model(input_ids=input_ids, use_cache=True).past_key_values
            padded = model(input_ids=padded_ids, attention_mask=attention_mask, use_cache=True).past_key_values
        for layer_idx, layer_type in enumerate(config.layer_types):
            if layer_type != "linear_attention":
                continue
            reference_layer, padded_layer = reference.layers[layer_idx], padded.layers[layer_idx]
            for state_idx in range(config.number_of_conv_states):
                torch.testing.assert_close(
                    padded_layer.conv_states[state_idx], reference_layer.conv_states[state_idx], atol=1e-5, rtol=1e-5
                )
            torch.testing.assert_close(
                padded_layer.recurrent_states[0], reference_layer.recurrent_states[0], atol=1e-5, rtol=1e-5
            )

    def test_linear_attention_multi_token_cached_forward_matches_single_token(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = KimiLinearModel(config).to(torch_device).eval()
        prompt = ids_tensor((1, 8), config.vocab_size).to(torch_device)
        next_token = ids_tensor((1, 1), config.vocab_size).to(torch_device)
        distractors = ids_tensor((1, 7), config.vocab_size).to(torch_device)

        cache_single = DynamicCache(config=config)
        with torch.no_grad():
            model(input_ids=prompt, past_key_values=cache_single, use_cache=True)
            single = model(input_ids=next_token, past_key_values=cache_single, use_cache=True)
        cache_multi = DynamicCache(config=config)
        with torch.no_grad():
            model(input_ids=prompt, past_key_values=cache_multi, use_cache=True)
            multi = model(
                input_ids=torch.cat([next_token, distractors], dim=1),
                past_key_values=cache_multi,
                use_cache=True,
            )
        torch.testing.assert_close(multi.last_hidden_state[:, 0], single.last_hidden_state[:, 0], atol=1e-4, rtol=1e-4)

    def test_kda_chunked_matches_recurrent(self):
        torch.manual_seed(0)
        batch_size, sequence_length, num_heads, head_dim = 2, 13, 3, 8
        query = torch.randn(batch_size, sequence_length, num_heads, head_dim, device=torch_device)
        key = torch.randn_like(query)
        value = torch.randn_like(query)
        g = -torch.rand_like(query)
        beta = torch.rand(batch_size, sequence_length, num_heads, device=torch_device)
        initial_state = torch.randn(batch_size, num_heads, head_dim, head_dim, device=torch_device)
        chunk_output, chunk_state = chunk_kimi_delta_attention(
            query,
            key,
            value,
            g,
            beta,
            chunk_size=4,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        recurrent_output, recurrent_state = recurrent_kimi_delta_attention(
            query,
            key,
            value,
            g,
            beta,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(chunk_output, recurrent_output, atol=2e-4, rtol=2e-4)
        torch.testing.assert_close(chunk_state, recurrent_state, atol=2e-4, rtol=2e-4)


if __name__ == "__main__":
    unittest.main()
