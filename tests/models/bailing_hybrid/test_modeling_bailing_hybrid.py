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
"""Testing suite for the PyTorch Bailing Hybrid model."""

import tempfile
import unittest

from parameterized import parameterized

from transformers import BailingHybridConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester
from ...test_modeling_common import ids_tensor


if is_torch_available():
    import torch

    from transformers import BailingHybridForCausalLM, BailingHybridModel, DynamicCache
    from transformers.models.bailing_hybrid.modeling_bailing_hybrid import (
        chunk_kimi_delta_attention,
        recurrent_kimi_delta_attention,
    )


class BailingHybridModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = BailingHybridModel

    def __init__(self, parent):
        super().__init__(
            parent=parent,
            vocab_size=99,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            hidden_act="silu",
            max_position_embeddings=128,
            n_routed_experts=8,
            n_shared_experts=1,
            num_experts_per_tok=2,
            n_group=2,
            topk_group=1,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=16,
            first_k_dense_replace=1,
            kv_lora_rank=16,
            q_lora_rank=None,
            qk_rope_head_dim=4,
            qk_nope_head_dim=16,
            v_head_dim=16,
            linear_head_dim=8,
            linear_conv_kernel_dim=4,
            linear_lower_bound=-5.0,
            num_mtp_layers=0,
            layer_types=["linear_attention", "full_attention"],
            attention_probs_dropout_prob=0.0,
        )


@require_torch
class BailingHybridModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = BailingHybridModelTester
    test_all_params_have_gradient = False
    test_torch_exportable = False

    def _get_conv_state_shape(self, batch_size: int, config):
        return (
            batch_size,
            3 * config.linear_num_heads * config.linear_head_dim,
            config.linear_conv_kernel_dim,
        )

    def _get_recurrent_state_shape(self, batch_size: int, config):
        return (batch_size, config.linear_num_heads, config.linear_head_dim, config.linear_head_dim)

    def test_attention_outputs(self):
        """Bailing Hybrid alternates between full attention and Kimi delta attention."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True
        config._attn_implementation = "eager"
        seq_len = self.model_tester.seq_length

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            model = model_class._from_config(config, attn_implementation="eager").to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            attentions = outputs.attentions
            self.assertEqual(len(attentions), sum(layer == "full_attention" for layer in config.layer_types))
            self.assertListEqual(list(attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len])

    def test_linear_attention_multi_token_cached_forward_matches_single_token(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        model = BailingHybridModel._from_config(config).to(torch_device).eval()
        prompt = ids_tensor((1, 6), config.vocab_size).to(torch_device)
        next_token = ids_tensor((1, 1), config.vocab_size).to(torch_device)

        cache_single = DynamicCache(config=config)
        with torch.no_grad():
            model(input_ids=prompt, past_key_values=cache_single, use_cache=True)
            single_out = model(input_ids=next_token, past_key_values=cache_single, use_cache=True)

        distractors = ids_tensor((1, 5), config.vocab_size).to(torch_device)
        cache_multi = DynamicCache(config=config)
        with torch.no_grad():
            model(input_ids=prompt, past_key_values=cache_multi, use_cache=True)
            multi_out = model(
                input_ids=torch.cat([next_token, distractors], dim=1),
                past_key_values=cache_multi,
                use_cache=True,
            )
        torch.testing.assert_close(multi_out.last_hidden_state[:, 0], single_out.last_hidden_state[:, 0])

    @parameterized.expand([(3, False), (12, True), (13, True)])
    def test_kda_chunked_matches_recurrent(self, seq_length, with_initial_state):
        torch.manual_seed(0)
        batch_size, num_heads, head_dim = 2, 3, 8
        query = torch.randn(batch_size, seq_length, num_heads, head_dim, device=torch_device)
        key = torch.randn(batch_size, seq_length, num_heads, head_dim, device=torch_device)
        value = torch.randn(batch_size, seq_length, num_heads, head_dim, device=torch_device)
        g = -torch.rand(batch_size, seq_length, num_heads, head_dim, device=torch_device)
        beta = torch.rand(batch_size, seq_length, num_heads, device=torch_device)
        initial_state = (
            torch.randn(batch_size, num_heads, head_dim, head_dim, device=torch_device) if with_initial_state else None
        )

        chunk_out, chunk_state = chunk_kimi_delta_attention(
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
        recurrent_out, recurrent_state = recurrent_kimi_delta_attention(
            query,
            key,
            value,
            g,
            beta,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        torch.testing.assert_close(chunk_out, recurrent_out, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(chunk_state, recurrent_state, rtol=1e-4, atol=1e-5)

    def test_left_padding_matches_unpadded(self):
        config = self.model_tester.get_config()
        model = BailingHybridForCausalLM(config).to(torch_device).eval()
        sequences = [
            torch.tensor([2, 5, 7, 11, 13], device=torch_device),
            torch.tensor([23, 29, 31], device=torch_device),
        ]
        input_ids = torch.stack(
            [
                torch.cat([torch.zeros(5 - len(sequence), dtype=torch.long, device=torch_device), sequence])
                for sequence in sequences
            ]
        ).to(torch_device)
        attention_mask = input_ids.ne(0).long()
        position_ids = (attention_mask.cumsum(-1) - 1).masked_fill(attention_mask == 0, 0)
        with torch.no_grad():
            padded = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            ).logits
            for row, sequence in enumerate(sequences):
                expected = model(input_ids=sequence.unsqueeze(0), use_cache=False).logits
                actual = padded[row : row + 1, attention_mask[row].bool()]
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_mtp_outputs_and_main_logits(self):
        config = self.model_tester.get_config()
        config.num_mtp_layers = 1
        model = BailingHybridForCausalLM(config).to(torch_device).eval()
        input_ids = ids_tensor((2, 7), config.vocab_size).to(torch_device)
        with torch.no_grad():
            main = model(input_ids=input_ids, use_cache=False)
            with_mtp = model(input_ids=input_ids, labels=input_ids, use_cache=False)
        torch.testing.assert_close(main.logits, with_mtp.logits)
        self.assertEqual(len(with_mtp.mtp_logits), 1)
        self.assertEqual(with_mtp.mtp_logits[0].shape, main.logits.shape)
        self.assertEqual(len(with_mtp.mtp_loss), 1)
        self.assertEqual(with_mtp.mtp_loss[0].ndim, 0)

    def test_released_config_names_are_not_retained(self):
        config = BailingHybridConfig(
            architectures=["BailingMoeV3ForCausalLM"],
            vocab_size=99,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_experts=8,
            num_shared_experts=1,
            moe_shared_expert_intermediate_size=12,
            use_qkv_bias=False,
            layer_group_size=2,
            head_dim=8,
            short_conv_kernel_size=4,
            kda_lower_bound=-5.0,
            num_nextn_predict_layers=1,
            rope_theta=10000,
            rotary_dim=4,
            partial_rotary_factor=0.5,
        )
        self.assertEqual(config.n_routed_experts, 8)
        self.assertEqual(config.linear_head_dim, 8)
        self.assertEqual(config.num_mtp_layers, 1)
        serialized = config.to_dict()
        for old_name in (
            "num_experts",
            "num_shared_experts",
            "moe_shared_expert_intermediate_size",
            "use_qkv_bias",
            "layer_group_size",
            "short_conv_kernel_size",
            "kda_lower_bound",
            "num_nextn_predict_layers",
            "rotary_dim",
            "partial_rotary_factor",
        ):
            self.assertNotIn(old_name, serialized)

        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            reloaded = BailingHybridConfig.from_pretrained(tmpdir)
        self.assertEqual(reloaded.linear_head_dim, 8)
        self.assertEqual(reloaded.head_dim, reloaded.qk_rope_head_dim)


@unittest.skip("No trained checkpoint is used in the model addition test suite")
class BailingHybridIntegrationTest(unittest.TestCase):
    pass
