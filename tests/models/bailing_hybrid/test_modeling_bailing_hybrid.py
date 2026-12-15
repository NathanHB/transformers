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

import itertools
import unittest
from unittest import mock

from transformers import AutoConfig, is_torch_available
from transformers.testing_utils import (
    is_flash_linear_attention_available,
    require_torch,
    slow,
    torch_device,
)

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
        super().__init__(parent=parent)
        self.attention_probs_dropout_prob = 0.0
        self.hidden_act = "silu"
        self.num_hidden_layers = 2
        self.layer_types = ["linear_attention", "full_attention"]
        self.mlp_layer_types = ["dense", "sparse"]
        self.num_mtp_layers = 0

        self.linear_conv_kernel_dim = 2
        self.linear_head_dim = 16
        self.linear_lower_bound = -5.0

        self.q_lora_rank = None
        self.kv_lora_rank = 16
        self.qk_nope_head_dim = 32
        self.qk_rope_head_dim = 16
        self.v_head_dim = 32
        self.rope_interleave = True

        self.num_local_experts = 4
        self.n_shared_experts = 1
        self.num_experts_per_tok = 2
        self.n_group = 1
        self.topk_group = 1
        self.moe_intermediate_size = 16
        self.shared_expert_intermediate_size = 16
        self.routed_scaling_factor = 2.5
        self.norm_topk_prob = True


@require_torch
class BailingHybridModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = BailingHybridModelTester
    model_tester: BailingHybridModelTester

    def _get_conv_state_shape(self, batch_size: int, config):
        return (
            batch_size,
            3 * config.num_attention_heads * config.linear_head_dim,
            config.linear_conv_kernel_dim,
        )

    def _get_recurrent_state_shape(self, batch_size: int, config):
        return (batch_size, config.num_attention_heads, config.linear_head_dim, config.linear_head_dim)

    @unittest.skipIf(
        is_flash_linear_attention_available(),
        "FLA disables dynamo around its recurrent KDA kernel, so this cannot be traced as a full graph.",
    )
    def test_generate_compile_model_forward_fullgraph(self):
        super().test_generate_compile_model_forward_fullgraph()

    @unittest.skip("The hybrid cache format cannot be instantiated from dp/ddp data.")
    def test_multi_gpu_data_parallel_forward(self):
        pass

    def test_recurrent_layers_mask_padding_on_continued_forward(self):
        with mock.patch("transformers.utils.import_utils.is_torchdynamo_compiling", return_value=True):
            super().test_recurrent_layers_mask_padding_on_continued_forward()

    def test_attention_outputs(self):
        """Only full-attention layers return attention maps in the hybrid stack."""
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.return_dict = True
        config._attn_implementation = "eager"
        seq_len = self.model_tester.seq_length
        expected_num_attentions = sum(layer == "full_attention" for layer in config.layer_types)

        for model_class in self.all_model_classes:
            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = False
            model = model_class._from_config(config, attn_implementation="eager")
            config = model.config
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            self.assertEqual(len(outputs.attentions), expected_num_attentions)

            del inputs_dict["output_attentions"]
            config.output_attentions = True
            model = model_class(config)
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            attentions = outputs.attentions
            self.assertEqual(len(attentions), expected_num_attentions)
            self.assertListEqual(list(attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len])
            out_len = len(outputs)

            inputs_dict["output_attentions"] = True
            inputs_dict["output_hidden_states"] = True
            model = model_class(config)
            model.to(torch_device)
            model.eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class))
            self.assertEqual(out_len + 1, len(outputs))
            self.assertEqual(len(outputs.attentions), expected_num_attentions)
            self.assertListEqual(
                list(outputs.attentions[0].shape[-3:]), [config.num_attention_heads, seq_len, seq_len]
            )

    def test_linear_attention_multi_token_cached_forward_matches_single_token(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = BailingHybridModel._from_config(config, attn_implementation="eager")
        model.to(torch_device)
        model.eval()

        prompt = ids_tensor((1, 8), config.vocab_size).to(torch_device)
        next_token = ids_tensor((1, 1), config.vocab_size).to(torch_device)
        cache_single = DynamicCache(config=config)
        with torch.no_grad():
            model(input_ids=prompt, past_key_values=cache_single, use_cache=True)
            single_out = model(input_ids=next_token, past_key_values=cache_single, use_cache=True)
        ref_first = single_out.last_hidden_state[:, 0, :]

        distractors = ids_tensor((1, 7), config.vocab_size).to(torch_device)
        cache_multi = DynamicCache(config=config)
        with torch.no_grad():
            model(input_ids=prompt, past_key_values=cache_multi, use_cache=True)
            multi_out = model(
                input_ids=torch.cat([next_token, distractors], dim=1), past_key_values=cache_multi, use_cache=True
            )
        under_test_first = multi_out.last_hidden_state[:, 0, :]
        torch.testing.assert_close(under_test_first, ref_first, rtol=1e-4, atol=1e-4)

    def test_left_padding_uses_recurrent_mask_and_unshifted_position_ids(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = BailingHybridForCausalLM(config).to(torch_device).eval()
        short = torch.tensor([[3, 4, 5, 6]], device=torch_device)
        long = torch.tensor([[7, 8, 9, 10, 11, 12]], device=torch_device)
        padded = torch.nn.functional.pad(short, (2, 0), value=config.pad_token_id)
        input_ids = torch.cat([padded, long], dim=0)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], device=torch_device)

        with torch.no_grad():
            padded_logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            # Explicit offsets isolate padding behavior from the intended default position-id shift.
            short_logits = model(
                input_ids=short,
                position_ids=torch.arange(2, 6, device=torch_device).unsqueeze(0),
                use_cache=False,
            ).logits
            long_logits = model(input_ids=long, use_cache=False).logits

        torch.testing.assert_close(padded_logits[0, 2:], short_logits[0], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(padded_logits[1], long_logits[0], rtol=1e-4, atol=1e-5)

        linear_mask = torch.ones_like(attention_mask)
        linear_mask[0, :2] = 0
        recurrent_input = torch.randn(2, 6, config.hidden_size, device=torch_device)
        masked = model.model.layers[0].self_attn
        with mock.patch(
            "transformers.models.bailing_hybrid.modeling_bailing_hybrid.apply_mask_to_padding_states",
            wraps=lambda hidden_states, mask: hidden_states * mask.unsqueeze(-1),
        ) as mask_mock:
            masked(recurrent_input, attention_mask=linear_mask)
        mask_mock.assert_called_once()

    def test_mtp_layer_runs_with_labels(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.num_mtp_layers = 1
        config.mtp_loss_scaling_factor = 0.1
        model = BailingHybridForCausalLM(config).to(torch_device).eval()
        labels = inputs["input_ids"].clone()
        with torch.no_grad():
            outputs = model(**inputs, labels=labels, use_cache=False, output_hidden_states=True)
        self.assertEqual(len(outputs.hidden_states), config.num_hidden_layers + config.num_mtp_layers + 1)
        self.assertEqual(len(outputs.mtp_logits), 1)
        self.assertEqual(len(outputs.mtp_loss), 1)
        self.assertEqual(outputs.mtp_logits[0].shape, outputs.logits.shape)
        self.assertEqual(len(model.model.layers), config.num_hidden_layers + 1)

    @unittest.skip("KDA chunking is exercised by test_kda_chunked_matches_recurrent.")
    def test_gdn_chunked_matches_recurrent(self):
        pass

    @unittest.skip("Bailing uses KDA rather than GDN.")
    def test_padding_free_matches_padded_fast_path_regression(self):
        pass

    @require_torch
    def test_kda_chunked_matches_recurrent(self):
        torch.manual_seed(0)
        batch_size, num_heads, head_dim = 2, 3, 8
        for seq_length, with_initial_state in itertools.product([3, 12, 13], [False, True]):
            query = torch.randn(batch_size, seq_length, num_heads, head_dim, device=torch_device)
            key = torch.randn(batch_size, seq_length, num_heads, head_dim, device=torch_device)
            value = torch.randn(batch_size, seq_length, num_heads, head_dim, device=torch_device)
            g = -torch.rand(batch_size, seq_length, num_heads, head_dim, device=torch_device)
            beta = torch.rand(batch_size, seq_length, num_heads, device=torch_device)
            initial_state = (
                torch.randn(batch_size, num_heads, head_dim, head_dim, device=torch_device)
                if with_initial_state
                else None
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


@slow
@require_torch
class BailingHybridIntegrationTest(unittest.TestCase):
    def test_released_config_parameter_count(self):
        config = AutoConfig.from_pretrained("inclusionAI/Ling-3.0-flash", revision="fcc60a52b34c")
        with torch.device("meta"):
            model = BailingHybridForCausalLM(config)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 127486384608)
