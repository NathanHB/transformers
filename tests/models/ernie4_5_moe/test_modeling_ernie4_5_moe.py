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
"""Testing suite for the PyTorch ERNIE 4.5 MoE model."""

import gc
import unittest

from transformers import AutoModelForCausalLM, Ernie4_5_MoEConfig, is_torch_available
from transformers.testing_utils import (
    backend_empty_cache,
    require_torch,
    require_torch_large_accelerator,
    slow,
    torch_device,
)

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import Ernie4_5_MoEForCausalLM, Ernie4_5_MoEModel


class Ernie4_5_MoEModelTester(CausalLMModelTester):
    config_class = Ernie4_5_MoEConfig
    if is_torch_available():
        base_model_class = Ernie4_5_MoEModel
        causal_lm_class = Ernie4_5_MoEForCausalLM

    def __init__(self, parent):
        super().__init__(parent=parent, hidden_act="silu", moe_intermediate_size=12)
        self.moe_num_experts = 4
        self.moe_num_shared_experts = 1
        self.moe_layer_start_index = 1
        self.moe_layer_interval = 1
        self.moe_k = 2
        self.moe_use_aux_free = True
        self.num_nextn_predict_layers = 0
        self.use_cache = True


@require_torch
class Ernie4_5_MoEModelTest(CausalLMModelTest, unittest.TestCase):
    all_model_classes = (Ernie4_5_MoEModel, Ernie4_5_MoEForCausalLM) if is_torch_available() else ()
    pipeline_model_mapping = (
        {
            "feature-extraction": Ernie4_5_MoEModel,
            "text-generation": Ernie4_5_MoEForCausalLM,
        }
        if is_torch_available()
        else {}
    )

    test_headmasking = False
    test_pruning = False
    test_all_params_have_gradient = False
    model_tester_class = Ernie4_5_MoEModelTester

    def test_left_padding_with_real_positions(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.hidden_dropout_prob = 0.0
        config.attention_probs_dropout_prob = 0.0
        config._attn_implementation = "eager"
        model = Ernie4_5_MoEForCausalLM(config).to(torch_device).eval()

        input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], device=torch_device)
        padded_input_ids = torch.tensor([[0, 0, 1, 2, 3, 4], [0, 5, 6, 7, 8, 0]], device=torch_device)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 0]], device=torch_device)
        position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)

        with torch.no_grad():
            unpadded_logits = model(input_ids).logits
            padded_logits = model(padded_input_ids, attention_mask=attention_mask, position_ids=position_ids).logits

        torch.testing.assert_close(padded_logits[0, 2:], unpadded_logits[0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(padded_logits[1, 1:5], unpadded_logits[1], rtol=1e-5, atol=1e-5)

    def test_position_ids_are_per_batch_row(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.hidden_dropout_prob = 0.0
        config.attention_probs_dropout_prob = 0.0
        config._attn_implementation = "eager"
        model = Ernie4_5_MoEForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], device=torch_device)
        position_ids = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], device=torch_device)

        with torch.no_grad():
            batched_logits = model(input_ids, position_ids=position_ids).logits
            row_logits = torch.cat(
                [
                    model(input_ids[index : index + 1], position_ids=position_ids[index : index + 1]).logits
                    for index in range(input_ids.shape[0])
                ]
            )

        torch.testing.assert_close(batched_logits, row_logits, rtol=1e-5, atol=1e-5)

    def test_router_logits(self):
        config, input_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = Ernie4_5_MoEForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            outputs = model(**input_dict, output_router_logits=True)
        self.assertEqual(len(outputs.router_logits), 1)
        self.assertEqual(
            outputs.router_logits[0].shape,
            (self.model_tester.batch_size * self.model_tester.seq_length, config.moe_num_experts),
        )
        self.assertEqual(outputs.router_logits[0].dtype, torch.float32)

    def test_mtp_training(self):
        config, input_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config.num_nextn_predict_layers = 1
        config.hidden_dropout_prob = 0.0
        config.attention_probs_dropout_prob = 0.0
        model = Ernie4_5_MoEForCausalLM(config).to(torch_device).train()
        labels = input_dict["input_ids"].clone()
        outputs = model(input_dict["input_ids"], labels=labels, use_cache=False)
        self.assertEqual(outputs.logits.shape[:2], labels[:, :-1].shape)
        self.assertTrue(torch.isfinite(outputs.loss))
        outputs.loss.backward()


@require_torch_large_accelerator
class Ernie4_5_MoEIntegrationTest(unittest.TestCase):
    @slow
    def test_matches_original_checkpoint(self):
        checkpoint = "baidu/ERNIE-4.5-21B-A3B-PT"
        revision = "25a6467243b7"
        input_ids = torch.tensor([[1, 306, 4658, 278], [1, 6593, 310, 2834]])

        original = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            revision=revision,
            trust_remote_code=True,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        ).eval()
        original_input_ids = input_ids.to(original.device)
        with torch.no_grad():
            expected_logits = original(original_input_ids, use_cache=False).logits.float().cpu()
            expected_cached = original.generate(
                original_input_ids[:1], max_new_tokens=4, do_sample=False, use_cache=True, eos_token_id=None
            ).cpu()
            expected_uncached = original.generate(
                original_input_ids[:1], max_new_tokens=4, do_sample=False, use_cache=False, eos_token_id=None
            ).cpu()
        del original
        gc.collect()
        backend_empty_cache(torch_device)

        model = Ernie4_5_MoEForCausalLM.from_pretrained(
            checkpoint,
            revision=revision,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        ).eval()
        model_input_ids = input_ids.to(model.device)
        attention_mask = torch.ones_like(model_input_ids)
        padded_input_ids = torch.nn.functional.pad(model_input_ids, (1, 0), value=0)
        padded_attention_mask = torch.nn.functional.pad(attention_mask, (1, 0), value=0)
        position_ids = (padded_attention_mask.cumsum(-1) - 1).clamp(min=0)
        with torch.no_grad():
            actual_logits = model(model_input_ids, use_cache=False).logits.float().cpu()
            padded_logits = (
                model(
                    padded_input_ids,
                    attention_mask=padded_attention_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
                .logits.float()
                .cpu()
            )
            actual_cached = model.generate(
                model_input_ids[:1], max_new_tokens=4, do_sample=False, use_cache=True, eos_token_id=None
            ).cpu()
            actual_uncached = model.generate(
                model_input_ids[:1], max_new_tokens=4, do_sample=False, use_cache=False, eos_token_id=None
            ).cpu()

        torch.testing.assert_close(actual_logits, expected_logits, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(padded_logits[:, 1:], expected_logits, rtol=1e-4, atol=1e-4)
        self.assertTrue(torch.equal(actual_cached, expected_cached))
        self.assertTrue(torch.equal(actual_uncached, expected_uncached))
