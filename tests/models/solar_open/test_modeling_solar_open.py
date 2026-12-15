# Copyright 2025 Upstage AI and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Solar Open model."""

import unittest

from transformers import AutoTokenizer, is_torch_available
from transformers.testing_utils import require_torch, require_torch_accelerator, slow

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import SolarOpenForCausalLM, SolarOpenModel


class SolarOpenModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = SolarOpenModel

    def __init__(
        self,
        parent,
        n_routed_experts=8,
        n_shared_experts=1,
        n_group=1,
        topk_group=1,
        num_experts_per_tok=8,
    ):
        super().__init__(parent=parent, num_experts_per_tok=num_experts_per_tok)
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.n_group = n_group
        self.topk_group = topk_group


@require_torch
class SolarOpenModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = SolarOpenModelTester
    # Dynamic control flow in the MoE prevents full-graph training compilation.
    _torch_compile_train_cls = None
    model_split_percents = [0.5, 0.85, 0.9]


@require_torch_accelerator
@slow
class SolarOpenIntegrationTest(unittest.TestCase):
    checkpoint = "upstage/Solar-Open-100B"
    EXPECTED_LOGITS = None
    EXPECTED_GENERATION = None

    def test_logits_and_greedy_generation(self):
        if self.EXPECTED_LOGITS is None or self.EXPECTED_GENERATION is None:
            self.skipTest("Reference values must be generated with the original implementation and released weights")

        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint)
        tokenizer.padding_side = "left"
        model = SolarOpenForCausalLM.from_pretrained(self.checkpoint, device_map="auto", dtype=torch.bfloat16)
        inputs = tokenizer(["Solar Open is", "Solar Open is a mixture-of-experts"], return_tensors="pt", padding=True)
        inputs = inputs.to(model.device)
        with torch.no_grad():
            logits = model(**inputs, use_cache=False).logits
        torch.testing.assert_close(logits[:, -1, :32].float().cpu(), self.EXPECTED_LOGITS, atol=1e-2, rtol=1e-2)

        generated = model.generate(**inputs, max_new_tokens=8, do_sample=False)
        continuation = generated[:, inputs.input_ids.shape[1] :].cpu().tolist()
        self.assertEqual(continuation, self.EXPECTED_GENERATION)
