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
"""Testing suite for the PyTorch NanoChat model."""

import unittest
from contextlib import contextmanager
from unittest import mock

from transformers import is_torch_available
from transformers.testing_utils import require_torch

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch

    from transformers import NanoChatConfig, NanoChatForCausalLM, NanoChatModel, NanoChatPreTrainedModel
    from transformers.models.nanochat.modeling_nanochat import NanoChatAttention, NanoChatMLP


class NanoChatModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = NanoChatModel

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.hidden_act = "relu2"


@require_torch
class NanoChatModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = NanoChatModelTester

    # Need to use `0.8` instead of `0.9` for `test_cpu_offload` due to the causal mask buffer.
    model_split_percents = [0.5, 0.7, 0.8]

    _torch_compile_train_cls = NanoChatForCausalLM if is_torch_available() else None

    @contextmanager
    def _nonzero_residual_projections(self):
        original_init_weights = NanoChatPreTrainedModel._init_weights

        def init_weights(model, module):
            original_init_weights(model, module)
            if isinstance(module, NanoChatAttention):
                torch.nn.init.normal_(module.o_proj.weight, std=0.02)
            elif isinstance(module, NanoChatMLP):
                torch.nn.init.normal_(module.down_proj.weight, std=0.02)
            elif isinstance(module, NanoChatForCausalLM):
                torch.nn.init.normal_(module.lm_head.weight, std=0.02)

        # These tests compare hidden states/logits, which NanoChat's original zero-initialized residual
        # projections would otherwise make constant. Keep the assertions, but use informative random weights.
        with mock.patch.object(NanoChatPreTrainedModel, "_init_weights", new=init_weights):
            yield

    def test_generate_from_random_inputs_embeds(self):
        with self._nonzero_residual_projections():
            super().test_generate_from_random_inputs_embeds()

    def test_model_rope_scaling_from_config_0_linear(self):
        with self._nonzero_residual_projections():
            super().test_model_rope_scaling_from_config_0_linear()

    def test_model_rope_scaling_from_config_1_dynamic(self):
        with self._nonzero_residual_projections():
            super().test_model_rope_scaling_from_config_1_dynamic()

    def test_model_rope_scaling_from_config_2_yarn(self):
        with self._nonzero_residual_projections():
            super().test_model_rope_scaling_from_config_2_yarn()

    def _small_random_model(self):
        config = NanoChatConfig(
            vocab_size=97,
            hidden_size=32,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
        model = NanoChatForCausalLM(config).eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.normal_(mean=0.0, std=0.02)
        return model

    def test_nanochat_rms_norms_have_no_parameters(self):
        model = self._small_random_model()
        norm_modules = [module for name, module in model.named_modules() if name.endswith("norm")]
        self.assertEqual(len(norm_modules), 4 * model.config.num_hidden_layers + 2)
        for module in norm_modules:
            self.assertEqual(sum(parameter.numel() for parameter in module.parameters()), 0)

    def test_nanochat_logit_softcap(self):
        model = self._small_random_model()
        input_ids = torch.randint(0, model.config.vocab_size, (2, 5))
        with torch.no_grad():
            hidden_states = model.model(input_ids, use_cache=False).last_hidden_state
            expected_logits = model.lm_head(hidden_states).float()
            expected_logits = 15.0 * torch.tanh(expected_logits / 15.0)
            actual_logits = model(input_ids, use_cache=False).logits
        self.assertEqual(actual_logits.dtype, torch.float32)
        self.assertTrue(torch.equal(actual_logits, expected_logits))

    def test_nanochat_left_padding_matches_unpadded(self):
        model = self._small_random_model()
        short_ids = torch.tensor([[1, 2, 3, 4]])
        long_ids = torch.tensor([[7, 8, 9, 10, 11, 12]])
        padded_ids = torch.tensor([[0, 0, 1, 2, 3, 4], [7, 8, 9, 10, 11, 12]])
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])

        with torch.no_grad():
            padded_logits = model(padded_ids, attention_mask=attention_mask, use_cache=False).logits
            short_logits = model(short_ids, use_cache=False).logits
            long_logits = model(long_ids, use_cache=False).logits

        torch.testing.assert_close(padded_logits[0, 2:], short_logits[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(padded_logits[1], long_logits[0], atol=1e-5, rtol=1e-5)

    def test_nanochat_left_padded_generation_with_and_without_cache(self):
        model = self._small_random_model()
        input_ids = torch.tensor([[0, 0, 1, 2, 3, 4]])
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1]])
        generations = []
        for use_cache in (False, True):
            generated = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=5,
                do_sample=False,
                use_cache=use_cache,
            )
            generations.append(generated[:, -5:])
        self.assertTrue(torch.equal(generations[0], generations[1]))
