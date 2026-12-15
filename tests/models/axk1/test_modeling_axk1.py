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
"""Testing suite for the PyTorch A.X-K1 model."""

import tempfile
import unittest

from transformers import AutoConfig, is_torch_available
from transformers.testing_utils import require_torch, slow

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch
    from safetensors.torch import save_file

    from transformers import AXK1ForCausalLM, AXK1Model


class AXK1ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = AXK1Model

    def __init__(self, parent):
        super().__init__(
            parent,
            vocab_size=99,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=2,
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
            moe_layer_freq=1,
            hidden_act="silu",
            attention_probs_dropout_prob=0.0,
            rope_parameters={"rope_type": "default", "rope_theta": 10000},
        )


@require_torch
class AXK1ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = AXK1ModelTester
    # Dense layers carry the released post-MLP norm weight but do not apply it.
    test_all_params_have_gradient = False

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        expected_common_shape = (batch_size, config.num_key_value_heads, seq_length)
        expected_key_shape = expected_common_shape + (config.qk_head_dim,)
        expected_value_shape = expected_common_shape + (config.v_head_dim,)
        for layer in past_key_values.layers:
            self.assertEqual(layer.keys.shape, expected_key_shape)
            self.assertEqual(layer.values.shape, expected_value_shape)

    def test_post_mlp_norm_is_only_applied_to_moe_layers(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = AXK1ForCausalLM(config).eval()
        calls = [0, 0]
        hooks = []

        def record_call(layer_idx):
            def hook(*args):
                calls[layer_idx] += 1

            return hook

        for layer_idx, layer in enumerate(model.model.layers):
            hooks.append(layer.post_mlp_layernorm.register_forward_hook(record_call(layer_idx)))
        with torch.no_grad():
            model(**inputs_dict)
        for hook in hooks:
            hook.remove()
        self.assertEqual(calls, [0, 1])

    def test_left_padding_and_cache_generation(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = AXK1ForCausalLM(config).eval()
        input_ids = torch.tensor([[0, 0, 3, 5, 7, 11], [19, 23, 29, 31, 37, 41]])
        attention_mask = input_ids.ne(0).long()
        with torch.no_grad():
            padded_logits = model(input_ids, attention_mask=attention_mask, use_cache=False).logits
            unpadded_logits = model(input_ids[0, 2:].unsqueeze(0), use_cache=False).logits
            cached = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=30,
                do_sample=False,
                use_cache=True,
            )
            uncached = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=30,
                do_sample=False,
                use_cache=False,
            )
        torch.testing.assert_close(padded_logits[0, 2:], unpadded_logits[0], rtol=1e-5, atol=1e-5)
        self.assertTrue(torch.equal(cached, uncached))

    def test_released_checkpoint_conversion(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        torch.manual_seed(0)
        expected_model = AXK1ForCausalLM(config).eval()
        source_state_dict = {}
        for key, value in expected_model.state_dict().items():
            if key.endswith(".mlp.experts.gate_up_proj"):
                prefix = key[: -len("gate_up_proj")]
                for expert_idx, expert_weight in enumerate(value):
                    gate, up = expert_weight.chunk(2, dim=0)
                    source_state_dict[f"{prefix}{expert_idx}.gate_proj.weight"] = gate.contiguous()
                    source_state_dict[f"{prefix}{expert_idx}.up_proj.weight"] = up.contiguous()
            elif key.endswith(".mlp.experts.down_proj"):
                prefix = key[: -len("down_proj")]
                for expert_idx, expert_weight in enumerate(value):
                    source_state_dict[f"{prefix}{expert_idx}.down_proj.weight"] = expert_weight.contiguous()
            else:
                source_state_dict[key] = value

        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            save_file(source_state_dict, f"{tmpdir}/model.safetensors")
            actual_model = AXK1ForCausalLM.from_pretrained(tmpdir, attn_implementation="eager").eval()

        self.assertEqual(set(actual_model.state_dict()), set(expected_model.state_dict()))
        for key, expected_weight in expected_model.state_dict().items():
            self.assertTrue(torch.equal(actual_model.state_dict()[key], expected_weight), key)
        with torch.no_grad():
            actual = actual_model(**inputs_dict).logits
            expected = expected_model(**inputs_dict).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@require_torch
class AXK1IntegrationTest(unittest.TestCase):
    @slow
    def test_released_config(self):
        config = AutoConfig.from_pretrained("skt/A.X-K1", revision="5c7dc16b2165")
        self.assertEqual(config.model_type, "axk1")
        self.assertEqual(config.architectures, ["AXK1ForCausalLM"])
        self.assertEqual(config.n_routed_experts, 192)
        self.assertEqual(config.rope_parameters["rope_type"], "yarn")
