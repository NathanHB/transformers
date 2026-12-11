# Copyright 2025 A.X K1 team and the HuggingFace Inc. team. All rights reserved.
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

import json
import tempfile
import unittest
from pathlib import Path

from parameterized import parameterized

from transformers import AutoModelForCausalLM, Cache, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch
    from safetensors.torch import save_file

    from transformers import AXK1Model


class AXK1ModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = AXK1Model

    def __init__(self, parent):
        super().__init__(
            parent=parent,
            hidden_act="silu",
            intermediate_size=48,
            n_routed_experts=8,
            n_shared_experts=1,
            routed_scaling_factor=2.5,
            kv_lora_rank=16,
            q_lora_rank=16,
            qk_rope_head_dim=16,
            v_head_dim=16,
            qk_nope_head_dim=16,
            n_group=2,
            topk_group=1,
            first_k_dense_replace=1,
            moe_layer_freq=1,
            norm_topk_prob=True,
            attention_dropout=0.0,
            max_position_embeddings=128,
        )


@require_torch
class AXK1ModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = AXK1ModelTester
    # The initial dense layer has a checkpoint normalization weight that is intentionally not used in its forward.
    test_all_params_have_gradient = False
    model_split_percents = [0.5, 0.7, 0.8]

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        self.assertIsInstance(past_key_values, Cache)
        expected_common_shape = (batch_size, config.num_key_value_heads, seq_length)
        expected_key_shape = expected_common_shape + (config.qk_nope_head_dim + config.qk_rope_head_dim,)
        expected_value_shape = expected_common_shape + (config.v_head_dim,)

        for layer in past_key_values.layers:
            self.assertEqual(layer.keys.shape, expected_key_shape)
            self.assertEqual(layer.values.shape, expected_value_shape)

    @parameterized.expand([("random",), ("same",)])
    @unittest.skip("A.X-K1's MLA cache is not compatible with assisted decoding")
    def test_assisted_decoding_matches_greedy_search(self, assistant_type):
        pass

    @unittest.skip("A.X-K1's MLA cache is not compatible with prompt lookup decoding")
    def test_prompt_lookup_decoding_matches_greedy_search(self):
        pass

    @unittest.skip("A.X-K1's MLA cache is not compatible with assisted decoding")
    def test_assisted_decoding_sample(self):
        pass

    @unittest.skip("A.X-K1 uses different query/key and value head dimensions")
    def test_sdpa_can_dispatch_on_flash(self):
        pass

    def test_left_padding(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = self.model_tester.causal_lm_class(config).to(torch_device).eval()
        input_ids = inputs["input_ids"][:1, :4].to(torch_device)
        padded_input_ids = torch.nn.functional.pad(input_ids, (2, 0), value=config.pad_token_id)
        attention_mask = padded_input_ids.ne(config.pad_token_id).long()
        # Padding positions use the default 0..seq_len-1 positions; real tokens retain their unpadded positions here.
        position_ids = torch.tensor([[0, 1, 0, 1, 2, 3]], device=torch_device)

        with torch.no_grad():
            expected = model(input_ids=input_ids, use_cache=False).logits
            actual = model(
                input_ids=padded_input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=False,
            ).logits[:, 2:]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_released_checkpoint_conversion(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        config.rope_parameters = {
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 4.0,
            "original_max_position_embeddings": 16,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0,
        }
        model = self.model_tester.causal_lm_class(config).to(torch_device).eval()
        released_state_dict = {}
        for key, value in model.state_dict().items():
            if key.endswith("mlp.experts.gate_up_proj"):
                prefix = key.removesuffix("gate_up_proj")
                gate, up = value.chunk(2, dim=1)
                for expert_idx in range(config.n_routed_experts):
                    released_state_dict[f"{prefix}{expert_idx}.gate_proj.weight"] = gate[expert_idx].contiguous()
                    released_state_dict[f"{prefix}{expert_idx}.up_proj.weight"] = up[expert_idx].contiguous()
            elif key.endswith("mlp.experts.down_proj"):
                prefix = key.removesuffix("down_proj")
                for expert_idx in range(config.n_routed_experts):
                    released_state_dict[f"{prefix}{expert_idx}.down_proj.weight"] = value[expert_idx].contiguous()
            else:
                released_state_dict[key] = value.contiguous()

        released_config = config.to_dict()
        rope_parameters = released_config.pop("rope_parameters")
        rope_parameters["type"] = rope_parameters.pop("rope_type")
        released_config["rope_scaling"] = rope_parameters
        released_config["rope_theta"] = rope_parameters.pop("rope_theta")
        released_config.update(
            {
                "auto_map": {"AutoModelForCausalLM": "modeling_axk1.AXK1ForCausalLM"},
                "aux_loss_alpha": 0.0001,
                "ep_size": 1,
                "pretraining_tp": 1,
                "scoring_func": "sigmoid",
                "seq_aux": True,
                "topk_method": "none",
            }
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            with open(tmpdir / "config.json", "w") as f:
                json.dump(released_config, f)
            save_file(released_state_dict, tmpdir / "model.safetensors")
            loaded_model = AutoModelForCausalLM.from_pretrained(tmpdir, attn_implementation="eager").to(torch_device)
            loaded_model.eval()

        self.assertNotIn("type", loaded_model.config.rope_parameters)
        self.assertFalse(hasattr(loaded_model.config, "topk_method"))
        self.assertFalse(any("e_score_correction_bias" in key for key in loaded_model.state_dict()))
        for key, value in model.state_dict().items():
            torch.testing.assert_close(loaded_model.state_dict()[key], value, rtol=0, atol=0)
        with torch.no_grad():
            expected = model(**inputs).logits
            actual = loaded_model(**inputs).logits
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
