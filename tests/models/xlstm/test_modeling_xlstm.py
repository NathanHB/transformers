# Copyright 2025 The HuggingFace Team. All rights reserved.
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

import tempfile
import unittest

from transformers import is_torch_available
from transformers.testing_utils import require_read_token, require_torch, require_torch_accelerator, slow, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch
    from safetensors.torch import save_file

    from transformers import AutoModelForCausalLM, xLSTMConfig, xLSTMForCausalLM, xLSTMModel


class xLSTMModelTester(CausalLMModelTester):
    if is_torch_available():
        config_class = xLSTMConfig
        base_model_class = xLSTMModel
        causal_lm_class = xLSTMForCausalLM


@require_torch
class xLSTMModelTest(CausalLMModelTest, unittest.TestCase):
    all_model_classes = (xLSTMModel, xLSTMForCausalLM) if is_torch_available() else ()
    pipeline_model_mapping = (
        {
            "feature-extraction": xLSTMModel,
            "text-generation": xLSTMForCausalLM,
        }
        if is_torch_available()
        else {}
    )
    model_tester_class = xLSTMModelTester
    has_attentions = False
    test_headmasking = False
    test_pruning = False
    fx_compatible = False

    @unittest.skip("xLSTM uses mLSTM recurrence rather than attention")
    def test_attention_outputs(self):
        pass

    @unittest.skip("xLSTM caches three recurrent states per layer instead of key/value pairs")
    def test_past_key_values_format(self):
        pass

    @unittest.skip("xLSTM caches three recurrent states per layer instead of key/value pairs")
    def test_greedy_generate_dict_outputs_use_cache(self):
        pass

    @unittest.skip("xLSTM caches three recurrent states per layer instead of key/value pairs")
    def test_beam_search_generate_dict_outputs_use_cache(self):
        pass

    @unittest.skip("The recurrent cache cannot be rolled back for contrastive search")
    def test_contrastive_generate(self):
        pass

    @unittest.skip("The recurrent cache cannot be rolled back for contrastive search")
    def test_contrastive_generate_dict_outputs_use_cache(self):
        pass

    @unittest.skip("The recurrent cache cannot be rolled back for contrastive search")
    def test_contrastive_generate_low_memory(self):
        pass

    def test_recurrent_cache_equivalence(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = xLSTMForCausalLM(config).to(torch_device).eval()
        input_ids = inputs_dict["input_ids"]
        with torch.no_grad():
            expected = model(input_ids, use_cache=False).logits
            cached = model(input_ids, use_cache=True)
            actual = [cached.logits]
            past_key_values = cached.past_key_values
            token = expected[:, -1:].argmax(dim=-1)
            continued_ids = input_ids
            for position in range(input_ids.shape[1], input_ids.shape[1] + 3):
                output = model(
                    token,
                    past_key_values=past_key_values,
                    cache_position=torch.tensor([position], device=torch_device),
                    use_cache=True,
                )
                actual.append(output.logits)
                past_key_values = output.past_key_values
                continued_ids = torch.cat([continued_ids, token], dim=1)
                token = output.logits[:, -1:].argmax(dim=-1)
            continued = model(continued_ids, use_cache=False).logits
        self.assertTrue(torch.allclose(cached.logits, expected, atol=1e-5, rtol=1e-5))
        for step in range(3):
            self.assertTrue(
                torch.allclose(
                    actual[step + 1],
                    continued[:, input_ids.shape[1] + step : input_ids.shape[1] + step + 1],
                    atol=1e-5,
                    rtol=1e-5,
                )
            )

    def test_attention_mask_is_not_used(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        model = xLSTMForCausalLM(config).to(torch_device).eval()
        input_ids = inputs_dict["input_ids"]
        attention_mask = inputs_dict["attention_mask"]
        with torch.no_grad():
            masked = model(input_ids, attention_mask=attention_mask, use_cache=False).logits
            unmasked = model(input_ids, use_cache=False).logits
        self.assertTrue(torch.equal(masked, unmasked))

    def test_original_checkpoint_schema(self):
        config = xLSTMConfig(
            vocab_size=99,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
        )
        model = xLSTMForCausalLM(config).to(torch_device).eval()
        reverse_replacements = (
            ("model.embed_tokens.", "backbone.embeddings."),
            ("model.norm.", "backbone.out_norm."),
            ("model.layers.", "backbone.blocks."),
            (".input_layernorm.", ".norm_mlstm."),
            (".post_attention_layernorm.", ".norm_ffn."),
            (".self_attn.", ".mlstm_layer."),
            (".mlp.gate_proj.", ".ffn.proj_up_gate."),
            (".mlp.up_proj.", ".ffn.proj_up."),
            (".mlp.down_proj.", ".ffn.proj_down."),
            (".mlstm_layer.q_proj.", ".mlstm_layer.q."),
            (".mlstm_layer.k_proj.", ".mlstm_layer.k."),
            (".mlstm_layer.v_proj.", ".mlstm_layer.v."),
        )
        original_state_dict = {}
        for name, tensor in model.state_dict().items():
            for new, old in reverse_replacements:
                name = name.replace(new, old)
            original_state_dict[name] = tensor.cpu()
        original_config = {
            "model_type": "xlstm",
            "architectures": ["xLSTMForCausalLM"],
            "embedding_dim": 32,
            "num_heads": 2,
            "num_blocks": 2,
            "vocab_size": 99,
            "ffn_proj_factor": 2.0,
            "ffn_round_up_to_multiple_of": 64,
            "qk_dim_factor": 0.5,
            "v_dim_factor": 1.0,
            "norm_eps": 1e-6,
            "eps": 1e-6,
            "gate_soft_cap": 15.0,
            "output_logit_soft_cap": 30.0,
            "autocast_kernel_dtype": "bfloat16",
            "weight_mode": "single",
            "pad_token_id": 1,
            "bos_token_id": 0,
            "eos_token_id": 2,
        }
        input_ids = torch.randint(0, 99, (2, 5), device=torch_device)
        with torch.no_grad():
            expected = model(input_ids, use_cache=False).logits
        with tempfile.TemporaryDirectory() as directory:
            import json
            from pathlib import Path

            path = Path(directory)
            with (path / "config.json").open("w") as file:
                json.dump(original_config, file)
            save_file(original_state_dict, str(path / "model.safetensors"))
            loaded = xLSTMForCausalLM.from_pretrained(directory).to(torch_device).eval()
            with torch.no_grad():
                actual = loaded(input_ids, use_cache=False).logits
        self.assertEqual(loaded.config.intermediate_size, 64)
        self.assertFalse(hasattr(loaded.config, "embedding_dim"))
        self.assertFalse(hasattr(loaded.config, "autocast_kernel_dtype"))
        self.assertTrue(torch.equal(actual, expected))


@require_torch_accelerator
@require_read_token
@slow
class xLSTMIntegrationTest(unittest.TestCase):
    def test_logits_and_greedy_generation(self):
        model = AutoModelForCausalLM.from_pretrained("NX-AI/xLSTM-7b", device_map=torch_device).eval()
        input_ids = torch.tensor([[510, 5347, 273, 6181, 310], [1, 1, 1, 1, 12092]], device=torch_device)
        attention_mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 0, 0, 1]], device=torch_device)
        expected_log_probs = torch.tensor(
            [
                [
                    [
                        -11.039407730,
                        -22.230127335,
                        -7.845914364,
                        -6.670557499,
                        -13.440359116,
                        -13.207171440,
                        -13.379607201,
                        -11.752562523,
                    ],
                    [
                        -14.754871368,
                        -23.767583847,
                        -10.197362900,
                        -10.533262253,
                        -13.346816063,
                        -13.910621643,
                        -15.248710632,
                        -13.576011658,
                    ],
                ],
                [
                    [
                        -5.128248215,
                        -17.453582764,
                        -8.775049210,
                        -10.581719398,
                        -10.126034737,
                        -9.280116081,
                        -14.896302223,
                        -11.125534058,
                    ],
                    [
                        -13.773428917,
                        -23.569324493,
                        -9.919149399,
                        -16.118436813,
                        -16.636447906,
                        -14.295638084,
                        -20.215997696,
                        -16.437063217,
                    ],
                ],
            ],
            device=torch_device,
        )
        expected_generation = torch.tensor(
            [[253, 954, 1774, 2846, 275, 6181, 15, 380], [12092] * 8], device=torch_device
        )
        with torch.no_grad():
            logits = model(input_ids, attention_mask=attention_mask, use_cache=False).logits
            log_probs = torch.log_softmax(logits, dim=-1)
            torch.testing.assert_close(log_probs[:, -2:, :8], expected_log_probs, atol=3e-4, rtol=0)
            for use_cache in (True, False):
                generated = model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=8,
                    do_sample=False,
                    use_cache=use_cache,
                    eos_token_id=None,
                    pad_token_id=None,
                )
                self.assertTrue(torch.equal(generated[:, input_ids.shape[1] :], expected_generation))
