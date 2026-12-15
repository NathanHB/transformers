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
"""Testing suite for the PyTorch NanoChat model."""

import json
import tempfile
import unittest
from pathlib import Path

from parameterized import parameterized

from transformers import is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device


if is_torch_available():
    import torch

    from transformers import AutoConfig, AutoModelForCausalLM, NanoChatForCausalLM, NanoChatModel

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


class NanoChatModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = NanoChatModel

    def __init__(self, parent, **kwargs):
        super().__init__(parent, hidden_act="relu2", initializer_range=1.0, **kwargs)


@require_torch
class NanoChatModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = NanoChatModelTester

    @unittest.skip("NanoChat initializes lm_head to zero, so all fresh-model logits are identical by design")
    def test_generate_from_random_inputs_embeds(self):
        pass

    @parameterized.expand([("linear",), ("dynamic",), ("yarn",)])
    @unittest.skip(
        "NanoChat zero-initializes every residual output projection, making fresh-base-model RoPE outputs equal"
    )
    def test_model_rope_scaling_from_config(self, scaling_type):
        pass

    def test_left_padding_does_not_leak_into_real_tokens(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        model = NanoChatForCausalLM(config).to(torch_device).eval()
        real_ids = inputs["input_ids"][:1, :4].to(torch_device)
        pad_length = 3
        padded_ids = torch.nn.functional.pad(real_ids, (pad_length, 0), value=config.pad_token_id)
        attention_mask = torch.cat(
            (
                torch.zeros((1, pad_length), dtype=torch.long, device=torch_device),
                torch.ones((1, real_ids.shape[1]), dtype=torch.long, device=torch_device),
            ),
            dim=1,
        )

        with torch.no_grad():
            padded_logits = model(padded_ids, attention_mask=attention_mask).logits[:, pad_length:]
            # The padded positions retain their absolute positions, so give the unpadded run the same positions.
            position_ids = torch.arange(pad_length, pad_length + real_ids.shape[1], device=torch_device).unsqueeze(0)
            unpadded_logits = model(real_ids, position_ids=position_ids).logits

        torch.testing.assert_close(padded_logits, unpadded_logits, rtol=1e-5, atol=1e-5)

    def test_parameter_count(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        model = NanoChatForCausalLM(config)
        head_dim = config.hidden_size // config.num_attention_heads
        expected = 2 * config.vocab_size * config.hidden_size
        expected += config.num_hidden_layers * (
            2 * config.hidden_size**2
            + 2 * config.hidden_size * config.num_key_value_heads * head_dim
            + 2 * config.hidden_size * config.intermediate_size
        )
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), expected)


@slow
@require_torch
class NanoChatIntegrationTest(unittest.TestCase):
    checkpoint = "karpathy/nanochat-d32"
    model_config = {
        "sequence_len": 64,
        "vocab_size": 113,
        "n_layer": 2,
        "n_head": 4,
        "n_kv_head": 2,
        "n_embd": 32,
    }

    def make_original_checkpoint(self, directory):
        specs = [("transformer.wte.weight", (113, 32))]
        for layer_idx in range(2):
            specs.extend(
                [
                    (f"transformer.h.{layer_idx}.attn.c_q.weight", (32, 32)),
                    (f"transformer.h.{layer_idx}.attn.c_k.weight", (16, 32)),
                    (f"transformer.h.{layer_idx}.attn.c_v.weight", (16, 32)),
                    (f"transformer.h.{layer_idx}.attn.c_proj.weight", (32, 32)),
                    (f"transformer.h.{layer_idx}.mlp.c_fc.weight", (128, 32)),
                    (f"transformer.h.{layer_idx}.mlp.c_proj.weight", (32, 128)),
                ]
            )
        specs.append(("lm_head.weight", (113, 32)))

        state_dict = {}
        for index, (name, shape) in enumerate(specs):
            generator = torch.Generator().manual_seed(1729 + index)
            scale = 0.4 if name == "transformer.wte.weight" else 0.08
            state_dict[name] = torch.randn(shape, generator=generator) * scale

        torch.save(state_dict, Path(directory, "model_000007.pt"))
        Path(directory, "meta_000007.json").write_text(json.dumps({"model_config": self.model_config}))

    def test_original_checkpoint_logits_and_generation(self):
        from transformers.models.nanochat.convert_nanochat_to_hf import convert_checkpoint

        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            self.make_original_checkpoint(input_dir)
            convert_checkpoint(Path(input_dir), Path(output_dir))
            model = AutoModelForCausalLM.from_pretrained(output_dir).eval()

        input_ids = torch.tensor([[1, 5, 9, 17, 33, 65, 2], [3, 7, 11, 19, 35, 67, 4]])
        with torch.no_grad():
            logits = model(input_ids).logits
            generated_without_cache = model.generate(input_ids[:1, :4], max_new_tokens=12, use_cache=False)
            generated_with_cache = model.generate(input_ids[:1, :4], max_new_tokens=12, use_cache=True)

        expected_logits_0 = [0.5313949584960938, 0.6988821029663086, -0.9450944662094116, -0.5670928359031677, 0.3937445878982544, -0.02522815391421318, -0.4797648787498474, 0.15586718916893005]  # fmt: skip
        expected_logits_1 = [0.4648207426071167, -0.5776230096817017, -0.2191285640001297, 0.3385140299797058, 0.1772928386926651, -0.03519182652235031, 0.03872889280319214, 0.20610438287258148]  # fmt: skip
        expected_log_probs_0 = [-4.314692974090576, -4.147205829620361, -5.791182518005371, -5.413180351257324, -4.452342987060547, -4.871315956115723, -5.325852394104004, -4.690220832824707]  # fmt: skip
        expected_log_probs_1 = [-4.357560634613037, -5.4000043869018555, -5.041509628295898, -4.483867168426514, -4.645088195800781, -4.85757303237915, -4.783652305603027, -4.616276741027832]  # fmt: skip
        log_probs = torch.log_softmax(logits, dim=-1)
        torch.testing.assert_close(logits[0, 0, :8], torch.tensor(expected_logits_0), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(logits[1, 5, 8:16], torch.tensor(expected_logits_1), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(log_probs[0, 0, :8], torch.tensor(expected_log_probs_0), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(log_probs[1, 5, 8:16], torch.tensor(expected_log_probs_1), rtol=1e-5, atol=1e-5)

        expected = [1, 5, 9, 17, 49, 44, 71, 109, 104, 34, 81, 19, 49, 44, 71, 102]
        self.assertEqual(generated_without_cache[0].tolist(), expected)
        self.assertEqual(generated_with_cache[0].tolist(), expected)

    def test_released_d32_logits_and_generation(self):
        from huggingface_hub import snapshot_download

        from transformers.models.nanochat.convert_nanochat_to_hf import convert_checkpoint

        native_checkpoint = snapshot_download(repo_id=self.checkpoint)
        with tempfile.TemporaryDirectory() as converted_checkpoint:
            convert_checkpoint(Path(native_checkpoint), Path(converted_checkpoint))
            model = AutoModelForCausalLM.from_pretrained(converted_checkpoint).eval()

        input_ids = torch.tensor([[1, 306, 4658, 278, 6593, 310, 2834, 338], [1, 100, 200, 300, 400, 500, 600, 700]])
        with torch.no_grad():
            logits = model(input_ids).logits
            generated_without_cache = model.generate(
                input_ids[:1, :4], max_new_tokens=12, do_sample=False, use_cache=False
            )
            generated_with_cache = model.generate(
                input_ids[:1, :4], max_new_tokens=12, do_sample=False, use_cache=True
            )

        expected_logits_0 = [-10.76179313659668, -12.065071105957031, -11.686482429504395, -12.105209350585938, -12.105209350585938, -12.105209350585938, -12.105209350585938, -12.105209350585938]  # fmt: skip
        expected_logits_1 = [-9.228917121887207, 0.9437143206596375, 8.615488052368164, -11.3789644241333, -11.225767135620117, 2.6388235092163086, -11.3789644241333, -11.3789644241333]  # fmt: skip
        expected_log_probs_0 = [-22.067502975463867, -23.370779037475586, -22.992191314697266, -23.410917282104492, -23.410917282104492, -23.410917282104492, -23.410917282104492, -23.410917282104492]  # fmt: skip
        expected_log_probs_1 = [-22.190677642822266, -12.018046379089355, -4.3462724685668945, -24.34072494506836, -24.18752670288086, -10.32293701171875, -24.34072494506836, -24.34072494506836]  # fmt: skip
        log_probs = torch.log_softmax(logits, dim=-1)
        torch.testing.assert_close(logits[0, 0, :8], torch.tensor(expected_logits_0), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(logits[0, 5, 8:16], torch.tensor(expected_logits_1), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(log_probs[0, 0, :8], torch.tensor(expected_log_probs_0), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(log_probs[0, 5, 8:16], torch.tensor(expected_log_probs_1), rtol=1e-5, atol=1e-5)

        expected = [1, 306, 4658, 278, 110, 2290, 32, 49, 10, 10, 54774, 32, 1016, 309, 95, 58405]
        self.assertEqual(generated_without_cache[0].tolist(), expected)
        self.assertEqual(generated_with_cache[0].tolist(), expected)

    def test_config_only_conversion(self):
        from transformers.models.nanochat.convert_nanochat_to_hf import convert_checkpoint

        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            Path(input_dir, "meta_000007.json").write_text(json.dumps({"model_config": self.model_config}))
            convert_checkpoint(Path(input_dir), Path(output_dir))
            self.assertEqual([path.name for path in Path(output_dir).iterdir()], ["config.json"])
            config = AutoConfig.from_pretrained(output_dir)

        self.assertEqual(config.model_type, "nanochat")
        self.assertEqual(config.hidden_size, 32)
        self.assertEqual(config.num_key_value_heads, 2)
        self.assertEqual(config.intermediate_size, 128)


if __name__ == "__main__":
    unittest.main()
