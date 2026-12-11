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
"""Testing suite for the PyTorch HRM-Text model."""

import json
import tempfile
import unittest
from pathlib import Path

from transformers import AutoConfig, AutoModelForCausalLM, HrmTextConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...causal_lm_tester import CausalLMModelTest, CausalLMModelTester


if is_torch_available():
    import torch
    from safetensors.torch import save_file

    from transformers import HrmTextForCausalLM, HrmTextModel
    from transformers.models.hrm_text.convert_hrm_text_to_hf import convert_checkpoint


class HrmTextModelTester(CausalLMModelTester):
    if is_torch_available():
        base_model_class = HrmTextModel

    def __init__(self, parent):
        super().__init__(parent=parent, h_cycles=2, l_cycles=2, l_bp_steps=[0, 1])
        self.expected_num_attention_layers = self.h_cycles * (self.l_cycles + 1) * self.num_hidden_layers
        self.expected_num_hidden_layers = self.expected_num_attention_layers + 1
        self.attention_probs_dropout_prob = 0.0


@require_torch
class HrmTextModelTest(CausalLMModelTest, unittest.TestCase):
    model_tester_class = HrmTextModelTester

    def test_init_weights_can_init_buffers(self):
        self.skipTest("The original HRM-Text architecture randomly initializes its z_L buffer")

    def test_retain_grad_hidden_states_attentions(self):
        original_l_bp_steps = self.model_tester.l_bp_steps
        self.model_tester.l_bp_steps = [self.model_tester.l_cycles] * self.model_tester.h_cycles
        try:
            super().test_retain_grad_hidden_states_attentions()
        finally:
            self.model_tester.l_bp_steps = original_l_bp_steps

    def _tiny_model(self, **config_kwargs):
        config_values = {
            "vocab_size": 97,
            "hidden_size": 32,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "h_cycles": 2,
            "l_cycles": 2,
            "l_bp_steps": [0, 1],
            "max_position_embeddings": 64,
            "pad_token_id": 0,
            "eos_token_id": None,
        }
        config_values.update(config_kwargs)
        config = HrmTextConfig(**config_values)
        model = HrmTextForCausalLM(config).to(torch_device).eval()
        model.set_attn_implementation("eager")
        return model

    def test_prefix_defaults_to_causal(self):
        model = self._tiny_model(num_hidden_layers=1, h_cycles=1, l_cycles=1, l_bp_steps=[1])
        input_ids = torch.tensor([[3, 8, 15, 42]], device=torch_device)
        prefix_lm_mask = torch.tensor([[1, 1, 0, 0]], device=torch_device)
        with torch.no_grad():
            causal = model(input_ids, output_attentions=True)
            zero_mask = model(input_ids, prefix_lm_mask=torch.zeros_like(prefix_lm_mask), output_attentions=True)
            zero_lens = model(input_ids, prefix_lens=torch.tensor([0], device=torch_device))
            prefixed = model(input_ids, prefix_lm_mask=prefix_lm_mask, output_attentions=True)

        torch.testing.assert_close(causal.logits, zero_mask.logits)
        torch.testing.assert_close(causal.logits, zero_lens.logits)
        self.assertEqual(causal.attentions[0][0, 0, 0, 1].item(), 0.0)
        self.assertGreater(prefixed.attentions[0][0, 0, 0, 1].item(), 0.0)
        self.assertFalse(torch.allclose(causal.logits, prefixed.logits))

    def test_prefix_mask_and_lengths_match_with_left_padding(self):
        model = self._tiny_model()
        input_ids = torch.tensor([[0, 0, 3, 8, 15, 42, 7], [0, 11, 4, 19, 23, 5, 9]], device=torch_device)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1, 1]], device=torch_device)
        prefix_lm_mask = torch.tensor([[0, 0, 1, 1, 0, 0, 0], [0, 1, 1, 1, 0, 0, 0]], device=torch_device)
        with torch.no_grad():
            from_mask = model(input_ids, attention_mask=attention_mask, prefix_lm_mask=prefix_lm_mask).logits
            from_lens = model(input_ids, attention_mask=attention_mask, prefix_lens=torch.tensor([2, 3])).logits
        torch.testing.assert_close(from_mask, from_lens)

    def test_left_padding_only_masks_attention(self):
        model = self._tiny_model()
        rows = [([3, 8, 15, 42, 7], 2), ([11, 4, 19, 23, 5, 9], 1)]
        input_ids = torch.tensor([[0] * padding + tokens for tokens, padding in rows], device=torch_device)
        attention_mask = torch.tensor(
            [[0] * padding + [1] * len(tokens) for tokens, padding in rows], device=torch_device
        )
        with torch.no_grad():
            padded = model(input_ids, attention_mask=attention_mask).logits
            for row, (tokens, padding) in enumerate(rows):
                # Use the same absolute RoPE positions to isolate padding behavior from position selection.
                position_ids = torch.arange(padding, padding + len(tokens), device=torch_device).unsqueeze(0)
                unpadded = model(torch.tensor([tokens], device=torch_device), position_ids=position_ids).logits
                torch.testing.assert_close(padded[row, padding:], unpadded[0], atol=1e-5, rtol=1e-5)

        position_ids = model._prepare_position_ids_for_generation(input_ids, {"attention_mask": attention_mask})
        expected_positions = torch.arange(input_ids.shape[1], device=torch_device).unsqueeze(0)
        torch.testing.assert_close(position_ids, expected_positions.expand(input_ids.shape[0], -1))

    def test_greedy_generation_with_and_without_cache_30_tokens(self):
        model = self._tiny_model()
        prompt = torch.tensor([[3, 8, 15, 42]], device=torch_device)
        with torch.no_grad():
            cached = model.generate(prompt, max_new_tokens=30, do_sample=False, use_cache=True, eos_token_id=None)
            uncached = model.generate(prompt, max_new_tokens=30, do_sample=False, use_cache=False, eos_token_id=None)
        self.assertEqual(cached.shape, (1, 34))
        self.assertEqual(uncached.shape, (1, 34))
        torch.testing.assert_close(cached, uncached)

    def test_left_padded_cached_generation_matches_uncached(self):
        model = self._tiny_model(num_hidden_layers=1)
        input_ids = torch.tensor([[0, 0, 3, 8, 15, 42], [0, 11, 4, 19, 23, 5]], device=torch_device)
        attention_mask = input_ids.ne(0).long()
        with torch.no_grad():
            cached = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=5,
                do_sample=False,
                use_cache=True,
                eos_token_id=None,
            )
            uncached = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=5,
                do_sample=False,
                use_cache=False,
                eos_token_id=None,
            )
        torch.testing.assert_close(cached, uncached)


@require_torch
class HrmTextConversionTest(unittest.TestCase):
    def test_original_checkpoint_and_config_only_conversion(self):
        torch.manual_seed(1234)
        config = HrmTextConfig(
            vocab_size=97,
            hidden_size=32,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            h_cycles=2,
            l_cycles=2,
            l_bp_steps=[1, 2],
            max_position_embeddings=64,
            initializer_range=32**-0.5,
            embedding_scale=32**0.5,
            eos_token_id=None,
        )
        reference = HrmTextForCausalLM(config).eval()
        reference.set_attn_implementation("eager")
        input_ids = torch.tensor([[3, 8, 15, 42, 7]])
        with torch.no_grad():
            expected_logits = reference(input_ids).logits

        raw_state = {}
        for key, value in reference.state_dict().items():
            if key == "model.recurrent_state.z_l_init":
                key = "model.zL_init"
            key = key.replace("model.h_module.layers.", "model.H_level.core.layers.")
            key = key.replace("model.l_module.layers.", "model.L_level.core.layers.")
            key = key.replace(".self_attn.", ".attn.")
            if key == "model.embed_tokens.weight":
                key = "embed_tokens.embedding_weight"
            raw_state[key] = value.contiguous()

        original_config = {
            "arch": {
                "n_layers": 4,
                "half_layers": True,
                "hidden_size": 32,
                "num_heads": 2,
                "expansion": 4.0,
                "attn_type": "prefixlm",
                "init_type": "lecun_normal",
                "norm_type": "pre",
                "norm_eps": 1e-6,
                "pos_emb_type": "rope",
                "rope_theta": 10000.0,
                "H_cycles": 2,
                "L_cycles": 2,
                "H_override": {},
                "bp_max_steps": 5,
            }
        }
        metadata = {"vocab_size": 97, "max_seq_len": 64, "tokenizer_info": {}}
        with tempfile.TemporaryDirectory() as tmpdir:
            original_dir = Path(tmpdir) / "original"
            converted_dir = Path(tmpdir) / "converted"
            original_dir.mkdir()
            (original_dir / "all_config.yaml").write_text(json.dumps(original_config))
            (original_dir / "train_metadata.yaml").write_text(json.dumps(metadata))
            save_file(raw_state, str(original_dir / "model.safetensors"))

            convert_checkpoint(original_dir, converted_dir)
            converted = AutoModelForCausalLM.from_pretrained(converted_dir, attn_implementation="eager").eval()
            self.assertEqual(converted.config.num_hidden_layers, 2)
            self.assertEqual(converted.model.z_l_init.dtype, torch.float32)
            self.assertEqual(set(converted.state_dict()), set(reference.state_dict()))
            for key, value in reference.state_dict().items():
                torch.testing.assert_close(
                    converted.state_dict()[key], value, msg=lambda msg, key=key: f"{key}: {msg}"
                )
            with torch.no_grad():
                actual_logits = converted(input_ids).logits
            torch.testing.assert_close(actual_logits, expected_logits)

            # A config-only input writes no weight file and builds a model with exactly the same parameter count.
            (original_dir / "model.safetensors").unlink()
            config_only_dir = Path(tmpdir) / "config_only"
            convert_checkpoint(original_dir, config_only_dir)
            self.assertEqual([path.name for path in config_only_dir.iterdir()], ["config.json"])
            with torch.device("meta"):
                config_only_model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(config_only_dir))
            self.assertEqual(
                sum(parameter.numel() for parameter in config_only_model.parameters()),
                sum(parameter.numel() for parameter in reference.parameters()),
            )


if __name__ == "__main__":
    unittest.main()
