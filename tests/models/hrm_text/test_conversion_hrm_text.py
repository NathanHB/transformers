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

import tempfile
import unittest
from pathlib import Path

import yaml

from transformers import AutoConfig, HrmTextForCausalLM, is_torch_available
from transformers.models.hrm_text.convert_hrm_text_to_hf import convert_checkpoint, convert_state_dict
from transformers.testing_utils import require_torch


if is_torch_available():
    import torch


@require_torch
class HrmTextConversionTest(unittest.TestCase):
    def _write_config(self, directory: Path):
        arch = {
            "name": "baselines.hrm_nocarry_bp_warmup@HierarchicalReasoningModel",
            "head": "lm_head@LMHead",
            "max_seq_len": 80,
            "n_layers": 4,
            "hidden_size": 32,
            "num_heads": 4,
            "expansion": 4.0,
            "attn_type": "prefixlm",
            "init_type": "lecun_normal",
            "norm_type": "pre",
            "norm_eps": 1e-6,
            "pos_emb_type": "rope",
            "rope_theta": 10000.0,
            "half_layers": True,
            "H_cycles": 2,
            "L_cycles": 3,
            "H_override": {},
            "bp_max_steps": 5,
            "vocab_size": 99,
        }
        (directory / "all_config.yaml").write_text(yaml.safe_dump({"arch": arch, "data": {}}))
        metadata = {"vocab_size": 99, "max_seq_len": 80, "tokenizer_info": {}}
        (directory / "train_metadata.yaml").write_text(yaml.safe_dump(metadata))
        return arch

    def test_config_only_conversion_and_parameter_count(self):
        with tempfile.TemporaryDirectory() as input_dir, tempfile.TemporaryDirectory() as output_dir:
            input_dir, output_dir = Path(input_dir), Path(output_dir)
            arch = self._write_config(input_dir)
            convert_checkpoint(input_dir, output_dir)

            self.assertEqual([path.name for path in output_dir.iterdir()], ["config.json"])
            config = AutoConfig.from_pretrained(output_dir)
            self.assertEqual(config.model_type, "hrm_text")
            self.assertEqual(config.num_hidden_layers, 2)
            self.assertEqual(config.intermediate_size, 256)
            self.assertEqual(config.L_bp_steps, [0, 3])

            model = HrmTextForCausalLM(config)
            hidden_size = arch["hidden_size"]
            intermediate_size = config.intermediate_size
            parameters_per_stack = config.num_hidden_layers * (
                5 * hidden_size**2 + 3 * hidden_size * intermediate_size
            )
            expected_parameters = 2 * parameters_per_stack + 2 * config.vocab_size * hidden_size
            self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), expected_parameters)

    def test_weight_conversion(self):
        config = AutoConfig.for_model(
            "hrm_text",
            vocab_size=99,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            H_cycles=2,
            L_cycles=3,
            L_bp_steps=[0, 3],
            max_position_embeddings=80,
        )
        model = HrmTextForCausalLM(config)
        original_state = {}
        for key, value in model.state_dict().items():
            original_key = key.replace("model.H_module.layers.", "model.H_level.core.layers.")
            original_key = original_key.replace("model.L_module.layers.", "model.L_level.core.layers.")
            original_key = original_key.replace("model.z_L_init", "model.zL_init")
            if key == "model.embed_tokens.weight":
                original_key = "embed_tokens.embedding_weight"
            original_state[original_key] = value

        converted = convert_state_dict(original_state)
        self.assertEqual(set(converted), set(model.state_dict()))
        self.assertTrue(all(value.dtype == torch.float32 for value in converted.values()))
        model.load_state_dict(converted, strict=True)
