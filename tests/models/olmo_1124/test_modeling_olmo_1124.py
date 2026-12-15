# coding=utf-8
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch OLMo 2 November 2024 model."""

import tempfile
import unittest
from pathlib import Path

import yaml

from transformers import Olmo1124Config, is_torch_available
from transformers.testing_utils import require_torch, slow, torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch

    from transformers import AutoConfig, AutoModelForCausalLM, Olmo1124ForCausalLM, Olmo1124Model
    from transformers.models.olmo_1124.convert_olmo_1124_weights_to_hf import (
        _convert_config,
        _convert_weights,
        convert_checkpoint,
    )


class Olmo1124ModelTester:
    def __init__(
        self,
        parent,
        batch_size=3,
        seq_length=7,
        is_training=True,
        use_input_mask=True,
        vocab_size=99,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=64,
        max_position_embeddings=128,
        initializer_range=0.02,
        pad_token_id=0,
        eos_token_id=98,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.is_training = is_training
        self.use_input_mask = use_input_mask
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id

    def get_config(self):
        return Olmo1124Config(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            pad_token_id=self.pad_token_id,
            eos_token_id=self.eos_token_id,
            is_decoder=True,
        )

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        input_mask = None
        if self.use_input_mask:
            input_mask = torch.tril(torch.ones_like(input_ids).to(torch_device))
        labels = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        return self.get_config(), input_ids, input_mask, labels

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, input_mask, _ = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids, "attention_mask": input_mask}

    def create_and_check_model(self, config, input_ids, input_mask, labels):
        model = Olmo1124Model(config).to(torch_device).eval()
        result = model(input_ids, attention_mask=input_mask)
        self.parent.assertEqual(result.last_hidden_state.shape, (self.batch_size, self.seq_length, self.hidden_size))

    def create_and_check_causal_lm(self, config, input_ids, input_mask, labels):
        model = Olmo1124ForCausalLM(config).to(torch_device).eval()
        result = model(input_ids, attention_mask=input_mask, labels=labels)
        self.parent.assertEqual(result.logits.shape, (self.batch_size, self.seq_length, self.vocab_size))
        self.parent.assertIsNotNone(result.loss)
        result = model(input_ids, attention_mask=input_mask, logits_to_keep=1)
        self.parent.assertEqual(result.logits.shape, (self.batch_size, 1, self.vocab_size))
        result = model(input_ids, attention_mask=input_mask, num_logits_to_keep=2)
        self.parent.assertEqual(result.logits.shape, (self.batch_size, 2, self.vocab_size))

    def create_and_check_left_padding_with_cache(self, config, input_ids, input_mask, labels):
        model = Olmo1124ForCausalLM(config).to(torch_device).eval()
        input_ids = input_ids[:1]
        input_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1]], device=torch_device)
        with torch.no_grad():
            full = model(input_ids, attention_mask=input_mask, use_cache=False).logits
            first = model(input_ids, attention_mask=input_mask, use_cache=True)
            next_token = input_ids[:, -1:]
            next_mask = torch.cat((input_mask, input_mask.new_ones((1, 1))), dim=-1)
            cached = model(
                next_token,
                attention_mask=next_mask,
                past_key_values=first.past_key_values,
                use_cache=True,
            ).logits
            extended = model(torch.cat((input_ids, next_token), dim=-1), attention_mask=next_mask).logits
        torch.testing.assert_close(cached, extended[:, -1:])
        self.parent.assertEqual(full.shape, (1, self.seq_length, self.vocab_size))


@require_torch
class Olmo1124ModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    all_model_classes = (Olmo1124Model, Olmo1124ForCausalLM)
    all_generative_model_classes = (Olmo1124ForCausalLM,)
    pipeline_model_mapping = {
        "feature-extraction": Olmo1124Model,
        "text-generation": Olmo1124ForCausalLM,
    }
    test_headmasking = False
    test_pruning = False
    fx_compatible = False

    def setUp(self):
        self.model_tester = Olmo1124ModelTester(self)
        self.config_tester = ConfigTester(self, config_class=Olmo1124Config, hidden_size=37)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    def test_causal_lm(self):
        self.model_tester.create_and_check_causal_lm(*self.model_tester.prepare_config_and_inputs())

    def test_left_padding_with_cache(self):
        self.model_tester.create_and_check_left_padding_with_cache(*self.model_tester.prepare_config_and_inputs())


@require_torch
class Olmo1124IntegrationTest(unittest.TestCase):
    @slow
    def test_released_checkpoint_matches_original(self):
        expected_log_probs = None
        expected_generated = None
        if expected_log_probs is None or expected_generated is None:
            self.skipTest("Expected tensors must be filled from reference runs of the original OLMo implementation.")

        model = Olmo1124ForCausalLM.from_pretrained("allenai/OLMo-2-1124-7B").to(torch_device).eval()
        input_ids = torch.tensor(
            [[100277, 100277, 1, 306, 4658, 278], [1, 306, 4658, 278, 6593, 310]], device=torch_device
        )
        attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], device=torch_device)
        with torch.no_grad():
            logits = model(input_ids, attention_mask=attention_mask).logits
            log_probs = torch.log_softmax(logits, dim=-1)
        torch.testing.assert_close(log_probs, expected_log_probs)

        for use_cache in (False, True):
            generated = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=8,
                do_sample=False,
                use_cache=use_cache,
            )
            torch.testing.assert_close(generated, expected_generated)


@require_torch
class Olmo1124ConversionTest(unittest.TestCase):
    def original_config(self):
        return {
            "d_model": 32,
            "n_heads": 4,
            "n_kv_heads": 2,
            "n_layers": 2,
            "mlp_hidden_size": 128,
            "activation_type": "swiglu",
            "block_type": "sequential",
            "block_group_size": 1,
            "alibi": False,
            "rope": True,
            "rope_full_precision": True,
            "rope_theta": 500000,
            "attention_dropout": 0.0,
            "attention_layer_norm": True,
            "attention_layer_norm_with_affine": True,
            "embedding_layer_norm": False,
            "layer_norm_type": "rms",
            "layer_norm_with_affine": True,
            "layer_norm_eps": 1e-6,
            "bias_for_layer_norm": False,
            "max_sequence_length": 128,
            "include_bias": False,
            "scale_logits": False,
            "vocab_size": 97,
            "embedding_size": 104,
            "weight_tying": False,
            "eos_token_id": 96,
            "pad_token_id": 0,
            "init_std": 0.02,
            "norm_after": True,
        }

    def original_state_dict(self, config):
        generator = torch.Generator().manual_seed(42)

        def weight(*shape):
            return torch.randn(*shape, generator=generator)

        state = {
            "transformer.wte.weight": weight(104, 32),
            "transformer.ln_f.weight": weight(32),
            "transformer.ff_out.weight": weight(104, 32),
        }
        for layer in range(config["n_layers"]):
            prefix = f"transformer.blocks.{layer}"
            state.update(
                {
                    f"{prefix}.att_proj.weight": weight(64, 32),
                    f"{prefix}.attn_out.weight": weight(32, 32),
                    f"{prefix}.q_norm.weight": weight(32),
                    f"{prefix}.k_norm.weight": weight(16),
                    f"{prefix}.attn_norm.weight": weight(32),
                    f"{prefix}.ff_norm.weight": weight(32),
                    f"{prefix}.ff_proj.weight": weight(128, 32),
                    f"{prefix}.ff_out.weight": weight(32, 64),
                }
            )
        return state

    def test_config_only_conversion(self):
        original = self.original_config()
        original["layer_norm_eps"] = "1e-6"
        with tempfile.TemporaryDirectory() as directory:
            input_dir = Path(directory) / "input"
            output_dir = Path(directory) / "output"
            input_dir.mkdir()
            with (input_dir / "config.yaml").open("w") as file:
                yaml.safe_dump({"model": original}, file)
            convert_checkpoint(input_dir, output_dir)
            self.assertEqual([path.name for path in output_dir.iterdir()], ["config.json"])
            config = AutoConfig.from_pretrained(output_dir)
            self.assertIsInstance(config, Olmo1124Config)
            self.assertEqual(config.vocab_size, 104)
            self.assertEqual(config.intermediate_size, 64)
            self.assertEqual(config.rms_norm_eps, 1e-6)
            model = AutoModelForCausalLM.from_config(config).eval()
            with torch.no_grad():
                logits = model(torch.tensor([[1, 2, 3]])).logits
            self.assertEqual(logits.shape, (1, 3, 104))

    def test_weight_conversion_and_auto_load(self):
        original = self.original_config()
        state_dict = self.original_state_dict(original)
        with tempfile.TemporaryDirectory() as directory:
            input_dir = Path(directory) / "input"
            output_dir = Path(directory) / "output"
            input_dir.mkdir()
            with (input_dir / "config.yaml").open("w") as file:
                yaml.safe_dump({"model": original}, file)
            torch.save(state_dict, input_dir / "model.pt")
            convert_checkpoint(input_dir, output_dir)
            model = AutoModelForCausalLM.from_pretrained(output_dir)
            self.assertIsInstance(model, Olmo1124ForCausalLM)
            query, key, value = state_dict["transformer.blocks.0.att_proj.weight"].split((32, 16, 16))
            torch.testing.assert_close(model.model.layers[0].self_attn.q_proj.weight, query)
            torch.testing.assert_close(model.model.layers[0].self_attn.k_proj.weight, key)
            torch.testing.assert_close(model.model.layers[0].self_attn.v_proj.weight, value)
            up, gate = state_dict["transformer.blocks.0.ff_proj.weight"].chunk(2)
            torch.testing.assert_close(model.model.layers[0].mlp.up_proj.weight, up)
            torch.testing.assert_close(model.model.layers[0].mlp.gate_proj.weight, gate)

    def test_conversion_rejects_unexpected_weights(self):
        original = self.original_config()
        config = _convert_config(original)
        state_dict = self.original_state_dict(original)
        state_dict["transformer.blocks.0.unexpected"] = torch.tensor(1)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            _convert_weights(state_dict, config)

    def test_default_parameter_count(self):
        with torch.device("meta"):
            model = Olmo1124ForCausalLM(Olmo1124Config())
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 7_298_617_344)
