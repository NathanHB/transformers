# coding=utf-8
# Copyright 2024 THUDM and The HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch GLM model."""

import gc
import json
import tempfile
import unittest
from pathlib import Path

from transformers import AutoConfig, AutoModelForCausalLM, GlmConfig, is_torch_available
from transformers.testing_utils import require_torch, require_torch_gpu, slow, torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...models.gemma.test_modeling_gemma import GemmaModelTester
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch
    from safetensors.torch import save_file

    from transformers import GlmForCausalLM, GlmModel
    from transformers.models.glm.convert_glm_to_hf import convert_checkpoint
    from transformers.models.glm.modeling_glm import GlmRotaryEmbedding, apply_rotary_pos_emb


class GlmModelTester(GemmaModelTester):
    config_class = GlmConfig
    if is_torch_available():
        model_class = GlmModel
        for_causal_lm_class = GlmForCausalLM

    def __init__(self, parent, **kwargs):
        kwargs.setdefault("num_key_value_heads", kwargs.get("num_attention_heads", 4))
        super().__init__(parent, **kwargs)

    def get_config(self):
        return self.config_class(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            intermediate_size=self.intermediate_size,
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            pad_token_id=self.pad_token_id,
            eos_token_id=1,
            bos_token_id=2,
            head_dim=self.head_dim,
            attention_dropout=0.0,
        )


@require_torch
class GlmModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    all_model_classes = (GlmModel, GlmForCausalLM) if is_torch_available() else ()
    all_generative_model_classes = (GlmForCausalLM,) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": GlmModel, "text-generation": GlmForCausalLM} if is_torch_available() else {}
    )
    test_headmasking = False
    test_pruning = False
    model_split_percents = [0.5, 0.6]

    def setUp(self):
        self.model_tester = GlmModelTester(self)
        self.config_tester = ConfigTester(self, config_class=GlmConfig, hidden_size=37)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        config_and_inputs = self.model_tester.prepare_config_and_inputs()
        self.model_tester.create_and_check_model(*config_and_inputs)

    def test_causal_lm(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        inputs_dict["labels"] = inputs_dict["input_ids"].clone()
        model = GlmForCausalLM(config).to(torch_device).eval()
        outputs = model(**inputs_dict)
        self.assertEqual(outputs.logits.shape, (self.model_tester.batch_size, self.model_tester.seq_length, 99))
        self.assertIsNotNone(outputs.loss)
        with torch.no_grad():
            standard = model(inputs_dict["input_ids"], num_logits_to_keep=1).logits
            alias = model(inputs_dict["input_ids"], logits_to_keep=1).logits
        self.assertEqual(standard.shape, (self.model_tester.batch_size, 1, 99))
        torch.testing.assert_close(alias, standard)

    def test_gqa_cache_format(self):
        config, inputs = self.model_tester.prepare_config_and_inputs_for_common()
        config.num_key_value_heads = 2
        model = GlmForCausalLM(config).to(torch_device).eval()
        with torch.no_grad():
            past_key_values = model(**inputs, use_cache=True).past_key_values
        batch_size, seq_length = inputs["input_ids"].shape
        expected_shape = (batch_size, config.num_key_value_heads, seq_length, config.head_dim)
        self.assertEqual(len(past_key_values), config.num_hidden_layers)
        for key, value in past_key_values:
            self.assertEqual(key.shape, expected_shape)
            self.assertEqual(value.shape, expected_shape)

    def test_left_padding_positions_and_cache(self):
        config, _ = self.model_tester.prepare_config_and_inputs_for_common()
        config.eos_token_id = None
        model = GlmForCausalLM(config).to(torch_device).eval()
        input_ids = torch.tensor([[0, 0, 3, 4, 5], [6, 7, 8, 9, 10]], device=torch_device)
        attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], device=torch_device)
        cache_position = torch.arange(input_ids.shape[1], device=torch_device)

        prepared = model.prepare_inputs_for_generation(
            input_ids, attention_mask=attention_mask, cache_position=cache_position, use_cache=True
        )
        torch.testing.assert_close(prepared["position_ids"], cache_position.unsqueeze(0))

        with torch.no_grad():
            full_outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            cached_outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
            next_tokens = full_outputs.logits[:, -1:].argmax(-1)
            extended_ids = torch.cat((input_ids, next_tokens), dim=-1)
            extended_mask = torch.cat((attention_mask, torch.ones_like(next_tokens)), dim=-1)
            expected_next = model(input_ids=extended_ids, attention_mask=extended_mask, use_cache=False).logits[:, -1]
            actual_next = model(
                input_ids=next_tokens,
                attention_mask=extended_mask,
                past_key_values=cached_outputs.past_key_values,
                use_cache=True,
            ).logits[:, -1]
            generated_cached = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=5,
                do_sample=False,
                use_cache=True,
            )
            generated_uncached = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=5,
                do_sample=False,
                use_cache=False,
            )

        torch.testing.assert_close(actual_next, expected_next, atol=1e-5, rtol=1e-5)
        self.assertEqual(generated_cached.tolist(), generated_uncached.tolist())

    def test_partial_interleaved_rotary_embedding(self):
        x = torch.randn(1, 2, 3, 8, device=torch_device)
        positions = torch.arange(3, device=torch_device).unsqueeze(0)
        cos, sin = GlmRotaryEmbedding(dim=4, base=10000)(x, positions)
        query, key = apply_rotary_pos_emb(x, x.clone(), cos, sin)

        frequencies = 1.0 / (10000 ** (torch.arange(0, 4, 2).float() / 4))
        angles = positions[0, :, None].float() * frequencies
        expected = x.clone()
        cos0, sin0 = angles.cos()[:, 0], angles.sin()[:, 0]
        cos1, sin1 = angles.cos()[:, 1], angles.sin()[:, 1]
        expected[..., 0] = x[..., 0] * cos0 - x[..., 1] * sin0
        expected[..., 1] = x[..., 1] * cos0 + x[..., 0] * sin0
        expected[..., 2] = x[..., 2] * cos1 - x[..., 3] * sin1
        expected[..., 3] = x[..., 3] * cos1 + x[..., 2] * sin1
        torch.testing.assert_close(query, expected)
        torch.testing.assert_close(key, expected)
        torch.testing.assert_close(query[..., 4:], x[..., 4:])


@require_torch
class GlmConversionTest(unittest.TestCase):
    def original_config(self):
        return {
            "model_type": "chatglm",
            "add_bias_linear": False,
            "add_qkv_bias": True,
            "apply_residual_connection_post_layernorm": False,
            "attention_dropout": 0.0,
            "ffn_hidden_size": 12,
            "fp32_residual_connection": False,
            "hidden_dropout": 0.0,
            "hidden_size": 32,
            "kv_channels": 8,
            "layernorm_epsilon": 1.5625e-07,
            "multi_query_attention": True,
            "multi_query_group_num": 2,
            "num_attention_heads": 4,
            "num_layers": 2,
            "padded_vocab_size": 50,
            "post_layer_norm": True,
            "rmsnorm": True,
            "rope_ratio": 500,
            "seq_length": 128,
            "torch_dtype": "float32",
            "eos_token_id": [47, 48, 49],
            "pad_token_id": 0,
        }

    def original_state_dict(self):
        torch.manual_seed(42)
        state = {
            "transformer.embedding.word_embeddings.weight": torch.randn(50, 32),
            "transformer.encoder.final_layernorm.weight": torch.randn(32),
            "transformer.output_layer.weight": torch.randn(50, 32),
            "transformer.rotary_pos_emb.inv_freq": torch.randn(4),
        }
        for layer_idx in range(2):
            prefix = f"transformer.encoder.layers.{layer_idx}"
            state.update(
                {
                    f"{prefix}.input_layernorm.weight": torch.randn(32),
                    f"{prefix}.post_attention_layernorm.weight": torch.randn(32),
                    f"{prefix}.self_attention.query_key_value.weight": torch.randn(64, 32),
                    f"{prefix}.self_attention.query_key_value.bias": torch.randn(64),
                    f"{prefix}.self_attention.dense.weight": torch.randn(32, 32),
                    f"{prefix}.mlp.dense_h_to_4h.weight": torch.randn(24, 32),
                    f"{prefix}.mlp.dense_4h_to_h.weight": torch.randn(32, 12),
                }
            )
        return state

    def test_config_only_conversion(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_dir = Path(tmpdir) / "input"
            output_dir = Path(tmpdir) / "output"
            input_dir.mkdir()
            with (input_dir / "config.json").open("w") as file:
                json.dump(self.original_config(), file)

            convert_checkpoint(input_dir, output_dir)
            config = AutoConfig.from_pretrained(output_dir)

            self.assertIsInstance(config, GlmConfig)
            self.assertEqual(config.model_type, "glm")
            self.assertEqual(config.vocab_size, 50)
            self.assertEqual(config.intermediate_size, 12)
            self.assertEqual(config.num_key_value_heads, 2)
            self.assertEqual(config.rope_theta, 5000000.0)
            self.assertFalse((output_dir / "model.safetensors").exists())

    def test_weight_conversion_and_loading(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_dir = Path(tmpdir) / "input"
            output_dir = Path(tmpdir) / "output"
            input_dir.mkdir()
            with (input_dir / "config.json").open("w") as file:
                json.dump(self.original_config(), file)
            original_state = self.original_state_dict()
            save_file(original_state, input_dir / "model.safetensors")

            convert_checkpoint(input_dir, output_dir)
            model = AutoModelForCausalLM.from_pretrained(output_dir, torch_dtype=torch.float32)

            self.assertIsInstance(model, GlmForCausalLM)
            expected_parameters = sum(
                tensor.numel()
                for name, tensor in original_state.items()
                if name != "transformer.rotary_pos_emb.inv_freq"
            )
            self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), expected_parameters)
            layer = model.model.layers[0]
            qkv = original_state["transformer.encoder.layers.0.self_attention.query_key_value.weight"]
            query, key, value = qkv.split((32, 16, 16), dim=0)
            torch.testing.assert_close(layer.self_attn.q_proj.weight, query)
            torch.testing.assert_close(layer.self_attn.k_proj.weight, key)
            torch.testing.assert_close(layer.self_attn.v_proj.weight, value)
            fused_mlp = original_state["transformer.encoder.layers.0.mlp.dense_h_to_4h.weight"]
            gate, up = fused_mlp.split(12, dim=0)
            torch.testing.assert_close(layer.mlp.gate_proj.weight, gate)
            torch.testing.assert_close(layer.mlp.up_proj.weight, up)
            torch.testing.assert_close(
                model.model.embed_tokens.weight, original_state["transformer.embedding.word_embeddings.weight"]
            )
            torch.testing.assert_close(model.lm_head.weight, original_state["transformer.output_layer.weight"])


@slow
@require_torch_gpu
class GlmIntegrationTest(unittest.TestCase):
    def test_matches_released_remote_code(self):
        from huggingface_hub import snapshot_download

        checkpoint = snapshot_download("THUDM/glm-4-9b-chat", revision="eb55a443d665")
        input_ids = torch.tensor(
            [[151329, 151330, 151331, 151332], [151333, 151334, 151335, 151336]], device=torch_device
        )
        attention_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]], device=torch_device)
        with tempfile.TemporaryDirectory() as output_dir:
            convert_checkpoint(checkpoint, output_dir)
            reference = AutoModelForCausalLM.from_pretrained(
                checkpoint, trust_remote_code=True, torch_dtype=torch.bfloat16
            ).to(torch_device)
            reference.eval()
            with torch.no_grad():
                expected_logits = reference(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1].cpu()
                expected_generation = reference.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=5,
                    min_new_tokens=5,
                    do_sample=False,
                ).cpu()
            del reference
            gc.collect()
            torch.cuda.empty_cache()

            model = AutoModelForCausalLM.from_pretrained(output_dir, torch_dtype=torch.bfloat16).to(torch_device)
            model.eval()
            with torch.no_grad():
                actual_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits[:, -1].cpu()
                actual_generation = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=5,
                    min_new_tokens=5,
                    do_sample=False,
                ).cpu()

        torch.testing.assert_close(actual_logits, expected_logits, atol=2e-2, rtol=2e-2)
        self.assertEqual(actual_generation.tolist(), expected_generation.tolist())
