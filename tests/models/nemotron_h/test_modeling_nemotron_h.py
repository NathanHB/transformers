# Copyright 2025 NVIDIA and the HuggingFace Inc. team. All rights reserved.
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
"""Testing suite for the PyTorch Nemotron-H model."""

import tempfile
import unittest

from transformers import AutoConfig, AutoModelForCausalLM, NemotronHConfig, is_torch_available
from transformers.testing_utils import require_torch, torch_device

from ...generation.test_utils import GenerationTesterMixin
from ...test_configuration_common import ConfigTester
from ...test_modeling_common import ModelTesterMixin, ids_tensor
from ...test_pipeline_mixin import PipelineTesterMixin


if is_torch_available():
    import torch
    from safetensors.torch import load_file

    from transformers import NemotronHForCausalLM, NemotronHModel
    from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHHybridDynamicCache


class NemotronHModelTester:
    config_class = NemotronHConfig
    if is_torch_available():
        model_class = NemotronHModel
        for_causal_lm_class = NemotronHForCausalLM

    def __init__(
        self,
        parent,
        batch_size=7,
        seq_length=7,
        is_training=True,
        use_input_mask=True,
        use_labels=True,
        vocab_size=99,
        hidden_size=32,
        num_hidden_layers=4,
        hybrid_override_pattern="ME*-",
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=20,
        mlp_hidden_act="relu2",
        attention_dropout=0.0,
        max_position_embeddings=512,
        initializer_range=0.02,
        pad_token_id=0,
        mamba_num_heads=8,
        mamba_head_dim=4,
        n_groups=2,
        ssm_state_size=8,
        conv_kernel=4,
        chunk_size=4,
        n_routed_experts=4,
        moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=24,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        scope=None,
    ):
        self.parent = parent
        self.batch_size = batch_size
        self.seq_length = seq_length
        self.is_training = is_training
        self.use_input_mask = use_input_mask
        self.use_labels = use_labels
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.hybrid_override_pattern = hybrid_override_pattern
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.mlp_hidden_act = mlp_hidden_act
        self.attention_dropout = attention_dropout
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.pad_token_id = pad_token_id
        self.mamba_num_heads = mamba_num_heads
        self.mamba_head_dim = mamba_head_dim
        self.n_groups = n_groups
        self.ssm_state_size = ssm_state_size
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size
        self.n_routed_experts = n_routed_experts
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size
        self.num_experts_per_tok = num_experts_per_tok
        self.n_group = n_group
        self.topk_group = topk_group
        self.scope = scope

    def get_config(self, **kwargs):
        return self.config_class(
            vocab_size=self.vocab_size,
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            hybrid_override_pattern=self.hybrid_override_pattern,
            num_attention_heads=self.num_attention_heads,
            num_key_value_heads=self.num_key_value_heads,
            head_dim=self.head_dim,
            intermediate_size=self.intermediate_size,
            mlp_hidden_act=self.mlp_hidden_act,
            attention_dropout=self.attention_dropout,
            max_position_embeddings=self.max_position_embeddings,
            initializer_range=self.initializer_range,
            pad_token_id=self.pad_token_id,
            mamba_num_heads=self.mamba_num_heads,
            mamba_head_dim=self.mamba_head_dim,
            n_groups=self.n_groups,
            ssm_state_size=self.ssm_state_size,
            conv_kernel=self.conv_kernel,
            chunk_size=self.chunk_size,
            n_routed_experts=self.n_routed_experts,
            moe_intermediate_size=self.moe_intermediate_size,
            moe_shared_expert_intermediate_size=self.moe_shared_expert_intermediate_size,
            num_experts_per_tok=self.num_experts_per_tok,
            n_group=self.n_group,
            topk_group=self.topk_group,
            **kwargs,
        )

    def prepare_config_and_inputs(self):
        input_ids = ids_tensor([self.batch_size, self.seq_length], self.vocab_size)
        input_mask = None
        if self.use_input_mask:
            input_mask = torch.ones_like(input_ids)
            input_mask[0, :2] = 0
            input_mask[1, :1] = 0
        token_labels = ids_tensor([self.batch_size, self.seq_length], self.vocab_size) if self.use_labels else None
        config = self.get_config()
        return config, input_ids, input_mask, token_labels

    def prepare_config_and_inputs_for_common(self):
        config, input_ids, input_mask, _ = self.prepare_config_and_inputs()
        return config, {"input_ids": input_ids, "attention_mask": input_mask}

    def create_and_check_model(self, config, input_ids, input_mask, token_labels):
        model = self.model_class(config=config).to(torch_device).eval()
        result = model(input_ids, attention_mask=input_mask)
        self.parent.assertEqual(result.last_hidden_state.shape, (self.batch_size, self.seq_length, self.hidden_size))

    def create_and_check_for_causal_lm(self, config, input_ids, input_mask, token_labels):
        model = self.for_causal_lm_class(config=config).to(torch_device).eval()
        result = model(input_ids, attention_mask=input_mask, labels=token_labels)
        self.parent.assertEqual(result.logits.shape, (self.batch_size, self.seq_length, self.vocab_size))
        self.parent.assertIsNotNone(result.loss)

    def create_and_check_hybrid_cache(self, config, input_ids, input_mask, token_labels):
        model = self.for_causal_lm_class(config=config).to(torch_device).eval()
        with torch.no_grad():
            full_logits = model(input_ids, attention_mask=input_mask, use_cache=False).logits
            prefill = model(input_ids[:, :3], attention_mask=input_mask[:, :3], use_cache=True)
            continued = model(
                input_ids[:, 3:],
                attention_mask=input_mask,
                past_key_values=prefill.past_key_values,
                cache_position=torch.arange(3, self.seq_length, device=torch_device),
                use_cache=True,
            ).logits
        torch.testing.assert_close(torch.cat([prefill.logits, continued], dim=1), full_logits, rtol=2e-5, atol=2e-5)

    def create_and_check_left_padding(self, config, input_ids, input_mask, token_labels):
        model = self.for_causal_lm_class(config=config).to(torch_device).eval()
        unpadded_ids = input_ids[0, 2:].unsqueeze(0)
        padded_ids = input_ids[:1]
        padded_mask = input_mask[:1]
        with torch.no_grad():
            unpadded = model(unpadded_ids, use_cache=False).logits
            padded = model(padded_ids, attention_mask=padded_mask, use_cache=False).logits
        torch.testing.assert_close(padded[:, 2:], unpadded, rtol=2e-5, atol=2e-5)


@require_torch
class NemotronHModelTest(ModelTesterMixin, GenerationTesterMixin, PipelineTesterMixin, unittest.TestCase):
    model_tester_class = NemotronHModelTester
    all_model_classes = (NemotronHModel, NemotronHForCausalLM) if is_torch_available() else ()
    pipeline_model_mapping = (
        {"feature-extraction": NemotronHModel, "text-generation": NemotronHForCausalLM} if is_torch_available() else {}
    )

    def setUp(self):
        self.model_tester = self.model_tester_class(self)
        self.config_tester = ConfigTester(self, config_class=NemotronHConfig, hidden_size=32)

    def test_config(self):
        self.config_tester.run_common_tests()

    def test_model(self):
        self.model_tester.create_and_check_model(*self.model_tester.prepare_config_and_inputs())

    def test_attention_outputs(self):
        config, inputs_dict = self.model_tester.prepare_config_and_inputs_for_common()
        config._attn_implementation = "eager"
        for model_class in self.all_model_classes:
            model = model_class(config).to(torch_device).eval()
            with torch.no_grad():
                outputs = model(**self._prepare_for_class(inputs_dict, model_class), output_attentions=True)
            self.assertEqual(len(outputs.attentions), config.layer_types.count("attention"))
            self.assertEqual(
                outputs.attentions[0].shape,
                (
                    self.model_tester.batch_size,
                    self.model_tester.num_attention_heads,
                    self.model_tester.seq_length,
                    self.model_tester.seq_length,
                ),
            )

    @unittest.skip("Four layers are needed to cover Mamba, MoE, attention, and dense MLP blocks.")
    def test_num_layers_is_small(self):
        pass

    def test_for_causal_lm(self):
        self.model_tester.create_and_check_for_causal_lm(*self.model_tester.prepare_config_and_inputs())

    def test_hybrid_cache(self):
        self.model_tester.create_and_check_hybrid_cache(*self.model_tester.prepare_config_and_inputs())

    def test_left_padding_matches_unpadded(self):
        self.model_tester.create_and_check_left_padding(*self.model_tester.prepare_config_and_inputs())

    def _check_past_key_values_for_generate(self, batch_size, past_key_values, seq_length, config):
        self.assertIsInstance(past_key_values, NemotronHHybridDynamicCache)
        attention_shape = (batch_size, config.num_key_value_heads, seq_length, config.head_dim)
        mamba_intermediate = config.mamba_num_heads * config.mamba_head_dim
        conv_shape = (
            batch_size,
            mamba_intermediate + 2 * config.n_groups * config.ssm_state_size,
            config.conv_kernel,
        )
        ssm_shape = (batch_size, config.mamba_num_heads, config.mamba_head_dim, config.ssm_state_size)
        for idx, layer_type in enumerate(config.layer_types):
            if layer_type == "mamba":
                self.assertEqual(past_key_values.conv_states[idx].shape, conv_shape)
                self.assertEqual(past_key_values.ssm_states[idx].shape, ssm_shape)
            elif layer_type == "attention":
                self.assertEqual(past_key_values.key_cache[idx].shape, attention_shape)
                self.assertEqual(past_key_values.value_cache[idx].shape, attention_shape)

    def _check_caches_are_equal(self, cache1, cache2):
        self.assertEqual(len(cache1), len(cache2))
        for idx in range(len(cache1)):
            torch.testing.assert_close(cache1.key_cache[idx], cache2.key_cache[idx])
            torch.testing.assert_close(cache1.value_cache[idx], cache2.value_cache[idx])
            torch.testing.assert_close(cache1.conv_states[idx], cache2.conv_states[idx])
            torch.testing.assert_close(cache1.ssm_states[idx], cache2.ssm_states[idx])

    def test_released_checkpoint_conversion_roundtrip(self):
        config = self.model_tester.get_config()
        model = NemotronHForCausalLM(config).to(torch_device).eval()
        input_ids = ids_tensor([2, self.model_tester.seq_length], config.vocab_size).to(torch_device)
        with tempfile.TemporaryDirectory() as tmpdir:
            model.save_pretrained(tmpdir)
            weight_keys = load_file(f"{tmpdir}/model.safetensors").keys()
            self.assertIn("backbone.embeddings.weight", weight_keys)
            self.assertIn("backbone.layers.1.mixer.experts.0.up_proj.weight", weight_keys)
            reloaded = AutoModelForCausalLM.from_pretrained(tmpdir).to(torch_device).eval()
            self.assertIsInstance(reloaded, NemotronHForCausalLM)
            with torch.no_grad():
                expected = model(input_ids, use_cache=False).logits
                actual = reloaded(input_ids, use_cache=False).logits
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_full_size_parameter_count(self):
        config = AutoConfig.for_model("nemotron_h")
        with torch.device("meta"):
            model = NemotronHForCausalLM(config)
        self.assertEqual(sum(parameter.numel() for parameter in model.parameters()), 31_577_937_344)
