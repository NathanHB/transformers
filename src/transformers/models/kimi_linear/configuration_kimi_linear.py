# Copyright 2026 Moonshot AI and the HuggingFace Inc. team. All rights reserved.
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
"""Kimi Linear model configuration"""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig, remap_legacy_layer_types
from ...utils import auto_docstring


@auto_docstring(checkpoint="moonshotai/Kimi-Linear-48B-A3B-Instruct")
@strict
class KimiLinearConfig(PreTrainedConfig):
    r"""
    layer_types (`list[str]`, *optional*):
        Per-layer token-mixer schedule. Values are `"linear_attention"` for KDA layers and
        `"full_attention"` for MLA layers.
    linear_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each key and value head in the KDA layers.
    linear_num_heads (`int`, *optional*, defaults to 32):
        Number of heads in the KDA layers.
    linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
        Kernel size of the short convolutions in the KDA layers.
    linear_lower_bound (`float`, *optional*):
        Optional lower-bound gate parameter. The released checkpoint uses `None` and the softplus decay gate.
    mlp_layer_types (`list[str]`, *optional*):
        Per-layer feed-forward schedule. Values are `"dense"` or `"sparse"`.
    n_group (`int`, *optional*, defaults to 1):
        Number of groups used by the grouped expert router.

    ```python
    >>> from transformers import KimiLinearConfig, KimiLinearModel

    >>> configuration = KimiLinearConfig()
    >>> model = KimiLinearModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "kimi_linear"
    norm_topk_prob = True
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {"num_local_experts": "num_experts"}

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.kv_a_proj_with_mqa": "mla_kv_a_proj",
        "layers.*.self_attn.kv_b_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.experts.gate_up_proj": "packed_colwise",
        "layers.*.mlp.experts.down_proj": "rowwise",
        "layers.*.mlp.experts": "moe_tp_experts",
        "layers.*.mlp.shared_experts.gate_proj": "colwise",
        "layers.*.mlp.shared_experts.up_proj": "colwise",
        "layers.*.mlp.shared_experts.down_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }
    base_model_ep_plan = {
        "layers.*.mlp.gate": "ep_router",
        "layers.*.mlp.experts.gate_up_proj": "grouped_gemm",
        "layers.*.mlp.experts.down_proj": "grouped_gemm",
        "layers.*.mlp.experts": "moe_tp_experts",
    }

    vocab_size: int = 163840
    hidden_size: int = 2304
    intermediate_size: int = 9216
    num_hidden_layers: int = 27
    num_attention_heads: int = 32
    num_key_value_heads: int | None = 32
    hidden_act: str = "silu"
    max_position_embeddings: int = 1048576
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    pad_token_id: int | None = 163839
    bos_token_id: int | None = 163584
    eos_token_id: int | list[int] | None = 163586
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    output_router_logits: bool = False

    kv_lora_rank: int = 512
    q_lora_rank: int | None = None
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128

    num_experts: int | None = 256
    num_experts_per_tok: int = 8
    n_shared_experts: int = 1
    moe_intermediate_size: int = 1024
    routed_scaling_factor: float = 2.446
    mlp_layer_types: list[str] | None = None
    n_group: int = 1
    topk_group: int = 1

    linear_head_dim: int = 128
    linear_num_heads: int = 32
    linear_conv_kernel_dim: int = 4
    linear_lower_bound: float | None = None
    layer_types: list[str] | None = None

    def __post_init__(self, **kwargs):
        # Read the released Hub configuration, but store only the fields used by this implementation.
        if (linear_attn_config := kwargs.pop("linear_attn_config", None)) is not None:
            self.linear_head_dim = linear_attn_config["head_dim"]
            self.linear_num_heads = linear_attn_config["num_heads"]
            self.linear_conv_kernel_dim = linear_attn_config["short_conv_kernel_size"]
            if self.layer_types is None:
                kda_layers = set(linear_attn_config["kda_layers"])
                self.layer_types = [
                    "linear_attention" if layer_idx + 1 in kda_layers else "full_attention"
                    for layer_idx in range(self.num_hidden_layers)
                ]

        first_k_dense_replace = kwargs.pop("first_k_dense_replace", 1)
        moe_layer_freq = kwargs.pop("moe_layer_freq", 1)
        if self.mlp_layer_types is None:
            self.mlp_layer_types = [
                "sparse"
                if self.num_experts is not None
                and layer_idx >= first_k_dense_replace
                and layer_idx % moe_layer_freq == 0
                else "dense"
                for layer_idx in range(self.num_hidden_layers)
            ]

        original_to_standard = {
            "num_experts_per_token": "num_experts_per_tok",
            "num_shared_experts": "n_shared_experts",
            "num_expert_group": "n_group",
            "model_max_length": "max_position_embeddings",
        }
        for original_name, standard_name in original_to_standard.items():
            if original_name in kwargs:
                setattr(self, standard_name, kwargs.pop(original_name))

        # These released-config fields select unused remote-code options or describe its unused RoPE setup.
        for unused_name in (
            "auto_map",
            "head_dim",
            "mla_use_nope",
            "moe_renormalize",
            "moe_router_activation_func",
            "num_nextn_predict_layers",
            "rope_parameters",
            "rope_scaling",
            "rope_theta",
            "use_grouped_topk",
        ):
            kwargs.pop(unused_name, None)

        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.layer_types is None:
            full_attention_layers = {4, 8, 12, 16, 20, 24, 27}
            self.layer_types = [
                "full_attention" if layer_idx + 1 in full_attention_layers else "linear_attention"
                for layer_idx in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = remap_legacy_layer_types(self.layer_types)

        super().__post_init__(**kwargs)


__all__ = ["KimiLinearConfig"]
