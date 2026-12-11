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
"""Kimi Linear model configuration."""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...utils import auto_docstring


@auto_docstring(checkpoint="moonshotai/Kimi-Linear-48B-A3B-Instruct")
@strict
class KimiLinearConfig(PreTrainedConfig):
    r"""
    linear_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each head in the Kimi delta attention layers.
    linear_num_heads (`int`, *optional*, defaults to 32):
        Number of heads in the Kimi delta attention layers.
    linear_conv_kernel_dim (`int`, *optional*, defaults to 4):
        Kernel size of the short convolutions in the Kimi delta attention layers.
    layer_types (`list[str]`, *optional*):
        Per-layer token-mixer types, either `"linear_attention"` or `"full_attention"`.
    kv_lora_rank (`int`, *optional*, defaults to 512):
        Rank of the compressed key-value latent in full-attention layers.
    qk_nope_head_dim (`int`, *optional*, defaults to 128):
        Dimension of the non-positional query and key components.
    qk_rope_head_dim (`int`, *optional*, defaults to 64):
        Dimension of the additional query and shared-key components. Despite the historical name, the released
        architecture does not apply rotary embeddings to these components.
    v_head_dim (`int`, *optional*, defaults to 128):
        Dimension of each value head.
    moe_intermediate_size (`int`, *optional*, defaults to 1024):
        Intermediate size of each routed expert.
    num_experts (`int`, *optional*, defaults to 256):
        Number of routed experts.
    num_experts_per_tok (`int`, *optional*, defaults to 8):
        Number of experts selected for each token.
    n_shared_experts (`int`, *optional*, defaults to 1):
        Number of shared experts, expressed as a multiple of `moe_intermediate_size`.
    n_group (`int`, *optional*, defaults to 1):
        Number of routed-expert groups.
    topk_group (`int`, *optional*, defaults to 1):
        Number of groups selected for each token.
    norm_topk_prob (`bool`, *optional*, defaults to `True`):
        Whether to renormalize selected routing weights to sum to one.
    moe_router_activation_func (`str`, *optional*, defaults to `"sigmoid"`):
        Activation used to compute routing scores, either `"sigmoid"` or `"softmax"`.
    routed_scaling_factor (`float`, *optional*, defaults to 2.446):
        Scaling factor applied to selected routing weights.
    first_k_dense_replace (`int`, *optional*, defaults to 1):
        Number of initial decoder layers using a dense MLP.
    moe_layer_freq (`int`, *optional*, defaults to 1):
        Frequency of MoE decoder layers after the initial dense layers.

    ```python
    >>> from transformers import KimiLinearConfig, KimiLinearModel

    >>> configuration = KimiLinearConfig()
    >>> model = KimiLinearModel(configuration)
    >>> configuration = model.config
    ```
    """

    model_type = "kimi_linear"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {"num_local_experts": "num_experts"}

    base_model_tp_plan = {
        "layers.*.self_attn.q_proj": "colwise",
        "layers.*.self_attn.kv_a_proj_with_mqa": "mla_kv_a_proj",
        "layers.*.self_attn.kv_b_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.block_sparse_moe.experts.gate_up_proj": "packed_colwise",
        "layers.*.block_sparse_moe.experts.down_proj": "rowwise",
        "layers.*.block_sparse_moe.experts": "moe_tp_experts",
        "layers.*.block_sparse_moe.shared_experts.gate_proj": "colwise",
        "layers.*.block_sparse_moe.shared_experts.up_proj": "colwise",
        "layers.*.block_sparse_moe.shared_experts.down_proj": "rowwise",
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
        "layers.*.block_sparse_moe.gate": "ep_router",
        "layers.*.block_sparse_moe.experts.gate_up_proj": "grouped_gemm",
        "layers.*.block_sparse_moe.experts.down_proj": "grouped_gemm",
        "layers.*.block_sparse_moe.experts": "moe_tp_experts",
    }

    vocab_size: int = 163840
    hidden_size: int = 2304
    intermediate_size: int = 9216
    num_hidden_layers: int = 27
    num_attention_heads: int = 32
    num_key_value_heads: int = 32
    hidden_act: str = "silu"
    max_position_embeddings: int = 1048576
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    tie_word_embeddings: bool = False
    attention_dropout: float = 0.0
    pad_token_id: int | None = 163839
    bos_token_id: int | None = 163584
    eos_token_id: int | list[int] | None = 163586

    linear_head_dim: int = 128
    linear_num_heads: int = 32
    linear_conv_kernel_dim: int = 4
    layer_types: list[str] | None = None

    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128

    moe_intermediate_size: int = 1024
    num_experts: int = 256
    num_experts_per_tok: int = 8
    n_shared_experts: int = 1
    n_group: int = 1
    topk_group: int = 1
    norm_topk_prob: bool = True
    moe_router_activation_func: str = "sigmoid"
    routed_scaling_factor: float = 2.446
    first_k_dense_replace: int = 1
    moe_layer_freq: int = 1

    def __post_init__(self, **kwargs):
        # Consume the released remote-code config without retaining duplicate or unused fields.
        linear_attn_config = kwargs.pop("linear_attn_config", None)
        if linear_attn_config is not None:
            self.linear_head_dim = linear_attn_config["head_dim"]
            self.linear_num_heads = linear_attn_config["num_heads"]
            self.linear_conv_kernel_dim = linear_attn_config["short_conv_kernel_size"]
            if self.layer_types is None:
                kda_layers = set(linear_attn_config["kda_layers"])
                self.layer_types = [
                    "linear_attention" if layer_idx + 1 in kda_layers else "full_attention"
                    for layer_idx in range(self.num_hidden_layers)
                ]
        if self.layer_types is None:
            self.layer_types = ["full_attention"] * self.num_hidden_layers

        legacy_names = {
            "num_experts_per_token": "num_experts_per_tok",
            "num_expert_group": "n_group",
            "num_shared_experts": "n_shared_experts",
            "moe_renormalize": "norm_topk_prob",
        }
        for old_name, new_name in legacy_names.items():
            if (value := kwargs.pop(old_name, None)) is not None:
                setattr(self, new_name, value)

        q_lora_rank = kwargs.pop("q_lora_rank", None)
        if q_lora_rank is not None:
            raise ValueError("Kimi Linear only supports a direct query projection (`q_lora_rank=None`).")
        if not kwargs.pop("mla_use_nope", True):
            raise ValueError("Kimi Linear requires `mla_use_nope=True`.")
        for unused_name in (
            "head_dim",
            "model_max_length",
            "num_nextn_predict_layers",
            "rope_scaling",
            "rope_theta",
            "use_grouped_topk",
        ):
            kwargs.pop(unused_name, None)

        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.moe_router_activation_func not in ("sigmoid", "softmax"):
            raise ValueError("`moe_router_activation_func` must be either 'sigmoid' or 'softmax'.")
        # Each delta layer has independent Q, K, and V short-convolution states.
        self.number_of_conv_states = 3
        super().__post_init__(**kwargs)


__all__ = ["KimiLinearConfig"]
