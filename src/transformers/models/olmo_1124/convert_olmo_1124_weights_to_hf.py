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
"""Convert an original OLMo 2 (November 2024) `config.yaml`/`model.pt` checkpoint."""

import argparse
import shutil
from pathlib import Path

import torch
import yaml

from transformers import Olmo1124Config, Olmo1124ForCausalLM


def _config_from_original(input_dir: Path) -> Olmo1124Config:
    with open(input_dir / "config.yaml") as f:
        checkpoint_config = yaml.safe_load(f)
    original = checkpoint_config["model"] if "model" in checkpoint_config else checkpoint_config

    expected_values = {
        "block_type": "sequential",
        "activation_type": "swiglu",
        "layer_norm_type": "rms",
        "rope": True,
        "alibi": False,
        "norm_after": True,
        "attention_layer_norm": True,
        "embedding_layer_norm": False,
        "scale_logits": False,
        "include_bias": False,
        "layer_norm_with_affine": True,
        "attention_layer_norm_with_affine": True,
        "rope_full_precision": True,
        "block_group_size": 1,
    }
    for key, expected in expected_values.items():
        value = original.get(key, expected)
        if value != expected:
            raise ValueError(f"OLMo November 2024 conversion requires `{key}={expected}`, but found `{value}`.")

    hidden_size = original["d_model"]
    num_attention_heads = original["n_heads"]
    if original.get("n_kv_heads") is not None:
        num_key_value_heads = original["n_kv_heads"]
    elif original.get("multi_query_attention", False):
        num_key_value_heads = 1
    else:
        num_key_value_heads = num_attention_heads

    if original.get("mlp_hidden_size") is not None:
        fused_intermediate_size = original["mlp_hidden_size"]
    else:
        fused_intermediate_size = hidden_size * original["mlp_ratio"]
    if fused_intermediate_size % 2 != 0:
        raise ValueError("The original SwiGLU projection must have an even output dimension.")

    return Olmo1124Config(
        vocab_size=original.get("embedding_size") or original["vocab_size"],
        hidden_size=hidden_size,
        intermediate_size=fused_intermediate_size // 2,
        num_hidden_layers=original["n_layers"],
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        hidden_act="silu",
        max_position_embeddings=original["max_sequence_length"],
        initializer_range=float(original["init_std"]),
        rms_norm_eps=float(original["layer_norm_eps"]),
        pad_token_id=original["pad_token_id"],
        bos_token_id=None,
        eos_token_id=original["eos_token_id"],
        tie_word_embeddings=original["weight_tying"],
        rope_theta=float(original["rope_theta"]),
        attention_bias=False,
        attention_dropout=float(original["attention_dropout"]),
        residual_dropout=float(original["residual_dropout"]),
        embedding_dropout=float(original["embedding_dropout"]),
        clip_qkv=float(original["clip_qkv"]) if original.get("clip_qkv") is not None else None,
    )


def _convert_state_dict(original_state, config: Olmo1124Config):
    original_state = {key.replace("_fsdp_wrapped_module.", ""): value for key, value in original_state.items()}
    converted = {}
    consumed = set()

    def copy(source, destination):
        if source not in original_state:
            raise KeyError(f"The original checkpoint is missing `{source}`.")
        converted[destination] = original_state[source]
        consumed.add(source)

    copy("transformer.wte.weight", "model.embed_tokens.weight")
    copy("transformer.ln_f.weight", "model.norm.weight")
    if "transformer.ff_out.weight" in original_state:
        copy("transformer.ff_out.weight", "lm_head.weight")
    elif config.tie_word_embeddings:
        converted["lm_head.weight"] = original_state["transformer.wte.weight"]
    else:
        raise KeyError("The original checkpoint is missing `transformer.ff_out.weight`.")

    head_dim = config.hidden_size // config.num_attention_heads
    fused_dims = [
        config.hidden_size,
        config.num_key_value_heads * head_dim,
        config.num_key_value_heads * head_dim,
    ]
    for layer_idx in range(config.num_hidden_layers):
        source_prefix = f"transformer.blocks.{layer_idx}"
        destination_prefix = f"model.layers.{layer_idx}"

        qkv_source = f"{source_prefix}.att_proj.weight"
        if qkv_source not in original_state:
            raise KeyError(f"The original checkpoint is missing `{qkv_source}`.")
        query, key, value = original_state[qkv_source].split(fused_dims, dim=0)
        converted[f"{destination_prefix}.self_attn.q_proj.weight"] = query
        converted[f"{destination_prefix}.self_attn.k_proj.weight"] = key
        converted[f"{destination_prefix}.self_attn.v_proj.weight"] = value
        consumed.add(qkv_source)

        ff_source = f"{source_prefix}.ff_proj.weight"
        if ff_source not in original_state:
            raise KeyError(f"The original checkpoint is missing `{ff_source}`.")
        up, gate = original_state[ff_source].chunk(2, dim=0)
        converted[f"{destination_prefix}.mlp.up_proj.weight"] = up
        converted[f"{destination_prefix}.mlp.gate_proj.weight"] = gate
        consumed.add(ff_source)

        copy(f"{source_prefix}.attn_out.weight", f"{destination_prefix}.self_attn.o_proj.weight")
        copy(f"{source_prefix}.ff_out.weight", f"{destination_prefix}.mlp.down_proj.weight")
        copy(f"{source_prefix}.attn_norm.weight", f"{destination_prefix}.post_attention_layernorm.weight")
        copy(f"{source_prefix}.ff_norm.weight", f"{destination_prefix}.post_feedforward_layernorm.weight")
        copy(f"{source_prefix}.q_norm.weight", f"{destination_prefix}.self_attn.q_norm.weight")
        copy(f"{source_prefix}.k_norm.weight", f"{destination_prefix}.self_attn.k_norm.weight")

    unexpected = set(original_state) - consumed
    if unexpected:
        raise ValueError(f"Unexpected weights in the original checkpoint: {sorted(unexpected)}")
    return converted


def convert_checkpoint(input_dir: Path, output_dir: Path, safe_serialization: bool = True):
    config = _config_from_original(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(output_dir)

    weights_path = input_dir / "model.pt"
    if not weights_path.is_file():
        print(f"No model.pt found; wrote only the converted configuration to {output_dir}.")
        return

    print(f"Loading original weights from {weights_path}.")
    original_state = torch.load(weights_path, map_location="cpu", weights_only=True)
    converted_state = _convert_state_dict(original_state, config)
    original_parameter_count = sum(value.numel() for value in original_state.values())

    model = Olmo1124ForCausalLM(config)
    model.load_state_dict(converted_state, strict=True)
    if sum(parameter.numel() for parameter in model.parameters()) != original_parameter_count:
        raise ValueError("The converted model's parameter count does not match the original checkpoint.")
    model.eval()
    model.save_pretrained(output_dir, safe_serialization=safe_serialization)

    for filename in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        source = input_dir / filename
        if source.is_file():
            shutil.copy2(source, output_dir / filename)
    print(f"Saved the converted OLMo November 2024 model to {output_dir}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Directory containing config.yaml and model.pt.")
    parser.add_argument("--output_dir", type=Path, required=True, help="Destination for the transformers checkpoint.")
    parser.add_argument(
        "--safe_serialization",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save weights in safetensors format (default: True).",
    )
    args = parser.parse_args()
    convert_checkpoint(args.input_dir, args.output_dir, args.safe_serialization)


if __name__ == "__main__":
    main()
