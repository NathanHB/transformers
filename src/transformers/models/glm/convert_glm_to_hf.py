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
"""Convert a THUDM/glm-4-9b-chat checkpoint to the Transformers GLM format."""

import argparse
import json
import re
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from transformers import GenerationConfig, GlmConfig


LAYER_PREFIX = "transformer.encoder.layers."


def convert_config(original_config):
    """Translate the original ChatGLM configuration without retaining aliases."""
    unsupported_options = {
        "add_bias_linear": False,
        "apply_residual_connection_post_layernorm": False,
        "fp32_residual_connection": False,
        "post_layer_norm": True,
        "rmsnorm": True,
        "hidden_dropout": 0.0,
    }
    for option, expected in unsupported_options.items():
        if original_config.get(option, expected) != expected:
            raise ValueError(f"GLM conversion requires `{option}={expected}` for this checkpoint architecture.")

    num_attention_heads = original_config["num_attention_heads"]
    num_key_value_heads = (
        original_config["multi_query_group_num"]
        if original_config.get("multi_query_attention", False)
        else num_attention_heads
    )
    head_dim = original_config.get("kv_channels")
    if head_dim is None:
        head_dim = original_config["hidden_size"] // num_attention_heads

    return GlmConfig(
        vocab_size=original_config["padded_vocab_size"],
        hidden_size=original_config["hidden_size"],
        intermediate_size=original_config["ffn_hidden_size"],
        num_hidden_layers=original_config["num_layers"],
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        max_position_embeddings=original_config["seq_length"],
        rms_norm_eps=original_config["layernorm_epsilon"],
        rope_theta=10000.0 * original_config.get("rope_ratio", 1),
        partial_rotary_factor=0.5,
        attention_dropout=original_config.get("attention_dropout", 0.0),
        attention_bias=original_config.get("add_qkv_bias", False),
        use_cache=original_config.get("use_cache", True),
        tie_word_embeddings=original_config.get("tie_word_embeddings", False),
        pad_token_id=original_config.get("pad_token_id"),
        bos_token_id=original_config.get("bos_token_id"),
        eos_token_id=original_config.get("eos_token_id"),
        torch_dtype=original_config.get("torch_dtype", "float32"),
        architectures=["GlmForCausalLM"],
    )


def convert_tensor(name, tensor, config):
    """Rename one original tensor, splitting fused QKV and SwiGLU projections."""
    if name == "transformer.rotary_pos_emb.inv_freq":
        return {}
    if name == "transformer.embedding.word_embeddings.weight":
        return {"model.embed_tokens.weight": tensor}
    if name == "transformer.encoder.final_layernorm.weight":
        return {"model.norm.weight": tensor}
    if name == "transformer.output_layer.weight":
        return {"lm_head.weight": tensor}

    if not name.startswith(LAYER_PREFIX):
        raise ValueError(f"Unexpected tensor in the original checkpoint: {name}")

    layer_name = name[len(LAYER_PREFIX) :]
    match = re.match(r"(\d+)\.(.+)", layer_name)
    if match is None:
        raise ValueError(f"Unexpected layer tensor name: {name}")
    layer_idx, suffix = match.groups()
    prefix = f"model.layers.{layer_idx}"

    simple_names = {
        "input_layernorm.weight": "input_layernorm.weight",
        "post_attention_layernorm.weight": "post_attention_layernorm.weight",
        "self_attention.dense.weight": "self_attn.o_proj.weight",
        "mlp.dense_4h_to_h.weight": "mlp.down_proj.weight",
    }
    if suffix in simple_names:
        return {f"{prefix}.{simple_names[suffix]}": tensor}

    if suffix.startswith("self_attention.query_key_value."):
        projection_type = suffix.rsplit(".", 1)[-1]
        query_size = config.num_attention_heads * config.head_dim
        key_value_size = config.num_key_value_heads * config.head_dim
        expected_size = query_size + 2 * key_value_size
        if tensor.shape[0] != expected_size:
            raise ValueError(f"Unexpected fused QKV shape for {name}: {tuple(tensor.shape)}")
        query, key, value = tensor.split((query_size, key_value_size, key_value_size), dim=0)
        return {
            f"{prefix}.self_attn.q_proj.{projection_type}": query.clone(),
            f"{prefix}.self_attn.k_proj.{projection_type}": key.clone(),
            f"{prefix}.self_attn.v_proj.{projection_type}": value.clone(),
        }

    if suffix == "mlp.dense_h_to_4h.weight":
        if tensor.shape[0] != 2 * config.intermediate_size:
            raise ValueError(f"Unexpected fused SwiGLU shape for {name}: {tuple(tensor.shape)}")
        gate, up = tensor.split(config.intermediate_size, dim=0)
        return {f"{prefix}.mlp.gate_proj.weight": gate.clone(), f"{prefix}.mlp.up_proj.weight": up.clone()}

    raise ValueError(f"Unexpected tensor in the original checkpoint: {name}")


def expected_weight_names(config):
    names = {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}
    for layer_idx in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}"
        names.update(
            {
                f"{prefix}.input_layernorm.weight",
                f"{prefix}.post_attention_layernorm.weight",
                f"{prefix}.self_attn.o_proj.weight",
                f"{prefix}.self_attn.q_proj.weight",
                f"{prefix}.self_attn.k_proj.weight",
                f"{prefix}.self_attn.v_proj.weight",
                f"{prefix}.self_attn.q_proj.bias",
                f"{prefix}.self_attn.k_proj.bias",
                f"{prefix}.self_attn.v_proj.bias",
                f"{prefix}.mlp.gate_proj.weight",
                f"{prefix}.mlp.up_proj.weight",
                f"{prefix}.mlp.down_proj.weight",
            }
        )
    return names


def convert_checkpoint(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("The output directory must differ from the input directory.")
    output_dir.mkdir(parents=True, exist_ok=True)

    with (input_dir / "config.json").open() as file:
        original_config = json.load(file)
    config = convert_config(original_config)
    config.save_pretrained(output_dir)

    generation_config_path = input_dir / "generation_config.json"
    if generation_config_path.is_file():
        GenerationConfig.from_pretrained(input_dir).save_pretrained(output_dir)

    index_path = input_dir / "model.safetensors.index.json"
    if index_path.is_file():
        with index_path.open() as file:
            original_index = json.load(file)
        shard_names = list(dict.fromkeys(original_index["weight_map"].values()))
    else:
        shard_names = ["model.safetensors"]

    existing_shards = [name for name in shard_names if (input_dir / name).is_file()]
    if not existing_shards:
        print(f"Saved GLM configuration to {output_dir}; no weight files were present.")
        return
    if len(existing_shards) != len(shard_names):
        missing = sorted(set(shard_names) - set(existing_shards))
        raise FileNotFoundError(f"The checkpoint index references missing weight shards: {missing}")

    converted_weight_map = {}
    total_size = 0
    all_converted_names = set()
    for shard_name in shard_names:
        converted = {}
        with safe_open(input_dir / shard_name, framework="pt", device="cpu") as shard:
            for original_name in shard.keys():
                for name, tensor in convert_tensor(original_name, shard.get_tensor(original_name), config).items():
                    if name in converted:
                        raise ValueError(f"Duplicate converted tensor name: {name}")
                    converted[name] = tensor
                    converted_weight_map[name] = shard_name
                    total_size += tensor.numel() * tensor.element_size()
                    all_converted_names.add(name)
        if converted:
            save_file(converted, output_dir / shard_name, metadata={"format": "pt"})
        print(f"Converted {shard_name}: {len(converted)} tensors")

    missing_names = expected_weight_names(config) - all_converted_names
    unexpected_names = all_converted_names - expected_weight_names(config)
    if missing_names or unexpected_names:
        raise ValueError(
            f"Converted checkpoint does not match the GLM architecture. Missing: {sorted(missing_names)}; "
            f"unexpected: {sorted(unexpected_names)}"
        )

    if index_path.is_file():
        index = {"metadata": {"total_size": total_size}, "weight_map": converted_weight_map}
        with (output_dir / "model.safetensors.index.json").open("w") as file:
            json.dump(index, file, indent=2, sort_keys=True)
            file.write("\n")
    print(f"Saved converted GLM checkpoint to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the original ChatGLM checkpoint.")
    parser.add_argument("--output_dir", required=True, help="Directory in which to save the converted checkpoint.")
    args = parser.parse_args()
    convert_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
