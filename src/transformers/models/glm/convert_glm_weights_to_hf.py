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
"""Convert a THUDM GLM-4 checkpoint (model_type ``chatglm``) to the Transformers GLM format."""

import argparse
import json
import shutil
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file

from transformers.models.glm.configuration_glm import GlmConfig


WEIGHT_NAME_MAP = {
    "transformer.embedding.word_embeddings.weight": "model.embed_tokens.weight",
    "transformer.encoder.final_layernorm.weight": "model.norm.weight",
    "transformer.output_layer.weight": "lm_head.weight",
    "transformer.rotary_pos_emb.inv_freq": "model.rotary_emb.inv_freq",
}


def convert_weight_name(name):
    if name in WEIGHT_NAME_MAP:
        return WEIGHT_NAME_MAP[name]
    prefix = "transformer.encoder.layers."
    if name.startswith(prefix):
        layer_name = name[len(prefix) :]
        replacements = (
            (".self_attention.query_key_value.", ".self_attn.qkv_proj."),
            (".self_attention.dense.", ".self_attn.o_proj."),
            (".mlp.dense_h_to_4h.", ".mlp.gate_up_proj."),
            (".mlp.dense_4h_to_h.", ".mlp.down_proj."),
        )
        for old, new in replacements:
            layer_name = layer_name.replace(old, new)
        return "model.layers." + layer_name
    raise ValueError(f"Unexpected weight in the GLM-4 checkpoint: {name}")


def convert_config(original_config):
    unsupported_settings = {
        "add_bias_linear": False,
        "add_qkv_bias": True,
        "apply_query_key_layer_scaling": True,
        "apply_residual_connection_post_layernorm": False,
        "attention_softmax_in_fp32": True,
        "fp32_residual_connection": False,
        "hidden_dropout": 0.0,
        "post_layer_norm": True,
        "rmsnorm": True,
    }
    for name, expected in unsupported_settings.items():
        value = original_config.get(name, expected)
        if value != expected:
            raise ValueError(f"The GLM converter does not support {name}={value!r}; expected {expected!r}.")

    num_attention_heads = original_config["num_attention_heads"]
    num_key_value_heads = (
        original_config["multi_query_group_num"]
        if original_config.get("multi_query_attention", False)
        else num_attention_heads
    )
    config = GlmConfig(
        vocab_size=original_config["padded_vocab_size"],
        hidden_size=original_config["hidden_size"],
        intermediate_size=original_config["ffn_hidden_size"],
        num_hidden_layers=original_config.get("num_layers", original_config.get("num_hidden_layers")),
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=original_config.get("kv_channels", original_config["hidden_size"] // num_attention_heads),
        max_position_embeddings=original_config["seq_length"],
        rms_norm_eps=original_config["layernorm_epsilon"],
        rope_theta=10000 * original_config.get("rope_ratio", 1),
        attention_dropout=original_config.get("attention_dropout", 0.0),
        use_cache=original_config.get("use_cache", True),
        tie_word_embeddings=original_config.get("tie_word_embeddings", False),
        pad_token_id=original_config.get("pad_token_id"),
        bos_token_id=original_config.get("bos_token_id"),
        eos_token_id=original_config.get("eos_token_id"),
        torch_dtype=original_config.get("torch_dtype", "float32"),
    )
    config.architectures = ["GlmForCausalLM"]
    return config


def convert_checkpoint(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (input_dir / "config.json").open() as file:
        original_config = json.load(file)
    if original_config.get("model_type") != "chatglm":
        raise ValueError(f"Expected a chatglm checkpoint, got model_type={original_config.get('model_type')!r}.")
    convert_config(original_config).save_pretrained(output_dir)

    index_path = input_dir / "model.safetensors.index.json"
    single_file_path = input_dir / "model.safetensors"
    if not index_path.exists() and not single_file_path.exists():
        return

    if index_path.exists():
        with index_path.open() as file:
            index = json.load(file)
        weight_map = index["weight_map"]
        shard_names = sorted(set(weight_map.values()))
    else:
        shard_names = [single_file_path.name]
        weight_map = None

    # The released Hub repository can be downloaded without its large weight shards while retaining the index.
    if all(not (input_dir / shard_name).exists() for shard_name in shard_names):
        return

    converted_weight_map = {}
    for shard_name in shard_names:
        converted_weights = {}
        with safe_open(str(input_dir / shard_name), framework="pt", device="cpu") as shard:
            for original_name in shard.keys():
                converted_name = convert_weight_name(original_name)
                converted_weights[converted_name] = shard.get_tensor(original_name)
                if weight_map is not None:
                    converted_weight_map[converted_name] = shard_name
        save_file(converted_weights, str(output_dir / shard_name), metadata={"format": "pt"})

    if weight_map is not None:
        converted_index = {"metadata": index.get("metadata", {}), "weight_map": converted_weight_map}
        with (output_dir / index_path.name).open("w") as file:
            json.dump(converted_index, file, indent=2)
            file.write("\n")

    for filename in ("generation_config.json", "tokenizer.model", "tokenizer_config.json", "tokenization_chatglm.py"):
        source = input_dir / filename
        if source.exists():
            shutil.copyfile(source, output_dir / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the released chatglm checkpoint.")
    parser.add_argument("--output_dir", required=True, help="Directory in which to write the converted checkpoint.")
    args = parser.parse_args()
    convert_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
