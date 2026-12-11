#!/usr/bin/env python3
# Copyright 2025 The HuggingFace Team. All rights reserved.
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
"""Convert an ERNIE-4.5-MoE release directory to native Transformers format.

The tensor names and layouts already match the native implementation, so safetensors shards are copied without being
loaded into memory. A config-only input directory is supported and produces only the converted model configuration.
"""

import argparse
import json
import shutil
from pathlib import Path

from transformers import Ernie4_5_MoEConfig


def convert_config(input_dir: Path) -> Ernie4_5_MoEConfig:
    with (input_dir / "config.json").open() as file:
        source = json.load(file)

    num_attention_heads = source["num_attention_heads"]
    intermediate_size = source["intermediate_size"]
    use_bias = source.get("use_bias", False)
    config = Ernie4_5_MoEConfig(
        architectures=["Ernie4_5_MoEForCausalLM"],
        vocab_size=source["vocab_size"],
        hidden_size=source["hidden_size"],
        intermediate_size=intermediate_size,
        num_hidden_layers=source["num_hidden_layers"],
        num_attention_heads=num_attention_heads,
        num_key_value_heads=source.get("num_key_value_heads", num_attention_heads),
        hidden_act=source.get("hidden_act", "silu"),
        max_position_embeddings=source["max_position_embeddings"],
        initializer_range=source.get("initializer_range", 0.02),
        rms_norm_eps=source.get("rms_norm_eps", 1e-5),
        use_cache=source.get("use_cache", False),
        tie_word_embeddings=source.get("tie_word_embeddings", True),
        rope_theta=source.get("rope_theta", 10000.0),
        rope_scaling=source.get("rope_scaling"),
        attention_bias=use_bias,
        mlp_bias=use_bias,
        attention_dropout=source.get("attention_probs_dropout_prob", 0.0),
        residual_dropout=source.get("hidden_dropout_prob", 0.0),
        num_experts=source.get("moe_num_experts", 64),
        num_experts_per_tok=source.get("moe_k", 2),
        num_shared_experts=source.get("moe_num_shared_experts", 0),
        moe_intermediate_size=source.get("moe_intermediate_size") or intermediate_size,
        moe_layer_start_index=source.get("moe_layer_start_index", 0),
        moe_layer_interval=source.get("moe_layer_interval", 2),
        moe_layer_end_index=source.get("moe_layer_end_index"),
        moe_use_aux_free=source.get("moe_use_aux_free", False),
        moe_gate_act=source.get("moe_gate_act", "softmax"),
        num_nextn_predict_layers=source.get("num_nextn_predict_layers", 0),
        output_router_logits=False,
        pad_token_id=source.get("pad_token_id"),
        bos_token_id=source.get("bos_token_id"),
        eos_token_id=source.get("eos_token_id"),
        torch_dtype=source.get("torch_dtype"),
    )
    return config


def convert_checkpoint(input_dir: Path, output_dir: Path) -> None:
    if not (input_dir / "config.json").is_file():
        raise FileNotFoundError(f"No config.json found in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    convert_config(input_dir).save_pretrained(output_dir)

    # Copying is deliberate: conversion remains streaming and does not require host memory for the model weights.
    weight_files = list(input_dir.glob("*.safetensors"))
    if not weight_files:
        return
    for weight_file in weight_files:
        shutil.copyfile(weight_file, output_dir / weight_file.name)
    if (input_dir / "model.safetensors.index.json").is_file():
        shutil.copyfile(input_dir / "model.safetensors.index.json", output_dir / "model.safetensors.index.json")

    auxiliary_files = (
        "generation_config.json",
        "added_tokens.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "tokenization_ernie4_5.py",
    )
    for filename in auxiliary_files:
        source_file = input_dir / filename
        if source_file.is_file():
            shutil.copyfile(source_file, output_dir / filename)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Released checkpoint directory")
    parser.add_argument("--output_dir", type=Path, required=True, help="Destination for the native checkpoint")
    args = parser.parse_args()
    convert_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
