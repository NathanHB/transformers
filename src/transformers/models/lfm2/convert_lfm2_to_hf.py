# coding=utf-8
# Copyright 2025 Liquid AI and the HuggingFace Inc. team. All rights reserved.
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
"""Convert an original LFM2 Hub checkpoint to the native Transformers layout."""

import argparse
import json
import re
from pathlib import Path

from safetensors.torch import load_file, save_file

from transformers import Lfm2Config


STATE_DICT_MAPPING = {
    r"^model\.embedding_norm\.weight$": "model.norm.weight",
    r"^model\.embed_tokens\.weight$": "model.embed_tokens.weight",
    r"^lm_head\.weight$": "lm_head.weight",
    r"^model\.layers\.(\d+)\.operator_norm\.weight$": r"model.layers.\1.input_layernorm.weight",
    r"^model\.layers\.(\d+)\.ffn_norm\.weight$": r"model.layers.\1.post_attention_layernorm.weight",
    r"^model\.layers\.(\d+)\.feed_forward\.w1\.weight$": r"model.layers.\1.mlp.gate_proj.weight",
    r"^model\.layers\.(\d+)\.feed_forward\.w3\.weight$": r"model.layers.\1.mlp.up_proj.weight",
    r"^model\.layers\.(\d+)\.feed_forward\.w2\.weight$": r"model.layers.\1.mlp.down_proj.weight",
    r"^model\.layers\.(\d+)\.self_attn\.q_layernorm\.weight$": r"model.layers.\1.self_attn.q_norm.weight",
    r"^model\.layers\.(\d+)\.self_attn\.k_layernorm\.weight$": r"model.layers.\1.self_attn.k_norm.weight",
    r"^model\.layers\.(\d+)\.self_attn\.out_proj\.weight$": r"model.layers.\1.self_attn.o_proj.weight",
    r"^model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj)\.weight$": r"model.layers.\1.self_attn.\2.weight",
    r"^model\.layers\.(\d+)\.conv\.(conv|in_proj|out_proj)\.(weight|bias)$": r"model.layers.\1.conv.\2.\3",
}


def map_old_key_to_new(old_key: str) -> str:
    for pattern, replacement in STATE_DICT_MAPPING.items():
        new_key, num_replacements = re.subn(pattern, replacement, old_key)
        if num_replacements:
            return new_key
    raise ValueError(f"Unexpected LFM2 checkpoint key: {old_key}")


def convert_state_dict(original_state_dict):
    return {map_old_key_to_new(key): value for key, value in original_state_dict.items()}


def convert_config(original_config: dict) -> Lfm2Config:
    hidden_size = original_config.get("hidden_size", 2560)
    num_hidden_layers = original_config.get("num_hidden_layers", 32)
    full_attn_idxs = original_config.get("full_attn_idxs") or []

    intermediate_size = original_config.get("block_ff_dim", 12288)
    if original_config.get("block_auto_adjust_ff_dim", True):
        intermediate_size = int(2 * intermediate_size / 3)
        multiplier = original_config.get("block_ffn_dim_multiplier", 1.0)
        if multiplier is not None:
            intermediate_size = int(multiplier * intermediate_size)
        multiple_of = original_config.get("block_multiple_of", 256)
        intermediate_size = multiple_of * ((intermediate_size + multiple_of - 1) // multiple_of)

    return Lfm2Config(
        vocab_size=original_config.get("vocab_size", 65536),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=original_config.get("num_attention_heads", 32),
        num_key_value_heads=original_config.get("num_key_value_heads", 8),
        max_position_embeddings=original_config.get("max_position_embeddings", 128000),
        initializer_range=original_config.get("initializer_range", 0.02),
        rms_norm_eps=original_config.get("norm_eps", 1e-5),
        use_cache=original_config.get("use_cache", True),
        pad_token_id=original_config.get("pad_token_id", 0),
        bos_token_id=original_config.get("bos_token_id", 1),
        eos_token_id=original_config.get("eos_token_id", 2),
        tie_word_embeddings=original_config.get("tie_word_embeddings", original_config.get("tie_embedding", True)),
        rope_theta=original_config.get("rope_theta", original_config.get("theta", 1000000.0)),
        rope_scaling=original_config.get("rope_scaling"),
        conv_dim=original_config.get("conv_dim", 2560),
        conv_kernel_size=original_config.get("conv_L_cache", 3),
        conv_bias=original_config.get("conv_bias", False),
        layer_types=["full_attention" if i in full_attn_idxs else "conv" for i in range(num_hidden_layers)],
        torch_dtype=original_config.get("torch_dtype"),
    )


def convert_lfm2_checkpoint(input_dir: str, output_dir: str):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (input_dir / "config.json").open() as file:
        original_config = json.load(file)
    config = convert_config(original_config)
    config.save_pretrained(output_dir)

    weight_files = sorted(input_dir.glob("*.safetensors"))
    if not weight_files:
        return

    weight_map = {}
    total_size = 0
    for weight_file in weight_files:
        converted_state_dict = convert_state_dict(load_file(weight_file))
        save_file(converted_state_dict, output_dir / weight_file.name, metadata={"format": "pt"})
        for key, value in converted_state_dict.items():
            weight_map[key] = weight_file.name
            total_size += value.numel() * value.element_size()

    if len(weight_files) > 1 or (input_dir / "model.safetensors.index.json").exists():
        with (output_dir / "model.safetensors.index.json").open("w") as file:
            json.dump({"metadata": {"total_size": total_size}, "weight_map": weight_map}, file, indent=2)
            file.write("\n")

    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
    ):
        source = input_dir / filename
        if source.exists():
            (output_dir / filename).write_bytes(source.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the original LFM2 checkpoint.")
    parser.add_argument("--output_dir", required=True, help="Directory in which to save the converted checkpoint.")
    args = parser.parse_args()
    convert_lfm2_checkpoint(args.input_dir, args.output_dir)
