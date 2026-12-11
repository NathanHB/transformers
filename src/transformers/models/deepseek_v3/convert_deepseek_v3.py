# coding=utf-8
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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
"""Convert a released DeepSeek-V3 checkpoint to the native Transformers format.

The decoder weights already use the native names. Conversion removes the unused next-token-prediction layer and FP8
scale tensors, dequantizing FP8 weights when necessary. It also works with a config-only checkpoint directory.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from transformers import DeepseekV3Config


_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.")


def _dequantize_weight(weight, scale, block_size=128, dtype=torch.bfloat16):
    """CPU equivalent of the released FP8 block-dequantization kernel."""
    if weight.ndim != 2 or scale.ndim != 2:
        raise ValueError(f"Expected a 2D FP8 weight and scale, got {weight.shape} and {scale.shape}")
    rows, columns = weight.shape
    block_rows = (rows + block_size - 1) // block_size
    block_columns = (columns + block_size - 1) // block_size
    if scale.shape != (block_rows, block_columns):
        raise ValueError(
            f"Scale shape {scale.shape} does not match weight shape {weight.shape} with block size {block_size}"
        )
    padded = F.pad(weight.float(), (0, block_columns * block_size - columns, 0, block_rows * block_size - rows))
    blocks = padded.view(block_rows, block_size, block_columns, block_size).permute(0, 2, 1, 3)
    blocks = blocks * scale.float()[:, :, None, None]
    dequantized = blocks.permute(0, 2, 1, 3).reshape(block_rows * block_size, block_columns * block_size)
    return dequantized[:rows, :columns].contiguous().to(dtype)


def convert_deepseek_v3_checkpoint(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(input_dir / "config.json") as file:
        original_config = json.load(file)
    config = DeepseekV3Config.from_pretrained(input_dir)
    config.architectures = ["DeepseekV3ForCausalLM"]
    # Native code replaces the released remote-code mapping. All one-byte weights are dequantized below.
    for attribute in ("auto_map", "quantization_config"):
        if hasattr(config, attribute):
            delattr(config, attribute)
    config.save_pretrained(output_dir)

    # The released repository can be downloaded without its large tensor shards.
    if not any(input_dir.glob("*.safetensors")):
        return

    index_path = input_dir / "model.safetensors.index.json"
    if index_path.exists():
        with open(index_path) as file:
            weight_map = json.load(file)["weight_map"]
    else:
        weight_map = {}
        for shard_path in sorted(input_dir.glob("*.safetensors")):
            with safe_open(shard_path, framework="pt", device="cpu") as shard:
                for key in shard.keys():
                    weight_map[key] = shard_path.name

    if not weight_map:
        return

    output_dtype = getattr(torch, original_config.get("torch_dtype", "bfloat16"))
    readers = {}

    def get_tensor(key):
        shard_name = weight_map[key]
        if shard_name not in readers:
            readers[shard_name] = safe_open(input_dir / shard_name, framework="pt", device="cpu")
        return readers[shard_name].get_tensor(key)

    converted_weight_map = {}
    total_size = 0
    shard_names = sorted(set(weight_map.values()))
    for shard_name in shard_names:
        converted = {}
        with safe_open(input_dir / shard_name, framework="pt", device="cpu") as shard:
            shard_keys = list(shard.keys())
        for key in shard_keys:
            layer_match = _LAYER_RE.match(key)
            if layer_match is not None and int(layer_match.group(1)) >= config.num_hidden_layers:
                continue
            if key.endswith("_scale_inv"):
                continue
            weight = get_tensor(key)
            scale_key = f"{key}_scale_inv"
            if weight.element_size() == 1 and scale_key in weight_map:
                weight = _dequantize_weight(weight, get_tensor(scale_key), dtype=output_dtype)
            converted[key] = weight
            converted_weight_map[key] = shard_name
            total_size += weight.numel() * weight.element_size()
        if converted:
            output_shard_name = shard_name if index_path.exists() or len(shard_names) > 1 else "model.safetensors"
            save_file(converted, output_dir / output_shard_name, metadata={"format": "pt"})

    readers.clear()

    if index_path.exists() or len(shard_names) > 1:
        with open(output_dir / "model.safetensors.index.json", "w") as file:
            json.dump({"metadata": {"total_size": total_size}, "weight_map": converted_weight_map}, file, indent=2)

    for pattern in ("tokenizer*", "special_tokens_map.json", "generation_config.json"):
        for source in input_dir.glob(pattern):
            if source.is_file() and source.parent != output_dir:
                shutil.copyfile(source, output_dir / source.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Released DeepSeek-V3 checkpoint directory")
    parser.add_argument("--output_dir", required=True, help="Directory for the converted native checkpoint")
    args = parser.parse_args()
    convert_deepseek_v3_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
