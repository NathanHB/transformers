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
"""Convert a released MiniMax-Text-01 checkpoint to the native Transformers format.

The released tensors already use the layout of the native implementation. Conversion translates the configuration and
strictly validates every tensor name and shape. It can also be run on a config-only directory, in which case only the
converted configuration is written.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file

from transformers import MiniMaxConfig, MiniMaxForCausalLM


_TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
]


def _convert_config(input_dir: Path) -> MiniMaxConfig:
    with (input_dir / "config.json").open() as file:
        source = json.load(file)

    config = MiniMaxConfig.from_dict(source)
    config.architectures = ["MiniMaxForCausalLM"]
    return config


def convert_checkpoint(input_dir: str, output_dir: str):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = _convert_config(input_dir)
    config.save_pretrained(output_dir)
    checkpoint_files = sorted(input_dir.glob("*.safetensors"))
    if not checkpoint_files:
        print(f"No safetensors found in {input_dir}; wrote the converted config only.")
        return

    for filename in _TOKENIZER_FILES:
        source_file = input_dir / filename
        if source_file.is_file() and source_file.resolve() != (output_dir / filename).resolve():
            shutil.copy2(source_file, output_dir / filename)

    state_dict = {}
    for checkpoint_file in checkpoint_files:
        shard = load_file(checkpoint_file, device="cpu")
        duplicate_keys = set(state_dict).intersection(shard)
        if duplicate_keys:
            raise ValueError(f"Duplicate tensor names across checkpoint shards: {sorted(duplicate_keys)}")
        state_dict.update(shard)

    with torch.device("meta"):
        model = MiniMaxForCausalLM(config)
    # Strict loading rejects missing, unexpected, and shape-mismatched checkpoint tensors.
    model.load_state_dict(state_dict, strict=True, assign=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    print(f"Converted MiniMax checkpoint saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the released config and safetensors.")
    parser.add_argument("--output_dir", required=True, help="Directory in which to write the native checkpoint.")
    args = parser.parse_args()
    convert_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
