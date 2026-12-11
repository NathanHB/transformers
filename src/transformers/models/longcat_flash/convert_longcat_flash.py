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
"""Convert a released LongCat-Flash checkpoint to the native Transformers format.

The released and native implementations use identical tensor names and layouts. Conversion only needs to replace the
remote-code configuration with a native one and copy any safetensors files that are present.
"""

import argparse
import json
import shutil
from pathlib import Path

from transformers import LongcatFlashConfig


def convert_longcat_flash_checkpoint(input_dir: str, output_dir: str) -> None:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with (input_path / "config.json").open() as config_file:
        config_dict = json.load(config_file)
    config_dict.pop("auto_map", None)
    for original_name, native_name in {
        "num_layers": "num_hidden_layers",
        "ffn_hidden_size": "intermediate_size",
        "expert_ffn_hidden_size": "moe_intermediate_size",
        "moe_topk": "num_experts_per_tok",
    }.items():
        if original_name in config_dict:
            config_dict[native_name] = config_dict.pop(original_name)
    config_dict["model_type"] = LongcatFlashConfig.model_type
    config_dict["architectures"] = ["LongcatFlashForCausalLM"]
    config = LongcatFlashConfig.from_dict(config_dict)
    config.save_pretrained(output_path)

    weight_files = list(input_path.glob("*.safetensors"))
    index_file = input_path / "model.safetensors.index.json"
    if not weight_files:
        return

    for weight_file in weight_files:
        shutil.copy2(weight_file, output_path / weight_file.name)
    generation_config_file = input_path / "generation_config.json"
    if generation_config_file.exists():
        shutil.copy2(generation_config_file, output_path / generation_config_file.name)
    if index_file.exists():
        shutil.copy2(index_file, output_path / index_file.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the released checkpoint")
    parser.add_argument("--output_dir", required=True, help="Directory in which to save the converted checkpoint")
    args = parser.parse_args()
    convert_longcat_flash_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
