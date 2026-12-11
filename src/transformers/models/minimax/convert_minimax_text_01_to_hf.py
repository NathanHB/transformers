# coding=utf-8
# Copyright 2025 MiniMax AI and The HuggingFace Inc. team. All rights reserved.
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
"""Convert a released MiniMax-Text-01 Hub checkpoint to ``model_type=minimax``.

The released tensor names already describe the modules used by the Transformers
implementation, so tensors and shard indexes can be copied without a numerical
or layout conversion. In particular, this script does not need to read the
weights and therefore also works with a directory containing only config.json.
"""

import argparse
import json
import shutil
from pathlib import Path


def convert_minimax_text_01_checkpoint(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    with (input_dir / "config.json").open("r", encoding="utf-8") as f:
        config = json.load(f)

    config["model_type"] = "minimax"
    config["architectures"] = ["MiniMaxForCausalLM"]
    # The remote-code mapping would make AutoConfig bypass the native classes.
    config.pop("auto_map", None)
    # This remote-config field is unused by the original modeling code.
    config.pop("shared_moe_mode", None)

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
        f.write("\n")

    weight_files = [path for path in input_dir.iterdir() if path.is_file() and path.suffix in (".safetensors", ".bin")]
    if not weight_files:
        return

    # Copy tokenizer/generation metadata when available, but never copy the
    # remote Python implementation into the converted checkpoint.
    for path in input_dir.iterdir():
        if not path.is_file() or path.name == "config.json" or path.suffix == ".py":
            continue
        shutil.copy2(path, output_dir / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the released checkpoint")
    parser.add_argument("--output_dir", required=True, help="Directory in which to write the native checkpoint")
    args = parser.parse_args()
    convert_minimax_text_01_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
