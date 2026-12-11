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
"""Convert a released CWM checkpoint to the dedicated CWM model type.

The released checkpoint already uses the Hugging Face Llama weight layout. Conversion therefore only updates the
configuration and copies the checkpoint files without deserializing the weights.
"""

import argparse
import json
import shutil
from pathlib import Path


def convert_cwm_checkpoint(input_dir: str, output_dir: str) -> None:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    with (input_path / "config.json").open() as f:
        config = json.load(f)

    config["model_type"] = "cwm"
    config["architectures"] = ["CwmForCausalLM"]
    config.pop("pretraining_tp", None)

    output_path.mkdir(parents=True, exist_ok=True)
    for source in input_path.iterdir():
        if source.is_file() and source.name != "config.json":
            shutil.copy2(source, output_path / source.name)
    with (output_path / "config.json").open("w") as f:
        json.dump(config, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the released CWM checkpoint")
    parser.add_argument("--output_dir", required=True, help="Directory in which to save the converted checkpoint")
    args = parser.parse_args()
    convert_cwm_checkpoint(args.input_dir, args.output_dir)
