# Copyright 2026 NAVER Corp. and the HuggingFace Inc. team. All rights reserved.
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
"""Convert a released HyperCLOVAX checkpoint to a native Transformers checkpoint.

The released tensor names and layouts already match the native implementation. This
utility normalizes the configuration and copies the tensors without materializing the
model, so it also works for the full-size sharded checkpoint.
"""

import argparse
import shutil
from pathlib import Path

from transformers import HyperCLOVAXConfig


TOKENIZER_FILES = (
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)


def convert_hyperclovax_checkpoint(input_dir: str, output_dir: str) -> None:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    config = HyperCLOVAXConfig.from_pretrained(input_path)
    config.architectures = ["HyperCLOVAXForCausalLM"]
    config.save_pretrained(output_path)

    weight_files = sorted(input_path.glob("*.safetensors"))
    if not weight_files:
        return

    for weight_file in weight_files:
        shutil.copy2(weight_file, output_path / weight_file.name)

    weight_index = input_path / "model.safetensors.index.json"
    if weight_index.is_file():
        shutil.copy2(weight_index, output_path / weight_index.name)

    for filename in TOKENIZER_FILES:
        source_file = input_path / filename
        if source_file.is_file():
            shutil.copy2(source_file, output_path / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the released checkpoint.")
    parser.add_argument("--output_dir", required=True, help="Directory in which to write the native checkpoint.")
    args = parser.parse_args()
    convert_hyperclovax_checkpoint(args.input_dir, args.output_dir)
