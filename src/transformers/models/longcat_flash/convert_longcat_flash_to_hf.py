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
"""Convert a LongCat-Flash-Chat Hub checkpoint to a native Transformers checkpoint.

The released tensors already use the native module layout. Conversion only removes the remote-code `auto_map` from the
configuration and copies the tensors and tokenizer files without changing them.
"""

import argparse
import json
import shutil
from pathlib import Path

from transformers import LongcatFlashConfig


CONFIG_KEY_MAPPING = {
    "ffn_hidden_size": "intermediate_size",
    "expert_ffn_hidden_size": "moe_intermediate_size",
    "num_layers": "num_hidden_layers",
    "moe_topk": "num_experts_per_tok",
}
UNUSED_CONFIG_KEYS = ("auto_map", "attention_method", "mla_scale_q_lora", "mla_scale_kv_lora", "norm_topk_prob")

TOKENIZER_AND_GENERATION_FILES = (
    "generation_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def convert_longcat_flash_checkpoint(input_dir: str, output_dir: str) -> None:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with (input_dir / "config.json").open() as f:
        config_dict = json.load(f)
    for original_key, native_key in CONFIG_KEY_MAPPING.items():
        if original_key in config_dict:
            value = config_dict.pop(original_key)
            config_dict.setdefault(native_key, value)
    for key in UNUSED_CONFIG_KEYS:
        config_dict.pop(key, None)
    config_dict.setdefault("num_key_value_heads", config_dict["num_attention_heads"])
    config = LongcatFlashConfig.from_dict(config_dict)
    config.save_pretrained(output_dir)

    weight_files = list(input_dir.glob("*.safetensors"))
    if not weight_files:
        return

    for weight_file in weight_files:
        shutil.copy2(weight_file, output_dir / weight_file.name)
    if (input_dir / "model.safetensors.index.json").exists():
        shutil.copy2(input_dir / "model.safetensors.index.json", output_dir / "model.safetensors.index.json")
    for filename in TOKENIZER_AND_GENERATION_FILES:
        if (input_dir / filename).exists():
            shutil.copy2(input_dir / filename, output_dir / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input_dir", required=True, help="Directory containing the released LongCat-Flash checkpoint"
    )
    parser.add_argument("--output_dir", required=True, help="Directory in which to save the native checkpoint")
    args = parser.parse_args()
    convert_longcat_flash_checkpoint(args.input_dir, args.output_dir)
