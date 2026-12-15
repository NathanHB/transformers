# Copyright 2025 Tencent Youtu Lab and the HuggingFace Inc. team. All rights reserved.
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
"""Convert a released Youtu-LLM checkpoint to the native Transformers format."""

import argparse
import json
import shutil
from pathlib import Path

from transformers import YoutuConfig


_CONFIG_KEYS = (
    "architectures",
    "attention_bias",
    "attention_dropout",
    "bos_token_id",
    "embedding_initializer_range",
    "eos_token_id",
    "hidden_act",
    "hidden_size",
    "initializer_range",
    "intermediate_size",
    "kv_lora_rank",
    "max_position_embeddings",
    "mlp_bias",
    "num_attention_heads",
    "num_hidden_layers",
    "num_key_value_heads",
    "pad_token_id",
    "q_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "rms_norm_eps",
    "rope_interleave",
    "tie_word_embeddings",
    "use_cache",
    "v_head_dim",
    "vocab_size",
)


def convert_youtu_checkpoint(input_dir: str, output_dir: str) -> None:
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    with (input_path / "config.json").open() as file:
        original_config = json.load(file)

    config_kwargs = {key: original_config[key] for key in _CONFIG_KEYS if key in original_config}
    config_kwargs["rope_parameters"] = original_config.get("rope_scaling")
    if "rope_theta" in original_config:
        config_kwargs["rope_theta"] = original_config["rope_theta"]
    if "torch_dtype" in original_config or "dtype" in original_config:
        config_kwargs["dtype"] = original_config.get("dtype", original_config.get("torch_dtype"))

    output_path.mkdir(parents=True, exist_ok=True)
    YoutuConfig(**config_kwargs).save_pretrained(output_path)

    # The native implementation deliberately keeps the released module names and tensor layouts.
    checkpoint_files = sorted(input_path.glob("*.safetensors"))
    for checkpoint_file in checkpoint_files:
        shutil.copy2(checkpoint_file, output_path / checkpoint_file.name)
    index_file = input_path / "model.safetensors.index.json"
    if index_file.exists():
        shutil.copy2(index_file, output_path / index_file.name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the released Youtu checkpoint")
    parser.add_argument("--output_dir", required=True, help="Directory in which to save the converted checkpoint")
    args = parser.parse_args()
    convert_youtu_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
