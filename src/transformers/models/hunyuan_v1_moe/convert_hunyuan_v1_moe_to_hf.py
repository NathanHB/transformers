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
"""Convert a released Hunyuan-A13B checkpoint to the native Transformers format."""

import argparse
import json
import shutil
from pathlib import Path

from transformers import HunYuanMoEV1Config


def _first(value):
    return value[0] if isinstance(value, list) else value


def convert_checkpoint(input_dir: str, output_dir: str):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    with (input_dir / "config.json").open() as file:
        original = json.load(file)

    rope_scaling = original.get("rope_scaling")
    if rope_scaling is not None:
        rope_scaling = {"rope_type": rope_scaling.get("rope_type", rope_scaling.get("type"))}
        if original["rope_scaling"].get("alpha") is not None:
            rope_scaling["alpha"] = original["rope_scaling"]["alpha"]

    config = HunYuanMoEV1Config(
        vocab_size=original["vocab_size"],
        hidden_size=original["hidden_size"],
        intermediate_size=original["intermediate_size"],
        num_hidden_layers=original["num_hidden_layers"],
        num_attention_heads=original["num_attention_heads"],
        num_key_value_heads=original["num_key_value_heads"],
        head_dim=original["hidden_size"] // original["num_attention_heads"],
        hidden_act=original["hidden_act"],
        max_position_embeddings=original["max_position_embeddings"],
        initializer_range=original["initializer_range"],
        rms_norm_eps=original["rms_norm_eps"],
        use_cache=original["use_cache"],
        tie_word_embeddings=original["tie_word_embeddings"],
        rope_theta=original["rope_theta"],
        rope_scaling=rope_scaling,
        attention_bias=original["attention_bias"],
        attention_dropout=original["attention_dropout"],
        num_experts=original["num_experts"],
        num_experts_per_tok=_first(original["moe_topk"]),
        n_shared_experts=_first(original["num_shared_expert"]),
        pad_token_id=original.get("pad_token_id"),
        bos_token_id=original.get("bos_token_id"),
        eos_token_id=original.get("eos_token_id"),
        torch_dtype=original.get("torch_dtype", original.get("dtype")),
        architectures=["HunYuanMoEV1ForCausalLM"],
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(output_dir)

    weight_files = list(input_dir.glob("*.safetensors"))
    for weight_file in weight_files:
        shutil.copyfile(weight_file, output_dir / weight_file.name)
    if weight_files and (input_dir / "model.safetensors.index.json").exists():
        shutil.copyfile(input_dir / "model.safetensors.index.json", output_dir / "model.safetensors.index.json")
    if weight_files and (input_dir / "generation_config.json").exists():
        shutil.copyfile(input_dir / "generation_config.json", output_dir / "generation_config.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the released checkpoint")
    parser.add_argument("--output_dir", required=True, help="Directory in which to write the converted checkpoint")
    args = parser.parse_args()
    convert_checkpoint(args.input_dir, args.output_dir)
