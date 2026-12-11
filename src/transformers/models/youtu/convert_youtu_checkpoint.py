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
from pathlib import Path

import torch
from safetensors.torch import load_file

from transformers import GenerationConfig, YoutuConfig, YoutuForCausalLM


def convert_config(input_dir: str | Path) -> YoutuConfig:
    input_dir = Path(input_dir)
    with (input_dir / "config.json").open() as f:
        config_dict = json.load(f)

    if config_dict.get("model_type") not in {"youtu_llm", "youtu"}:
        raise ValueError(f"Expected a Youtu checkpoint, got model_type={config_dict.get('model_type')!r}")

    config_dict.pop("auto_map", None)
    # The released implementation always uses bias-free MLP projections.
    config_dict.pop("mlp_bias", None)

    rope_scaling = config_dict.pop("rope_scaling", None)
    rope_parameters = config_dict.pop("rope_parameters", None)
    rope_parameters = dict(rope_scaling or rope_parameters or {})
    if "type" in rope_parameters:
        rope_parameters.setdefault("rope_type", rope_parameters.pop("type"))
    rope_theta = config_dict.pop("rope_theta", None)
    rope_parameters.setdefault("rope_theta", rope_theta or YoutuConfig.default_theta)

    config_dict["model_type"] = "youtu"
    config_dict["rope_parameters"] = rope_parameters
    return YoutuConfig(**config_dict)


def load_weights(input_dir: Path) -> dict[str, torch.Tensor]:
    state_dict = {}
    weight_files = sorted(input_dir.glob("*.safetensors"))
    for weight_file in weight_files:
        state_dict.update(load_file(weight_file))
    return state_dict


def convert_youtu_checkpoint(input_dir: str | Path, output_dir: str | Path) -> YoutuConfig:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = convert_config(input_dir)
    state_dict = load_weights(input_dir)
    if not state_dict:
        # Config-only conversion is useful for inspecting or instantiating the full architecture.
        config.save_pretrained(output_dir)
        return config

    # The released checkpoint uses the native module names already. Only the config layout changes.
    if config.tie_word_embeddings and "lm_head.weight" not in state_dict:
        state_dict["lm_head.weight"] = state_dict["model.embed_tokens.weight"]

    with torch.device("meta"):
        model = YoutuForCausalLM(config)
    model.load_state_dict(state_dict, strict=True, assign=True)
    model.tie_weights()
    if (input_dir / "generation_config.json").exists():
        model.generation_config = GenerationConfig.from_pretrained(input_dir)
    model.save_pretrained(output_dir, safe_serialization=True)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the released Youtu checkpoint.")
    parser.add_argument("--output_dir", required=True, help="Directory in which to save the converted checkpoint.")
    args = parser.parse_args()
    convert_youtu_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
