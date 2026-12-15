# Copyright 2026 The HuggingFace Team. All rights reserved.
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
"""Convert an original NanoChat `model_<step>.pt` and `meta_<step>.json` checkpoint."""

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors.torch import save_file

from transformers import NanoChatConfig


def _checkpoint_steps(input_dir: Path, prefix: str, suffix: str) -> dict[int, Path]:
    files = {}
    for path in input_dir.glob(f"{prefix}_*{suffix}"):
        match = re.fullmatch(rf"{prefix}_(\d+){re.escape(suffix)}", path.name)
        if match is not None:
            files[int(match.group(1))] = path
    return files


def _convert_config(model_config: dict) -> NanoChatConfig:
    config = NanoChatConfig(
        vocab_size=model_config["vocab_size"],
        hidden_size=model_config["n_embd"],
        intermediate_size=4 * model_config["n_embd"],
        num_hidden_layers=model_config["n_layer"],
        num_attention_heads=model_config["n_head"],
        num_key_value_heads=model_config["n_kv_head"],
        head_dim=model_config["n_embd"] // model_config["n_head"],
        max_position_embeddings=model_config["sequence_len"],
    )
    config.architectures = ["NanoChatForCausalLM"]
    return config


def _expected_weight_names(config: NanoChatConfig) -> set[str]:
    names = {"model.embed_tokens.weight", "lm_head.weight"}
    for layer_idx in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_idx}"
        names.update(
            f"{prefix}.{name}.weight"
            for name in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            )
        )
    return names


def _convert_weight_name(name: str) -> str:
    name = name.removeprefix("_orig_mod.")
    replacements = {
        "transformer.wte.weight": "model.embed_tokens.weight",
        "lm_head.weight": "lm_head.weight",
    }
    if name in replacements:
        return replacements[name]

    match = re.fullmatch(r"transformer\.h\.(\d+)\.(attn|mlp)\.([^.]+)\.weight", name)
    if match is None:
        raise KeyError(f"Unexpected NanoChat checkpoint weight: {name}")
    layer_idx, block, projection = match.groups()
    projection_names = {
        ("attn", "c_q"): "self_attn.q_proj",
        ("attn", "c_k"): "self_attn.k_proj",
        ("attn", "c_v"): "self_attn.v_proj",
        ("attn", "c_proj"): "self_attn.o_proj",
        ("mlp", "c_fc"): "mlp.up_proj",
        ("mlp", "c_proj"): "mlp.down_proj",
    }
    try:
        projection_name = projection_names[(block, projection)]
    except KeyError as error:
        raise KeyError(f"Unexpected NanoChat checkpoint weight: {name}") from error
    return f"model.layers.{layer_idx}.{projection_name}.weight"


def convert_checkpoint(input_dir: Path, output_dir: Path) -> None:
    metadata_files = _checkpoint_steps(input_dir, "meta", ".json")
    model_files = _checkpoint_steps(input_dir, "model", ".pt")
    if not metadata_files:
        raise FileNotFoundError(f"No meta_<step>.json file found in {input_dir}")

    common_steps = metadata_files.keys() & model_files.keys()
    step = max(common_steps) if common_steps else max(metadata_files)
    with metadata_files[step].open(encoding="utf-8") as file:
        metadata = json.load(file)
    config = _convert_config(metadata["model_config"])

    output_dir.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(output_dir)

    if not model_files:
        return
    if step not in model_files:
        raise FileNotFoundError(f"No model_{step:06d}.pt file matching {metadata_files[step].name}")

    original_state_dict = torch.load(model_files[step], map_location="cpu", weights_only=True)
    state_dict = {}
    for original_name, tensor in original_state_dict.items():
        name = _convert_weight_name(original_name)
        if name in state_dict:
            raise ValueError(f"Multiple checkpoint tensors map to {name}")
        # NanoChat stores embeddings in bfloat16 on GPU and casts them to float32 for CPU inference.
        if tensor.dtype == torch.bfloat16:
            tensor = tensor.float()
        state_dict[name] = tensor.contiguous()

    expected_names = _expected_weight_names(config)
    missing_names = sorted(expected_names - state_dict.keys())
    unexpected_names = sorted(state_dict.keys() - expected_names)
    if missing_names or unexpected_names:
        raise ValueError(
            "Checkpoint does not match its model config. "
            f"Missing weights: {missing_names or 'none'}; unexpected weights: {unexpected_names or 'none'}"
        )

    save_file(state_dict, str(output_dir / "model.safetensors"), metadata={"format": "pt"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Original NanoChat checkpoint directory")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory for the Transformers checkpoint")
    args = parser.parse_args()
    convert_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
