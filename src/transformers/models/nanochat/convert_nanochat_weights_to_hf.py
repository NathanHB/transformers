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
"""Convert a native NanoChat checkpoint (model_<step>.pt and meta_<step>.json) to Transformers."""

import argparse
import json
import re
from pathlib import Path

import torch

from transformers import NanoChatConfig, NanoChatForCausalLM


ATTENTION_WEIGHTS = {"c_q": "q_proj", "c_k": "k_proj", "c_v": "v_proj", "c_proj": "o_proj"}
MLP_WEIGHTS = {"c_fc": "up_proj", "c_proj": "down_proj"}


def _checkpoints_by_step(input_dir: Path, prefix: str, suffix: str) -> dict[int, Path]:
    pattern = re.compile(rf"{re.escape(prefix)}_(\d+){re.escape(suffix)}")
    checkpoints = {}
    for path in input_dir.glob(f"{prefix}_*{suffix}"):
        match = pattern.fullmatch(path.name)
        if match is not None:
            checkpoints[int(match.group(1))] = path
    return checkpoints


def _config_from_metadata(metadata: dict) -> NanoChatConfig:
    original = metadata["model_config"]
    return NanoChatConfig(
        vocab_size=original["vocab_size"],
        hidden_size=original["n_embd"],
        intermediate_size=4 * original["n_embd"],
        num_hidden_layers=original["n_layer"],
        num_attention_heads=original["n_head"],
        num_key_value_heads=original["n_kv_head"],
        hidden_act="relu2",
        max_position_embeddings=original["sequence_len"],
        rms_norm_eps=None,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        attention_bias=False,
        attention_dropout=0.0,
        mlp_bias=False,
        tie_word_embeddings=False,
        final_logit_softcapping=15.0,
    )


def _convert_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    converted = {}
    for original_name, weight in state_dict.items():
        original_name = original_name.removeprefix("_orig_mod.")
        if original_name == "transformer.wte.weight":
            name = "model.embed_tokens.weight"
        elif original_name == "lm_head.weight":
            name = original_name
        elif match := re.fullmatch(r"transformer\.h\.(\d+)\.attn\.(c_q|c_k|c_v|c_proj)\.weight", original_name):
            layer_idx, original_projection = match.groups()
            name = f"model.layers.{layer_idx}.self_attn.{ATTENTION_WEIGHTS[original_projection]}.weight"
        elif match := re.fullmatch(r"transformer\.h\.(\d+)\.mlp\.(c_fc|c_proj)\.weight", original_name):
            layer_idx, original_projection = match.groups()
            name = f"model.layers.{layer_idx}.mlp.{MLP_WEIGHTS[original_projection]}.weight"
        else:
            raise ValueError(f"Unexpected tensor in the NanoChat checkpoint: {original_name}")

        # Native CPU inference converts bfloat16 checkpoint tensors to float32.
        converted[name] = weight.float() if weight.dtype == torch.bfloat16 else weight
    return converted


def convert_nanochat_checkpoint(input_dir: Path, output_dir: Path) -> None:
    metadata_files = _checkpoints_by_step(input_dir, "meta", ".json")
    model_files = _checkpoints_by_step(input_dir, "model", ".pt")
    if not metadata_files:
        raise FileNotFoundError(f"No meta_<step>.json file found in {input_dir}")

    if model_files:
        step = max(model_files)
        if step not in metadata_files:
            raise FileNotFoundError(f"The metadata file for model step {step} was not found in {input_dir}")
    else:
        step = max(metadata_files)

    with metadata_files[step].open(encoding="utf-8") as file:
        metadata = json.load(file)
    config = _config_from_metadata(metadata)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_files:
        config.save_pretrained(output_dir)
        print(f"Saved the NanoChat configuration to {output_dir}")
        return

    state_dict = torch.load(model_files[step], map_location="cpu", weights_only=True)
    state_dict = _convert_state_dict(state_dict)
    model = NanoChatForCausalLM(config)
    model.load_state_dict(state_dict, strict=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    print(f"Converted NanoChat step {step} and saved it to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Directory containing the native checkpoint")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory for the Transformers checkpoint")
    args = parser.parse_args()
    convert_nanochat_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
