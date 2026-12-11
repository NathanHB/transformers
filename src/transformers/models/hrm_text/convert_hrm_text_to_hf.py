# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
"""Convert a local HRM-Text checkpoint to a transformers checkpoint.

The input may be an original training directory (`all_config.yaml` and `train_metadata.yaml`) or a directory already
processed by the original `conversion/convert_to_hf.py`. Weights are optional; without them only `config.json` is
written. No files are downloaded.
"""

import argparse
import json
import math
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from transformers import HrmTextConfig


SKIP_PREFIXES = (
    "model.H_level.core.rotary_emb.",
    "model.L_level.core.rotary_emb.",
    "model.H_module.rotary_emb.",
    "model.L_module.rotary_emb.",
)
DROP_KEYS = {"model.zH_init"}
TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
)


def remap_key(key: str) -> str | None:
    if key in DROP_KEYS or key.startswith(SKIP_PREFIXES):
        return None
    if key == "embed_tokens.embedding_weight":
        return "model.embed_tokens.weight"
    if key in ("model.zL_init", "model.z_L_init"):
        return "model.recurrent_state.z_l_init"

    key = key.replace("model.H_level.core.layers.", "model.h_module.layers.")
    key = key.replace("model.L_level.core.layers.", "model.l_module.layers.")
    key = key.replace("model.H_module.layers.", "model.h_module.layers.")
    key = key.replace("model.L_module.layers.", "model.l_module.layers.")
    if key.startswith(("model.h_module.layers.", "model.l_module.layers.")):
        key = key.replace(".attn.", ".self_attn.")
    return key


def convert_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    converted = {}
    for key, value in state_dict.items():
        new_key = remap_key(key)
        if new_key is None:
            continue
        if new_key == "model.recurrent_state.z_l_init":
            value = value.float()
        converted[new_key] = value.contiguous()
    return converted


def _compute_intermediate_size(hidden_size: int, expansion: float) -> int:
    return ((round(expansion * hidden_size * 2 / 3) + 255) // 256) * 256


def _compute_l_bp_steps(config: dict) -> list[int]:
    h_cycles, l_cycles = int(config["H_cycles"]), int(config["L_cycles"])
    bp_steps = int(config.get("bp_max_steps", config.get("max_bp_steps", h_cycles + 1)))
    h_bp_steps = min(h_cycles, max(0, bp_steps - 1))
    l_bp_steps = min(h_cycles * l_cycles, max(0, bp_steps - h_bp_steps))
    threshold = h_cycles * l_cycles - l_bp_steps
    return [max(0, min(l_cycles, (i + 1) * l_cycles - threshold)) for i in range(h_cycles)]


def _initializer_std(config: dict, hidden_size: int) -> float:
    init_type, init_std = config.get("init_type", "fixed_normal"), config.get("init_std")
    if init_type == "lecun_normal":
        return 1.0 / math.sqrt(hidden_size)
    if init_std is not None:
        return float(init_std)
    return 1.0 / math.sqrt(hidden_size) if init_type == "megatron" else 0.02


def _config_from_original(all_config: dict, metadata: dict) -> HrmTextConfig:
    arch = all_config.get("arch", all_config)
    if arch.get("H_override"):
        raise ValueError("Asymmetric H_override stacks are not represented by the HRM-Text checkpoint format")
    hidden_size = int(arch["hidden_size"])
    num_layers = int(arch["n_layers"])
    if arch.get("half_layers", False):
        if num_layers % 2:
            raise ValueError("n_layers must be even when half_layers is enabled")
        num_layers //= 2

    tokenizer_info = metadata.get("tokenizer_info", {})
    vocab_size = metadata.get("vocab_size", arch.get("vocab_size"))
    if vocab_size is None:
        vocab_size = tokenizer_info.get("vocab_size")
    if vocab_size is None:
        raise ValueError("vocab_size is missing from train_metadata.yaml")
    max_position_embeddings = metadata.get("max_seq_len", arch.get("max_seq_len"))
    if max_position_embeddings is None:
        raise ValueError("max_seq_len is missing from the input configuration")
    initializer_range = _initializer_std(arch, hidden_size)

    values = {
        "vocab_size": int(vocab_size),
        "hidden_size": hidden_size,
        "intermediate_size": _compute_intermediate_size(hidden_size, arch.get("expansion", 4.0)),
        "num_hidden_layers": num_layers,
        "num_attention_heads": int(arch["num_heads"]),
        "num_key_value_heads": int(arch["num_heads"]),
        "head_dim": hidden_size // int(arch["num_heads"]),
        "h_cycles": int(arch["H_cycles"]),
        "l_cycles": int(arch["L_cycles"]),
        "l_bp_steps": _compute_l_bp_steps(arch),
        "max_position_embeddings": int(max_position_embeddings),
        "rms_norm_eps": float(arch.get("norm_eps", 1e-6)),
        "rope_parameters": {"rope_theta": float(arch.get("rope_theta", 10000.0)), "rope_type": "default"},
        "tie_word_embeddings": False,
        "initializer_range": initializer_range,
        "embedding_scale": 1.0 / initializer_range,
        "prefix_lm": arch.get("attn_type", "prefixlm") == "prefixlm",
        "pad_token_id": int(metadata.get("pad_token_id", tokenizer_info.get("pad_token_id", 0)) or 0),
    }
    for config_name, token_name in (("bos_token_id", "boq"), ("eos_token_id", "eoa")):
        token_id = tokenizer_info.get(f"{token_name}_id")
        if token_id is not None:
            values[config_name] = int(token_id)
    return HrmTextConfig(**values)


def _config_from_hf(values: dict) -> HrmTextConfig:
    values = dict(values)
    is_original_conversion = "H_cycles" in values
    for old_name, new_name in (("H_cycles", "h_cycles"), ("L_cycles", "l_cycles"), ("L_bp_steps", "l_bp_steps")):
        if old_name in values:
            values[new_name] = values.pop(old_name)
    values.pop("architectures", None)
    config = HrmTextConfig(**values)
    if is_original_conversion:
        # The original converter writes the pre-halving n_layers and does not serialize half_layers. The released
        # architecture uses half_layers=True; when tensors are available, their actual depth overrides this below.
        if config.num_hidden_layers % 2:
            raise ValueError("The original converted config has an odd pre-halving num_hidden_layers")
        config.num_hidden_layers //= 2
    return config


def _load_state_dict(input_dir: Path) -> dict[str, torch.Tensor] | None:
    index_path = input_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        state = {}
        for filename in sorted(set(index["weight_map"].values())):
            state.update(load_file(str(input_dir / filename), device="cpu"))
        return state
    safetensors_path = input_dir / "model.safetensors"
    if safetensors_path.exists():
        return load_file(str(safetensors_path), device="cpu")

    for filename in ("pytorch_model.bin", "model.pt", "checkpoint.pt", "state_dict.pt"):
        path = input_dir / filename
        if not path.exists():
            continue
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        elif isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        if not isinstance(state, dict) or not all(isinstance(value, torch.Tensor) for value in state.values()):
            raise ValueError(f"{path} does not contain a flat tensor state dictionary")
        return state
    return None


def _infer_layers_per_stack(state: dict[str, torch.Tensor]) -> int | None:
    indices = []
    for key in state:
        match = re.match(r"model\.h_module\.layers\.(\d+)\.", key)
        if match:
            indices.append(int(match.group(1)))
    return max(indices) + 1 if indices else None


def convert_checkpoint(input_dir: Path, output_dir: Path) -> None:
    all_config_path = input_dir / "all_config.yaml"
    hf_config_path = input_dir / "config.json"
    if all_config_path.exists():
        import yaml

        all_config = yaml.safe_load(all_config_path.read_text())
        metadata_path = input_dir / "train_metadata.yaml"
        metadata = yaml.safe_load(metadata_path.read_text()) if metadata_path.exists() else {}
        config = _config_from_original(all_config, metadata)
    elif hf_config_path.exists():
        config = _config_from_hf(json.loads(hf_config_path.read_text()))
    else:
        raise FileNotFoundError("The input directory must contain all_config.yaml or config.json")

    state = _load_state_dict(input_dir)
    if state is not None:
        state = convert_state_dict(state)
        layers_per_stack = _infer_layers_per_stack(state)
        if layers_per_stack is not None and layers_per_stack != config.num_hidden_layers:
            config.num_hidden_layers = layers_per_stack
        if not state:
            raise ValueError("No model tensors remained after conversion")

    output_dir.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(output_dir)
    if state is not None:
        save_file(state, str(output_dir / "model.safetensors"), metadata={"format": "pt"})
    for filename in TOKENIZER_FILES:
        source = input_dir / filename
        if source.exists() and source.resolve() != (output_dir / filename).resolve():
            shutil.copy2(source, output_dir / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Local original or converted HRM-Text directory")
    parser.add_argument("--output_dir", type=Path, required=True, help="Destination transformers checkpoint directory")
    args = parser.parse_args()
    convert_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
