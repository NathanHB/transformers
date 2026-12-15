# Copyright 2025 Meta Platforms, Inc. and The HuggingFace Inc. team. All rights reserved.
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
"""Convert a CWM checkpoint to the Transformers CWM format.

The facebook/cwm Hub release already uses Hugging Face weight names and sliced-RoPE
layout, so its shards are copied without modification. Meta Transformer state dicts
are also accepted; their names and query/key layouts are converted.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from transformers import CwmConfig


_ORIGINAL_PATTERNS = {
    "attention.wq": "self_attn.q_proj",
    "attention.wk": "self_attn.k_proj",
    "attention.wv": "self_attn.v_proj",
    "attention.wo": "self_attn.o_proj",
    "attention_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "feed_forward.w1": "mlp.gate_proj",
    "feed_forward.w2": "mlp.down_proj",
    "feed_forward.w3": "mlp.up_proj",
}


def _convert_original_key(key):
    if key == "tok_embeddings.weight":
        return "model.embed_tokens.weight"
    if key == "norm.weight":
        return "model.norm.weight"
    if key == "output.weight":
        return "lm_head.weight"
    for original, new in _ORIGINAL_PATTERNS.items():
        prefix = f".{original}."
        if prefix in key and key.startswith("layers."):
            layer, suffix = key[len("layers.") :].split(".", 1)
            if suffix.startswith(original + "."):
                return f"model.layers.{layer}.{new}{suffix[len(original) :]}"
    raise KeyError(f"Unexpected original CWM weight: {key}")


def _permute_for_sliced_rope(tensor, num_heads):
    head_dim = tensor.shape[0] // num_heads
    return (
        tensor.view(num_heads, head_dim // 2, 2, *tensor.shape[1:]).transpose(1, 2).reshape(tensor.shape).contiguous()
    )


def _convert_original_state_dict(state_dict, config):
    converted = {}
    for key, tensor in state_dict.items():
        new_key = _convert_original_key(key)
        if ".self_attn.q_proj." in new_key:
            tensor = _permute_for_sliced_rope(tensor, config.num_attention_heads)
        elif ".self_attn.k_proj." in new_key:
            tensor = _permute_for_sliced_rope(tensor, config.num_key_value_heads)
        converted[new_key] = tensor
    return converted


def _config_from_original_params(params):
    params = params.get("model", params)
    dim = params["dim"]
    hidden_dim = int(2 * (params.get("ffn_exp", 4) * dim) / 3)
    if params.get("ffn_dim_multiplier") is not None:
        hidden_dim = int(params["ffn_dim_multiplier"] * hidden_dim)
    multiple_of = params.get("multiple_of", 256)
    hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)

    rope_scaling = None
    if params.get("pos_embed_impl", "rope") == "scaled_rope":
        scaled = params.get("scaled_rope", {})
        rope_scaling = {
            "factor": float(scaled.get("scale_factor", 8)),
            "high_freq_factor": float(scaled.get("high_freq_factor", 4)),
            "low_freq_factor": float(scaled.get("low_freq_factor", 1)),
            "original_max_position_embeddings": scaled.get("old_context_len", 8192),
            "rope_type": "llama3",
        }

    window = params.get("window_attn")
    if window is None:
        layer_types = ["full_attention"] * params["n_layers"]
        sliding_window = None
    else:
        pattern = window.get("window_pattern", 6)
        global_last_layer = window.get("global_last_layer", True)
        layer_types = [
            "full_attention"
            if i % pattern == 0 or (global_last_layer and i == params["n_layers"] - 1)
            else "sliding_attention"
            for i in range(params["n_layers"])
        ]
        sliding_window = window.get("local_window")

    return {
        "vocab_size": params["vocab_size"],
        "hidden_size": dim,
        "intermediate_size": hidden_dim,
        "num_hidden_layers": params["n_layers"],
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params.get("n_kv_heads") or params["n_heads"],
        "head_dim": params.get("head_dim") or dim // params["n_heads"],
        "max_position_embeddings": params.get("max_seq_len", 1024),
        "rms_norm_eps": params.get("norm_eps", 1e-5),
        "rope_theta": params.get("rope_theta", 10000.0),
        "rope_scaling": rope_scaling,
        "attention_bias": params.get("qkv_biases", False),
        "sliding_window": sliding_window,
        "layer_types": layer_types,
        "tie_word_embeddings": params.get("weight_tying", False),
    }


def _read_config(input_dir):
    config_path = input_dir / "config.json"
    params_path = input_dir / "params.json"
    if config_path.exists():
        with config_path.open() as f:
            values = json.load(f)
    elif params_path.exists():
        with params_path.open() as f:
            values = _config_from_original_params(json.load(f))
    else:
        raise FileNotFoundError(f"No config.json or params.json found in {input_dir}")
    values.pop("model_type", None)
    values.pop("pretraining_tp", None)
    values["architectures"] = ["CwmForCausalLM"]
    return CwmConfig(**values)


def _weight_files(input_dir):
    files = []
    for pattern in ("*.safetensors", "*.bin", "*.pth", "*.pt"):
        files.extend(input_dir.glob(pattern))
    return sorted(path for path in files if path.is_file())


def convert_cwm_checkpoint(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = _read_config(input_dir)
    config.save_pretrained(output_dir)

    weight_files = _weight_files(input_dir)
    if not weight_files:
        return

    for path in input_dir.iterdir():
        if (
            path.is_file()
            and path not in weight_files
            and path.name
            not in {"config.json", "params.json", "model.safetensors.index.json", "pytorch_model.bin.index.json"}
        ):
            shutil.copy2(path, output_dir / path.name)

    first_keys = None
    if weight_files[0].suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(weight_files[0], framework="pt") as f:
            first_keys = list(f.keys())
    else:
        first_keys = list(torch.load(weight_files[0], map_location="cpu", weights_only=True))
    is_original = any(key == "tok_embeddings.weight" or key.startswith("layers.") for key in first_keys)

    if not is_original:
        for path in weight_files:
            shutil.copy2(path, output_dir / path.name)
        for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            if (input_dir / name).exists():
                shutil.copy2(input_dir / name, output_dir / name)
        return

    weight_map = {}
    total_size = 0
    total_parameters = 0
    multiple_files = len(weight_files) > 1
    for index, path in enumerate(weight_files, 1):
        if path.suffix == ".safetensors":
            state_dict = load_file(path)
        else:
            state_dict = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = _convert_original_state_dict(state_dict, config)
        if path.suffix == ".safetensors":
            filename = path.name
        elif multiple_files:
            filename = f"model-{index:05d}-of-{len(weight_files):05d}.safetensors"
        else:
            filename = "model.safetensors"
        save_file(state_dict, output_dir / filename)
        for key, tensor in state_dict.items():
            weight_map[key] = filename
            total_size += tensor.numel() * tensor.element_size()
            total_parameters += tensor.numel()

    index = {
        "metadata": {"total_parameters": total_parameters, "total_size": total_size},
        "weight_map": weight_map,
    }
    with (output_dir / "model.safetensors.index.json").open("w") as f:
        json.dump(index, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True, help="Directory containing the source CWM checkpoint")
    parser.add_argument(
        "--output_dir", type=Path, required=True, help="Directory in which to save the converted checkpoint"
    )
    args = parser.parse_args()
    convert_cwm_checkpoint(args.input_dir, args.output_dir)
