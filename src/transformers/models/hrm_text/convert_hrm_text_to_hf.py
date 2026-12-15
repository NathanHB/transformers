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
"""Convert an original HRM-Text training checkpoint to Transformers format."""

import argparse
import math
from pathlib import Path

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict
from torch.optim import Optimizer

from transformers import AutoTokenizer, HrmTextConfig, HrmTextForCausalLM


SKIP_PREFIXES = ("model.H_level.core.rotary_emb.", "model.L_level.core.rotary_emb.")
DROP_KEYS = {"model.zH_init"}


def remap_key(key: str) -> str | None:
    if key in DROP_KEYS or key.startswith(SKIP_PREFIXES):
        return None
    key = key.replace("model.H_level.core.layers.", "model.H_module.layers.")
    key = key.replace("model.L_level.core.layers.", "model.L_module.layers.")
    key = key.replace("model.zL_init", "model.z_L_init")
    return "model.embed_tokens.weight" if key == "embed_tokens.embedding_weight" else key


def unremap_key(key: str) -> str:
    key = key.replace("model.H_module.layers.", "model.H_level.core.layers.")
    key = key.replace("model.L_module.layers.", "model.L_level.core.layers.")
    key = key.replace("model.z_L_init", "model.zL_init")
    return "embed_tokens.embedding_weight" if key == "model.embed_tokens.weight" else key


def convert_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    converted = {}
    for key, value in state_dict.items():
        new_key = remap_key(key)
        if new_key is not None:
            if new_key == "model.z_L_init":
                value = value.float()
            converted[new_key] = value.contiguous()
    return converted


def _compute_intermediate_size(hidden_size: int, expansion: float) -> int:
    return ((round(expansion * hidden_size * 2 / 3) + 255) // 256) * 256


def _compute_l_bp_steps(cfg: dict) -> list[int]:
    h_cycles, l_cycles = int(cfg["H_cycles"]), int(cfg["L_cycles"])
    bp_steps = int(cfg.get("bp_max_steps", cfg.get("max_bp_steps", h_cycles + 1)))
    h_bp_steps = min(h_cycles, max(0, bp_steps - 1))
    l_bp_steps = min(h_cycles * l_cycles, max(0, bp_steps - h_bp_steps))
    threshold = h_cycles * l_cycles - l_bp_steps
    return [max(0, min(l_cycles, (i + 1) * l_cycles - threshold)) for i in range(h_cycles)]


def _load_yaml_config(input_dir: Path) -> dict | None:
    config_path = input_dir / "all_config.yaml"
    metadata_path = input_dir / "train_metadata.yaml"
    if not config_path.exists():
        return None
    model_config = yaml.safe_load(config_path.read_text())
    metadata = yaml.safe_load(metadata_path.read_text()) if metadata_path.exists() else {}
    return model_config["arch"] | metadata | model_config.get("data", {})


def build_config(cfg: dict, tokenizer=None) -> HrmTextConfig:
    hidden_size = int(cfg["hidden_size"])
    init_type, init_std = cfg.get("init_type", "fixed_normal"), cfg.get("init_std")
    if init_type == "lecun_normal":
        in_std = 1.0 / math.sqrt(hidden_size)
    elif init_std is not None:
        in_std = init_std
    else:
        in_std = 1.0 / math.sqrt(hidden_size) if init_type == "megatron" else 0.02

    num_hidden_layers = int(cfg["n_layers"])
    if cfg.get("half_layers", False):
        if num_hidden_layers % 2:
            raise ValueError("n_layers must be even when half_layers=True")
        num_hidden_layers //= 2
    if cfg.get("norm_type", "pre") != "pre" or cfg.get("pos_emb_type", "rope") != "rope":
        raise ValueError("This checkpoint uses an unsupported normalization or position-embedding variant")

    tokenizer_info = cfg.get("tokenizer_info", {})
    token_values = cfg | tokenizer_info
    config = HrmTextConfig(
        architectures=["HrmTextForCausalLM"],
        vocab_size=int(cfg["vocab_size"]),
        hidden_size=hidden_size,
        intermediate_size=_compute_intermediate_size(hidden_size, cfg.get("expansion", 4.0)),
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=int(cfg["num_heads"]),
        num_key_value_heads=int(cfg.get("num_key_value_heads", cfg["num_heads"])),
        head_dim=hidden_size // int(cfg["num_heads"]),
        H_cycles=int(cfg["H_cycles"]),
        L_cycles=int(cfg["L_cycles"]),
        L_bp_steps=_compute_l_bp_steps(cfg),
        max_position_embeddings=int(cfg["max_seq_len"]),
        rms_norm_eps=float(cfg.get("norm_eps", 1e-6)),
        rope_theta=float(cfg.get("rope_theta", 10000.0)),
        tie_word_embeddings=False,
        initializer_range=in_std,
        embedding_scale=1.0 / in_std,
        prefix_lm=cfg.get("attn_type", "prefixlm") == "prefixlm",
        pad_token_id=getattr(tokenizer, "pad_token_id", None) or 0,
    )
    if tokenizer is not None:
        for key, token_name in (("bos_token_id", "boq"), ("eos_token_id", "eoa")):
            if token_name in token_values:
                setattr(config, key, tokenizer.convert_tokens_to_ids(token_values[token_name]))
    else:
        config.bos_token_id = token_values.get("bos_token_id")
        config.eos_token_id = token_values.get("eos_token_id")
    return config


class _AdamATan2State(Optimizer):
    """Parameter-state layout used by the original optimizer, without its update computation."""

    def __init__(self, params, betas=(0.9, 0.95), ema=0.9999):
        super().__init__(params, defaults={"betas": betas, "ema": ema})
        with torch.no_grad():
            for group in self.param_groups:
                for parameter in group["params"]:
                    state = self.state[parameter]
                    state["step"] = torch.tensor(0.0, device=parameter.device)
                    if group["betas"][0] > 0:
                        state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)
                    if group["ema"] is not None:
                        state["param_ema"] = torch.empty_like(parameter)


def _materialize(value):
    if isinstance(value, torch.Tensor):
        return torch.empty_like(value, device="cpu")
    if isinstance(value, dict):
        return {key: _materialize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_materialize(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_materialize(item) for item in value)
    return value


def _remap_optimizer_names(value, reverse: bool):
    if isinstance(value, dict):
        return {
            (unremap_key(key) if reverse else remap_key(key)) if isinstance(key, str) else key: _remap_optimizer_names(
                item, reverse
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_remap_optimizer_names(item, reverse) for item in value]
    return value


def _load_dcp(input_dir: Path, config: HrmTextConfig, epoch: int | None, use_ema: bool):
    epoch_dirs = sorted(input_dir.glob("fsdp2_epoch_*"), key=lambda path: int(path.name.rsplit("_", 1)[1]))
    if not epoch_dirs:
        raise FileNotFoundError("No fsdp2_epoch_* checkpoint found")
    checkpoint_dir = epoch_dirs[-1] if epoch is None else input_dir / f"fsdp2_epoch_{epoch}"
    all_config = yaml.safe_load((input_dir / "all_config.yaml").read_text())
    with torch.device("meta"):
        model = HrmTextForCausalLM(config)
        optimizer = _AdamATan2State(
            model.parameters(), betas=all_config.get("betas", (0.9, 0.95)), ema=all_config.get("ema", 0.9999)
        )
        optim_state = get_optimizer_state_dict(model, optimizer)
    model_state = {unremap_key(key): _materialize(value) for key, value in model.state_dict().items()}
    if model_state["model.zL_init"].dtype != torch.bfloat16:
        model_state["model.zL_init"] = model_state["model.zL_init"].to(torch.bfloat16)
    payload = {"model": model_state}
    if use_ema:
        payload["optim"] = _materialize(_remap_optimizer_names(optim_state, reverse=True))
    torch.distributed.checkpoint.load(payload, checkpoint_id=checkpoint_dir, no_dist=True)
    state_dict = payload["model"]
    if use_ema:
        for key, optim_values in payload["optim"]["state"].items():
            if "param_ema" in optim_values:
                state_dict[key] = optim_values["param_ema"]
    return state_dict


def _load_tensor_file(path: Path):
    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as handle:
            return {key: handle.get_tensor(key) for key in handle.keys()}
    value = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(value, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in value and isinstance(value[key], dict):
                return value[key]
    return value


def load_weights(input_dir: Path, config: HrmTextConfig, epoch: int | None, use_ema: bool):
    tensor_files = sorted(input_dir.glob("*.safetensors"))
    if tensor_files:
        state_dict = {}
        for path in tensor_files:
            state_dict.update(_load_tensor_file(path))
        return state_dict
    tensor_files = sorted(input_dir.glob("*.pt")) + sorted(input_dir.glob("*.pth"))
    tensor_files += [path for path in sorted(input_dir.glob("*.bin")) if "optimizer" not in path.name]
    tensor_files = [path for path in tensor_files if not path.name.startswith("carry_epoch_")]
    if tensor_files:
        return _load_tensor_file(tensor_files[0])
    if list(input_dir.glob("fsdp2_epoch_*")):
        return _load_dcp(input_dir, config, epoch, use_ema)
    return None


def _load_tokenizer(input_dir: Path, cfg: dict | None, override: str | None):
    path = Path(override) if override is not None else input_dir
    if override is None and not (input_dir / "tokenizer_config.json").exists():
        metadata_path = (cfg or {}).get("tokenizer_info", {}).get("tokenizer_path")
        if metadata_path is None or not Path(metadata_path).exists():
            return None
        path = Path(metadata_path)
    if not path.exists():
        return None
    return AutoTokenizer.from_pretrained(path if path.is_dir() else path.parent, local_files_only=True)


def convert_checkpoint(input_dir: Path, output_dir: Path, epoch=None, use_ema=True, tokenizer_path=None):
    raw_config = _load_yaml_config(input_dir)
    tokenizer = _load_tokenizer(input_dir, raw_config, tokenizer_path)
    if raw_config is not None:
        config = build_config(raw_config, tokenizer)
    elif (input_dir / "config.json").exists():
        config = HrmTextConfig.from_pretrained(input_dir, local_files_only=True)
        config.architectures = ["HrmTextForCausalLM"]
    else:
        raise FileNotFoundError("Expected all_config.yaml or config.json in input_dir")

    output_dir.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(output_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(output_dir)

    state_dict = load_weights(input_dir, config, epoch, use_ema)
    if state_dict is None:
        print(f"Wrote config only to {output_dir}")
        return
    converted = convert_state_dict(state_dict)
    with torch.device("meta"):
        model = HrmTextForCausalLM(config)
    model.load_state_dict(converted, strict=True, assign=True)
    save_file(converted, output_dir / "model.safetensors", metadata={"format": "pt"})
    print(f"Converted {len(converted)} tensors to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--ckpt_epoch", type=int, default=None)
    parser.add_argument("--ckpt_use_ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tokenizer_path", type=str, default=None)
    args = parser.parse_args()
    convert_checkpoint(args.input_dir, args.output_dir, args.ckpt_epoch, args.ckpt_use_ema, args.tokenizer_path)


if __name__ == "__main__":
    main()
