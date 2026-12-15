# Copyright 2024 Allen Institute for AI and The HuggingFace Inc. team. All rights reserved.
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
"""Convert an original OLMo 2 November 2024 checkpoint to Transformers format."""

import argparse
from pathlib import Path

import torch
import yaml

from transformers import Olmo1124Config, Olmo1124ForCausalLM


def _validate_original_config(config):
    expected = {
        "activation_type": "swiglu",
        "alibi": False,
        "attention_layer_norm": True,
        "attention_layer_norm_with_affine": True,
        "block_group_size": 1,
        "block_type": "sequential",
        "embedding_layer_norm": False,
        "include_bias": False,
        "layer_norm_type": "rms",
        "layer_norm_with_affine": True,
        "norm_after": True,
        "rope": True,
        "rope_full_precision": True,
        "scale_logits": False,
    }
    for key, value in expected.items():
        actual = config.get(key, value)
        if actual != value:
            raise ValueError(f"OLMo November 2024 conversion requires `{key}: {value}`, got {actual!r}.")
    if config.get("clip_qkv") is not None:
        raise ValueError("OLMo November 2024 checkpoints do not use `clip_qkv`.")
    if config.get("bias_for_layer_norm") not in (None, False):
        raise ValueError("OLMo November 2024 RMS norms do not have bias parameters.")


def _convert_config(original_config):
    _validate_original_config(original_config)
    hidden_size = original_config["d_model"]
    mlp_hidden_size = original_config.get("mlp_hidden_size")
    if mlp_hidden_size is None:
        mlp_hidden_size = original_config["mlp_ratio"] * hidden_size
    if mlp_hidden_size % 2 != 0:
        raise ValueError("The fused SwiGLU projection must have an even output size.")

    num_key_value_heads = original_config.get("n_kv_heads")
    if num_key_value_heads is None:
        num_key_value_heads = 1 if original_config.get("multi_query_attention") else original_config["n_heads"]

    return Olmo1124Config(
        vocab_size=original_config.get("embedding_size") or original_config["vocab_size"],
        hidden_size=hidden_size,
        intermediate_size=mlp_hidden_size // 2,
        num_hidden_layers=original_config["n_layers"],
        num_attention_heads=original_config["n_heads"],
        num_key_value_heads=num_key_value_heads,
        hidden_act="silu",
        max_position_embeddings=original_config["max_sequence_length"],
        initializer_range=float(original_config.get("init_std", 0.02)),
        rms_norm_eps=float(original_config["layer_norm_eps"]),
        pad_token_id=original_config["pad_token_id"],
        bos_token_id=None,
        eos_token_id=original_config["eos_token_id"],
        tie_word_embeddings=original_config["weight_tying"],
        rope_theta=float(original_config["rope_theta"]),
        attention_bias=False,
        attention_dropout=float(original_config["attention_dropout"]),
    )


def _convert_weights(state_dict, config):
    converted = {
        "model.embed_tokens.weight": state_dict["transformer.wte.weight"],
        "model.norm.weight": state_dict["transformer.ln_f.weight"],
    }
    consumed = {"transformer.wte.weight", "transformer.ln_f.weight"}
    hidden_size = config.hidden_size
    head_dim = hidden_size // config.num_attention_heads
    kv_size = config.num_key_value_heads * head_dim

    for layer_idx in range(config.num_hidden_layers):
        source = f"transformer.blocks.{layer_idx}"
        target = f"model.layers.{layer_idx}"
        qkv = state_dict[f"{source}.att_proj.weight"]
        query, key, value = qkv.split((hidden_size, kv_size, kv_size), dim=0)
        converted[f"{target}.self_attn.q_proj.weight"] = query.clone()
        converted[f"{target}.self_attn.k_proj.weight"] = key.clone()
        converted[f"{target}.self_attn.v_proj.weight"] = value.clone()
        converted[f"{target}.self_attn.o_proj.weight"] = state_dict[f"{source}.attn_out.weight"]
        converted[f"{target}.self_attn.q_norm.weight"] = state_dict[f"{source}.q_norm.weight"]
        converted[f"{target}.self_attn.k_norm.weight"] = state_dict[f"{source}.k_norm.weight"]
        converted[f"{target}.input_layernorm.weight"] = state_dict[f"{source}.attn_norm.weight"]
        converted[f"{target}.post_attention_layernorm.weight"] = state_dict[f"{source}.ff_norm.weight"]

        up, gate = state_dict[f"{source}.ff_proj.weight"].chunk(2, dim=0)
        converted[f"{target}.mlp.up_proj.weight"] = up.clone()
        converted[f"{target}.mlp.gate_proj.weight"] = gate.clone()
        converted[f"{target}.mlp.down_proj.weight"] = state_dict[f"{source}.ff_out.weight"]
        consumed.update(
            {
                f"{source}.att_proj.weight",
                f"{source}.attn_out.weight",
                f"{source}.q_norm.weight",
                f"{source}.k_norm.weight",
                f"{source}.attn_norm.weight",
                f"{source}.ff_norm.weight",
                f"{source}.ff_proj.weight",
                f"{source}.ff_out.weight",
            }
        )

    if config.tie_word_embeddings:
        converted["lm_head.weight"] = state_dict["transformer.wte.weight"]
    else:
        converted["lm_head.weight"] = state_dict["transformer.ff_out.weight"]
        consumed.add("transformer.ff_out.weight")

    unexpected = set(state_dict) - consumed
    missing = consumed - set(state_dict)
    if missing or unexpected:
        raise ValueError(f"Checkpoint key mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
    return converted


def convert_checkpoint(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    with (input_dir / "config.yaml").open() as file:
        original_config = yaml.safe_load(file)
    if "model" in original_config:
        original_config = original_config["model"]
    config = _convert_config(original_config)

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = input_dir / "model.pt"
    if not checkpoint_path.exists():
        config.save_pretrained(output_dir)
        return

    state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    converted = _convert_weights(state_dict, config)
    with torch.device("meta"):
        model = Olmo1124ForCausalLM(config)
    model.load_state_dict(converted, strict=True, assign=True)
    # The original training checkpoints may store lower-precision weights. Loading them into the original model's
    # default float32 modules produces a float32 model, so use that same dtype here.
    model.float()
    model.save_pretrained(output_dir, safe_serialization=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing OLMo's config.yaml and model.pt.")
    parser.add_argument("--output_dir", required=True, help="Directory in which to save the converted model.")
    args = parser.parse_args()
    convert_checkpoint(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
