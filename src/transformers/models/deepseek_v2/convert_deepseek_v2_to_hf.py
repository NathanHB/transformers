"""Convert a released DeepSeek-V2 checkpoint to the native Transformers layout.

The released weights already use the native module names, so conversion consists of
writing a native config and copying the safetensors files without loading them.
"""

import argparse
import shutil
from pathlib import Path

from transformers import DeepseekV2Config


def convert_deepseek_v2_checkpoint(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = DeepseekV2Config.from_pretrained(input_dir)
    if hasattr(config, "auto_map"):
        delattr(config, "auto_map")
    config.architectures = ["DeepseekV2ForCausalLM"]
    config.save_pretrained(output_dir)

    weight_files = sorted(input_dir.glob("*.safetensors"))
    for weight_file in weight_files:
        destination = output_dir / weight_file.name
        if weight_file.resolve() != destination.resolve():
            shutil.copy2(weight_file, destination)

    index_file = input_dir / "model.safetensors.index.json"
    if weight_files and index_file.exists():
        destination = output_dir / index_file.name
        if index_file.resolve() != destination.resolve():
            shutil.copy2(index_file, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True, help="Directory containing the released DeepSeek-V2 checkpoint")
    parser.add_argument("--output_dir", required=True, help="Directory in which to save the converted checkpoint")
    args = parser.parse_args()
    convert_deepseek_v2_checkpoint(args.input_dir, args.output_dir)
