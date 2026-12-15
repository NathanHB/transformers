<!--Copyright 2025 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on 2025-12-15 and added to Hugging Face Transformers on 2026-12-14.*

<div style="float: right;">
    <div class="flex flex-wrap space-x-1">
        <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-DE3412?style=flat&logo=pytorch&logoColor=white">
        <img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
    </div>
</div>

# Nemotron-H

Nemotron-H is a decoder-only hybrid language model from NVIDIA. Its blocks combine Mamba2 mixers, causal attention,
dense MLPs, and mixture-of-experts layers with routed and shared experts. The per-layer schedule is available in
[`NemotronHConfig.layer_types`].

The example below uses [nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint,
    dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="sdpa",
)
inputs = tokenizer("The future of AI is", return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=20)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

The original CUDA kernels are used automatically when `mamba-ssm` and `causal-conv1d` are installed and the model is
on a supported GPU. A native PyTorch implementation is used otherwise. Padding should use the tokenizer's left-padding
mode so recurrent and convolutional states can be masked before each Mamba block.

## NemotronHConfig

[[autodoc]] NemotronHConfig

## NemotronHModel

[[autodoc]] NemotronHModel
    - forward

## NemotronHForCausalLM

[[autodoc]] NemotronHForCausalLM
    - forward
