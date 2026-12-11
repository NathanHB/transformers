<!--Copyright 2025 NVIDIA and the HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on {release_date} and added to Hugging Face Transformers on 2026-12-09.*

# Nemotron-H

Nemotron-H is a decoder-only language model that interleaves Mamba-2, grouped-query attention, dense MLP, and
mixture-of-experts blocks. The block layout is specified by `hybrid_override_pattern` in [`NemotronHConfig`].
MoE blocks combine sigmoid-routed ReLU-squared experts with a shared expert.

The example below uses [nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16).

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, device_map="auto")
inputs = tokenizer("The capital of France is", return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=20)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

The model uses a hybrid cache containing key-value states for attention layers and convolution and state-space
states for Mamba layers. The pure PyTorch implementation runs on CPU; CUDA builds can additionally use the
`mamba-ssm` and `causal-conv1d` kernels.

## NemotronHConfig

[[autodoc]] NemotronHConfig

## NemotronHModel

[[autodoc]] NemotronHModel
    - forward

## NemotronHForCausalLM

[[autodoc]] NemotronHForCausalLM
    - forward
