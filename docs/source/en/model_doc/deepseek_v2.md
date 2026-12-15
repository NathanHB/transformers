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

# DeepSeek-V2

## Overview

DeepSeek-V2 is a Mixture-of-Experts (MoE) language model from DeepSeek-AI, introduced in
[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://github.com/deepseek-ai/DeepSeek-V2/blob/main/deepseek-v2-tech-report.pdf).
It has 236B total parameters, of which 21B are active for each token. Its Multi-head Latent Attention (MLA) uses
low-rank key/value compression, while DeepSeekMoE combines shared experts with group-limited routed experts.

The released [`deepseek-ai/DeepSeek-V2`](https://huggingface.co/deepseek-ai/DeepSeek-V2) checkpoint can be loaded
directly without remote code.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "deepseek-ai/DeepSeek-V2"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto", torch_dtype="bfloat16")

inputs = tokenizer("The capital of France is", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=20)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## DeepseekV2Config

[[autodoc]] DeepseekV2Config

## DeepseekV2Model

[[autodoc]] DeepseekV2Model
    - forward

## DeepseekV2ForCausalLM

[[autodoc]] DeepseekV2ForCausalLM
    - forward
