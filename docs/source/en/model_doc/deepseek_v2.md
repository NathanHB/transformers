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

DeepSeek-V2 was introduced in [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://huggingface.co/papers/2405.04434) by DeepSeek-AI. It combines Multi-head Latent Attention (MLA) with a mixture-of-experts feed-forward network. MLA compresses the key/value projections into a latent vector, while DeepSeekMoE combines routed experts with shared experts.

The released checkpoint uses the same parameter names as this implementation. Convert its config and safetensors files without loading the full model into memory:

```bash
python src/transformers/models/deepseek_v2/convert_deepseek_v2_to_hf.py \
    --input_dir /path/to/DeepSeek-V2 \
    --output_dir /path/to/DeepSeek-V2-hf
```

The converted checkpoint can be loaded directly:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

checkpoint = "/path/to/DeepSeek-V2-hf"
tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V2")
model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, device_map="auto")
inputs = tokenizer("DeepSeek-V2 is", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=30)
print(tokenizer.decode(outputs[0]))
```

## DeepseekV2Config

[[autodoc]] DeepseekV2Config

## DeepseekV2Model

[[autodoc]] DeepseekV2Model
    - forward

## DeepseekV2ForCausalLM

[[autodoc]] DeepseekV2ForCausalLM
    - forward
