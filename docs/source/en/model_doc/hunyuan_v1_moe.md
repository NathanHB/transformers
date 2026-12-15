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
*This model was released on 2025-06-27 and added to Hugging Face Transformers on 2025-08-15.*

# HunYuan-A13B

## Overview

HunYuan-A13B is a decoder-only mixture-of-experts language model from Tencent. It has 80B total parameters and 13B
active parameters, grouped-query attention, per-head query/key normalization, and 64 routed experts plus a shared
expert in each layer. The released checkpoint is available as
[`tencent/Hunyuan-A13B-Instruct`](https://huggingface.co/tencent/Hunyuan-A13B-Instruct).

The model uses capacity-limited top-k routing. Routed assignments retain their original top-k priority, and query/key
RMS normalization is applied after rotary position embeddings.

## Usage

Load the released checkpoint directly with the usual auto classes:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "tencent/Hunyuan-A13B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint,
    dtype=torch.bfloat16,
    device_map="auto",
)
inputs = tokenizer("The future of AI is", return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=32)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## HunYuanMoEV1Config

[[autodoc]] HunYuanMoEV1Config

## HunYuanMoEV1Model

[[autodoc]] HunYuanMoEV1Model
    - forward

## HunYuanMoEV1ForCausalLM

[[autodoc]] HunYuanMoEV1ForCausalLM
    - forward
    - generate
