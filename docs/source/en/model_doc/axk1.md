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
*This model was contributed to Hugging Face Transformers on 2026-12-14.*

# A.X-K1

## Overview

A.X-K1 is a decoder-only language model from SK Telecom. It combines multi-head latent attention with grouped
mixture-of-experts routing and YaRN rotary position embeddings. MoE layers additionally normalize their output before
the residual connection.

The released checkpoint is loaded directly; the library converts its per-expert weights while loading.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "skt/A.X-K1"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, attn_implementation="eager")
inputs = tokenizer("Hello, how are you?", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=30)
print(tokenizer.batch_decode(outputs, skip_special_tokens=True))
```

## AXK1Config

[[autodoc]] AXK1Config

## AXK1Model

[[autodoc]] AXK1Model
    - forward

## AXK1ForCausalLM

[[autodoc]] AXK1ForCausalLM
    - forward

## AXK1ForSequenceClassification

[[autodoc]] AXK1ForSequenceClassification
    - forward
