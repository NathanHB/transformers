<!--Copyright 2026 OpenBMB and the HuggingFace Inc. team. All rights reserved.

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

# MiniCPM3

## Overview

[MiniCPM3-4B](https://huggingface.co/openbmb/MiniCPM3-4B) is the third generation of the MiniCPM series developed by
[OpenBMB](https://github.com/OpenBMB/MiniCPM). It is a 4B-parameter decoder-only language model with a 32K context
window. Its architecture combines multi-head latent attention with LongRoPE and scales the embedding, residual, and
language-model head branches.

The original code can be found in the [OpenBMB MiniCPM3-4B repository](https://huggingface.co/openbmb/MiniCPM3-4B).

## Usage example

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "openbmb/MiniCPM3-4B"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "推荐5个北京的景点。"}]
inputs = tokenizer.apply_chat_template(
    messages,
    return_tensors="pt",
    add_generation_prompt=True,
    return_dict=True,
).to(model.device)
outputs = model.generate(**inputs, max_new_tokens=100)
response = tokenizer.decode(outputs[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
```

## MiniCPM3Config

[[autodoc]] MiniCPM3Config

## MiniCPM3Model

[[autodoc]] MiniCPM3Model
    - forward

## MiniCPM3ForCausalLM

[[autodoc]] MiniCPM3ForCausalLM
    - forward

## MiniCPM3ForSequenceClassification

[[autodoc]] MiniCPM3ForSequenceClassification
    - forward
