<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-09.*

# DeepSeek-V3.2-Exp

## Overview

DeepSeek-V3.2-Exp is DeepSeek's experimental sparse-attention model. It combines multi-head latent attention (MLA)
and mixture-of-experts (MoE) layers with a lightning indexer. For every query, the indexer scores previous keys and
selects the top-k entries that participate in attention, substantially reducing the attention cost at long context
lengths.

The Transformers implementation uses the released checkpoint format directly. FP8 weight scales are consumed during
loading, and routed experts are fused into the standard Transformers expert layout. On CPU, FP8 weights are
dequantized automatically; activations are not rounded to FP8.

The model supports regular and static caches. In addition to the expanded attention keys and values, the cache holds
the latent MLA keys and lightning-indexer keys required for efficient single-token decoding.

## Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "deepseek-ai/DeepSeek-V3.2-Exp"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto", dtype=torch.bfloat16)

messages = [{"role": "user", "content": "Explain sparse attention in one sentence."}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=64)
print(tokenizer.decode(outputs[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## DeepseekV32Config

[[autodoc]] DeepseekV32Config

## DeepseekV32Model

[[autodoc]] DeepseekV32Model
    - forward

## DeepseekV32ForCausalLM

[[autodoc]] DeepseekV32ForCausalLM
    - forward
