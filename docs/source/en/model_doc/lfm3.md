<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-09.*

# LFM3

## Overview

LFM3 is a Liquid Foundation Model developed by Liquid AI for efficient language modeling. [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) combines gated short-convolution layers with grouped-query attention layers.

## Architecture

Each decoder block contains either a gated depthwise short convolution or an attention operator, followed by a SwiGLU feed-forward network. Attention layers use QK RMS normalization, per-head sigmoid output gates, and either full or sliding-window attention. Full-attention layers use partial rotary position embeddings, while sliding-attention layers use their own RoPE configuration. Convolution layers keep a causal state during cached generation. RMS normalization is applied before each operator and feed-forward network, and to their outputs before the residual additions.

## Example

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "LiquidAI/LFM3-1.7B"
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="bfloat16")
tokenizer = AutoTokenizer.from_pretrained(model_id)

input_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is C. elegans?"}],
    add_generation_prompt=True,
    return_tensors="pt",
)
output = model.generate(input_ids, max_new_tokens=64)
print(tokenizer.decode(output[0, input_ids.shape[1] :], skip_special_tokens=True))
```

## Notes

- Use left padding for batched generation. See [Padding side](../llm_tutorial#padding-side).

## Lfm3Config

[[autodoc]] Lfm3Config

## Lfm3Model

[[autodoc]] Lfm3Model
    - forward

## Lfm3ForCausalLM

[[autodoc]] Lfm3ForCausalLM
    - forward
