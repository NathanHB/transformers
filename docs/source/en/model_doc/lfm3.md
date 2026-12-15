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
*This model was contributed to Hugging Face Transformers on 2026-12-14.*

# LFM3

## Overview

[LFM3](https://www.liquid.ai/blog/lfm3) is a family of Liquid Foundation Models developed by Liquid AI for local agents and specialized applications. LFM3-1.7B is a text-only model with a 256K-token context window.

## Architecture

LFM3 combines three layer types: gated short convolutions, grouped-query full attention, and grouped-query sliding-window attention. Attention layers use QK RMSNorm, partial rotary embeddings on full-attention layers, and a sigmoid output gate. Each operator and feed-forward output can also use sandwich normalization before entering the residual stream.

LFM3-1.7B has 24 layers: 13 gated short convolutions, five sliding-window attention layers, and six full-attention layers. The native `layer_types` configuration describes the schedule explicitly.

## Example

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "LiquidAI/LFM3-1.7B"
model = AutoModelForCausalLM.from_pretrained(model_id, dtype="bfloat16", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_id)

input_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is C. elegans?"}],
    add_generation_prompt=True,
    return_tensors="pt",
).to(model.device)
output = model.generate(input_ids, max_new_tokens=128)

print(tokenizer.decode(output[0, input_ids.shape[1] :], skip_special_tokens=True))
```

## Notes

- Use left padding for batched generation. See [Padding side](../llm_tutorial#padding-side).
- Packed documents are represented by `position_ids` restarting at zero. Packed prompts cannot be continued with a cache shared across documents; generate each document in its own row of a left-padded batch instead.

## Lfm3Config

[[autodoc]] Lfm3Config

## Lfm3Model

[[autodoc]] Lfm3Model
    - forward

## Lfm3ForCausalLM

[[autodoc]] Lfm3ForCausalLM
    - forward
