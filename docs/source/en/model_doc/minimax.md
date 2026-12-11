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

# MiniMax

## Overview

MiniMax-Text-01 is a decoder-only language model combining Lightning Attention, full softmax attention, and
mixture-of-experts feed-forward layers. Lightning Attention layers use a decayed linear recurrence, while every
eighth layer of the released model uses full causal attention with grouped-query attention and partial rotary
embeddings.

The released checkpoint is available at [MiniMaxAI/MiniMax-Text-01](https://huggingface.co/MiniMaxAI/MiniMax-Text-01).
Convert its Hub-format configuration and weights with
`src/transformers/models/minimax/convert_minimax_text_01_to_hf.py --input_dir <checkpoint> --output_dir <converted>`.

## MiniMaxConfig

[[autodoc]] MiniMaxConfig

## MiniMaxModel

[[autodoc]] MiniMaxModel
    - forward

## MiniMaxForCausalLM

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

# Use the directory produced by the conversion command above.
model = AutoModelForCausalLM.from_pretrained("/path/to/converted-minimax")
tokenizer = AutoTokenizer.from_pretrained("MiniMaxAI/MiniMax-Text-01")
inputs = tokenizer("Hello, how are you?", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=32)
print(tokenizer.batch_decode(outputs, skip_special_tokens=True)[0])
```

[[autodoc]] MiniMaxForCausalLM
    - forward
