<!--Copyright 2025 MiniMax AI and The HuggingFace Team. All rights reserved.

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

<div class="flex flex-wrap space-x-1">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-DE3412?style=flat&logo=pytorch&logoColor=white">
<img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat">
<img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
</div>

## Overview

MiniMax-Text-01 is a decoder-only language model from MiniMax AI. It combines Lightning Attention, full softmax
attention, and top-2 sparse mixture-of-experts layers. Lightning Attention maintains a constant-size recurrent state
during decoding, while full-attention layers use grouped-query attention and partial rotary position embeddings.
The `layer_types` configuration field specifies which attention mechanism each decoder layer uses.

The native implementation supports causal attention masks, left padding, gradient checkpointing, and cached
generation. The released checkpoint loads directly without remote code. A conversion utility is also available for
downloaded checkpoints; with weights present, every checkpoint tensor is checked strictly, and a config-only directory
produces just the converted configuration.

```python
>>> from transformers import AutoModelForCausalLM, AutoTokenizer

>>> model = AutoModelForCausalLM.from_pretrained("MiniMaxAI/MiniMax-Text-01", revision="c07865bfdb4d")
>>> tokenizer = AutoTokenizer.from_pretrained("MiniMaxAI/MiniMax-Text-01", revision="c07865bfdb4d")
>>> inputs = tokenizer("MiniMax combines", return_tensors="pt")
>>> generated = model.generate(**inputs, max_new_tokens=30)
```

## MiniMaxConfig

[[autodoc]] MiniMaxConfig

## MiniMaxModel

[[autodoc]] MiniMaxModel
    - forward

## MiniMaxForCausalLM

[[autodoc]] MiniMaxForCausalLM
    - forward
