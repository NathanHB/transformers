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

# ERNIE 4.5 MoE

## Overview

ERNIE 4.5 MoE is a decoder-only language model from Baidu. It uses grouped-query attention, interleaved rotary position
embeddings, and mixture-of-experts feed-forward layers with routed and shared experts. The released
[baidu/ERNIE-4.5-21B-A3B-PT](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT) checkpoint can be loaded directly with
[`AutoModelForCausalLM`].

```python
>>> import torch
>>> from transformers import AutoModelForCausalLM

>>> model = AutoModelForCausalLM.from_pretrained("baidu/ERNIE-4.5-21B-A3B-PT")
>>> input_ids = torch.tensor([[1, 306, 4658, 278]])
>>> generated = model.generate(input_ids, max_new_tokens=30, do_sample=False)
```

## Ernie4_5_MoEConfig

[[autodoc]] Ernie4_5_MoEConfig

## Ernie4_5_MoEModel

[[autodoc]] Ernie4_5_MoEModel
    - forward

## Ernie4_5_MoEForCausalLM

[[autodoc]] Ernie4_5_MoEForCausalLM
    - forward
