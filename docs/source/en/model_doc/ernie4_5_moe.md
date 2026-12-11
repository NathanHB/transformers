<!--Copyright 2025 Baidu, Inc. and the HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# ERNIE-4.5-MoE

## Overview

ERNIE-4.5-MoE is a decoder-only language model from Baidu. ERNIE-4.5-21B-A3B combines grouped-query attention with
mixture-of-experts feed-forward layers. Each MoE layer selects six of 64 routed experts and also applies two shared
experts. Its router supports aux-loss-free expert selection through a per-expert correction bias.

The released checkpoint is [`baidu/ERNIE-4.5-21B-A3B-PT`](https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT).
Convert its configuration and weights to the native Transformers format with:

```bash
python src/transformers/models/ernie4_5_moe/convert_ernie4_5_moe_to_hf.py \
  --input_dir /path/to/ERNIE-4.5-21B-A3B-PT \
  --output_dir /path/to/converted-model
```

The converter copies safetensors shards without loading the full model into memory. It can also convert a directory
containing only `config.json`.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("/path/to/converted-model")
tokenizer = AutoTokenizer.from_pretrained("/path/to/converted-model", trust_remote_code=True)
inputs = tokenizer("The future of AI is", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=20)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Ernie4_5_MoEConfig

[[autodoc]] Ernie4_5_MoEConfig

## Ernie4_5_MoEModel

[[autodoc]] Ernie4_5_MoEModel
    - forward

## Ernie4_5_MoEForCausalLM

[[autodoc]] Ernie4_5_MoEForCausalLM
    - forward
