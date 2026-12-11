<!--Copyright 2026 InclusionAI and The HuggingFace Inc. team. All rights reserved.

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

# Bailing Hybrid

## Overview

Bailing Hybrid is the architecture used by InclusionAI's Ling-3.0-flash models. It alternates multi-latent full-attention
layers with Kimi delta attention layers, and uses grouped sigmoid routing over a large set of experts with a shared
expert. The checkpoint also includes a multi-token-prediction layer used when labels are supplied.

The released checkpoint is loaded directly through the standard conversion mapping; remote code is not required.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "inclusionAI/Ling-3.0-flash"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto")

inputs = tokenizer("Give a short introduction to large language models.", return_tensors="pt").to(model.device)
generated = model.generate(**inputs, max_new_tokens=30)
print(tokenizer.decode(generated[0], skip_special_tokens=True))
```

## BailingHybridConfig

[[autodoc]] BailingHybridConfig

## BailingHybridModel

[[autodoc]] BailingHybridModel
    - forward

## BailingHybridForCausalLM

[[autodoc]] BailingHybridForCausalLM
    - forward
