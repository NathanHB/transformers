<!--Copyright 2025 Upstage AI and the HuggingFace Inc. team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on 2026-01-11 and added to Hugging Face Transformers on 2026-12-14.*

# Solar Open

## Overview

[Solar Open](https://huggingface.co/upstage/Solar-Open-100B) is a decoder-only mixture-of-experts language model from
Upstage, described in the [Solar Open Technical Report](https://huggingface.co/papers/2601.07022). Solar-Open-100B has
102.6B total parameters and activates about 12B parameters per token. Each Transformer
layer uses grouped-query attention and a feed-forward block with 128 routed experts, of which eight are selected per
token, plus one shared expert. The model uses YaRN-scaled rotary position embeddings and supports a 128K-token context.

The example below loads the released checkpoint without remote code.

```python
import torch
from transformers import AutoTokenizer, SolarOpenForCausalLM

checkpoint = "upstage/Solar-Open-100B"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = SolarOpenForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, device_map="auto")
inputs = tokenizer("Solar Open is", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=30, do_sample=False)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## SolarOpenConfig

[[autodoc]] SolarOpenConfig

## SolarOpenModel

[[autodoc]] SolarOpenModel
    - forward

## SolarOpenForCausalLM

[[autodoc]] SolarOpenForCausalLM
    - forward
