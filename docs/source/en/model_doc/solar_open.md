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
*This model was released on 2025-12-10 and added to Hugging Face Transformers on 2026-12-09.*

# Solar Open

## Overview

[Solar Open](https://huggingface.co/upstage/Solar-Open-100B) is a 102B-parameter decoder-only language model from
Upstage. It uses grouped-query attention, YaRN-scaled rotary position embeddings, and a mixture-of-experts feed-forward
layer in every decoder layer. Each token is routed to 8 of 128 routed experts and also passes through a shared expert.
The router uses grouped top-k selection with a learned score-correction bias.

The released checkpoint can be loaded directly; its per-expert weights are converted to the fused expert layout while
loading.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "upstage/Solar-Open-100B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "Who are you?"}]
inputs = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
).to(model.device)
generated_ids = model.generate(**inputs, max_new_tokens=128)
print(tokenizer.decode(generated_ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True))
```

## SolarOpenConfig

[[autodoc]] SolarOpenConfig

## SolarOpenModel

[[autodoc]] SolarOpenModel
    - forward

## SolarOpenForCausalLM

[[autodoc]] SolarOpenForCausalLM
    - forward
