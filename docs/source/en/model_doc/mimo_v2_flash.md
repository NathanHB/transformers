<!--Copyright 2025 Xiaomi Corporation and The HuggingFace Team. All rights reserved.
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

# MiMo-V2-Flash

MiMo-V2-Flash is Xiaomi's mixture-of-experts causal language model. Its decoder layers combine:

- full and sliding-window attention, scheduled per layer;
- partial rotary position embeddings with different bases for the two attention types;
- per-head attention sink logits on sliding-window layers and scaling of value states;
- SwiGLU dense and routed-MoE MLPs, with sigmoid scores and auxiliary-loss-free expert selection.

The released checkpoint uses the native `mimo_v2_flash` model type. Loading it with the classes below applies the
built-in weight conversion that packs each MoE layer's expert projections into fused tensors.

## Usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "XiaomiMiMo/MiMo-V2-Flash"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    dtype=torch.bfloat16,
    device_map="auto",
)

prompt = "The capital of France is"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
generated = model.generate(**inputs, max_new_tokens=20, do_sample=False)
print(tokenizer.decode(generated[0], skip_special_tokens=True))
```

## MiMoV2FlashConfig

[[autodoc]] MiMoV2FlashConfig

## MiMoV2FlashModel

[[autodoc]] MiMoV2FlashModel
    - forward

## MiMoV2FlashForCausalLM

[[autodoc]] MiMoV2FlashForCausalLM
    - forward
