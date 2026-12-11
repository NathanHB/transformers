<!--Copyright 2025 A.X K1 team and the HuggingFace Inc. team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-09.*

# A.X-K1

## Overview

[A.X-K1](https://huggingface.co/skt/A.X-K1) is a 519B-parameter decoder-only mixture-of-experts language model developed by SK Telecom. It has 33B active parameters per token, 61 layers (one dense layer followed by 60 MoE layers), and a context length of 131,072 tokens. The architecture combines multi-head latent attention, grouped sigmoid expert routing with a shared expert, YaRN rotary embeddings, and RMS normalization before and after each MoE block.

The released checkpoint uses the original per-expert weight layout. Transformers converts those tensors to its fused expert layout automatically when loading the checkpoint.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer


tokenizer = AutoTokenizer.from_pretrained("skt/A.X-K1")
model = AutoModelForCausalLM.from_pretrained("skt/A.X-K1", device_map="auto")
inputs = tokenizer("Explain mixture-of-experts routing", return_tensors="pt").to(model.device)
output = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## AXK1Config

[[autodoc]] AXK1Config

## AXK1Model

[[autodoc]] AXK1Model
    - forward

## AXK1ForCausalLM

[[autodoc]] AXK1ForCausalLM
    - forward
