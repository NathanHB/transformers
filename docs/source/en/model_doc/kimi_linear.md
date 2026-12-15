<!--Copyright 2026 Moonshot AI and the HuggingFace Inc. team. All rights reserved.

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

## Overview

Kimi Linear is a hybrid attention architecture developed by Moonshot AI. It combines Kimi Delta Attention (KDA), a
linear-attention mechanism with fine-grained channel-wise gating, and multi-latent attention (MLA). This hybrid design
reduces KV-cache memory use while retaining global-attention layers. The released model also uses sparse mixture-of-experts
layers with a shared expert.

The 48B-A3B checkpoints have 48B total parameters, about 3B active parameters, and support a context length of 1M tokens.
See the [Kimi Linear paper](https://huggingface.co/papers/2510.26692) for architecture and evaluation details.

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "moonshotai/Kimi-Linear-48B-A3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto", dtype="auto")

messages = [{"role": "user", "content": "Is 123 a prime?"}]
input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
generated_ids = model.generate(input_ids=input_ids, max_new_tokens=100)
print(tokenizer.decode(generated_ids[0, input_ids.shape[1]:], skip_special_tokens=True))
```

The checkpoint uses the native `kimi_linear` format and can be loaded directly without remote code. During loading,
its individual expert and short-convolution tensors are fused automatically.

## KimiLinearConfig

[[autodoc]] KimiLinearConfig

## KimiLinearModel

[[autodoc]] KimiLinearModel
    - forward

## KimiLinearForCausalLM

[[autodoc]] KimiLinearForCausalLM
    - forward
