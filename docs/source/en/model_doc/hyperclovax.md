<!--Copyright 2025 NAVER Cloud and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on 2025-07-21 and added to Hugging Face Transformers on 2026-12-14.*

<div class="flex flex-wrap space-x-1">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-DE3412?style=flat&logo=pytorch&logoColor=white">
<img alt="FlashAttention" src="https://img.shields.io/badge/%E2%9A%A1%EF%B8%8E%20FlashAttention-eae0c8?style=flat&logo=pytorch&logoColor=white">
<img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
<img alt="Tensor parallelism" src="https://img.shields.io/badge/Tensor%20parallelism-06b6d4?style=flat&logoColor=white">
</div>

# HyperCLOVAX

HyperCLOVAX SEED is a family of dense causal language models developed by NAVER Cloud. The architecture combines
grouped-query attention and rotary position embeddings with Maximal Update Parameterization (μP) scaling and
peri-layer normalization. In addition to the input and output scaling used by μP, peri-layer normalization applies
RMSNorm after each attention and feed-forward block, before its residual connection.

The example below uses [`AutoModelForCausalLM`] to generate text with HyperCLOVAX SEED Think.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "naver-hyperclovax/HyperCLOVAX-SEED-Think-14B"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype="auto", device_map="auto")

messages = [{"role": "user", "content": "Explain quantum computing in simple terms."}]
input_ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
outputs = model.generate(input_ids, max_new_tokens=128, do_sample=False)
print(tokenizer.decode(outputs[0][input_ids.shape[1]:], skip_special_tokens=True))
```

## HyperCLOVAXConfig

[[autodoc]] HyperCLOVAXConfig

## HyperCLOVAXModel

[[autodoc]] HyperCLOVAXModel
    - forward

## HyperCLOVAXForCausalLM

[[autodoc]] HyperCLOVAXForCausalLM
    - forward

## HyperCLOVAXForSequenceClassification

[[autodoc]] HyperCLOVAXForSequenceClassification
    - forward

## HyperCLOVAXForQuestionAnswering

[[autodoc]] HyperCLOVAXForQuestionAnswering
    - forward

## HyperCLOVAXForTokenClassification

[[autodoc]] HyperCLOVAXForTokenClassification
    - forward
