<!--Copyright 2024 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# Phi-3.5-MoE

## Overview

Phi-3.5-MoE is Microsoft's decoder-only mixture-of-experts language model. The released
[`microsoft/Phi-3.5-MoE-instruct`](https://huggingface.co/microsoft/Phi-3.5-MoE-instruct) checkpoint has 16 experts
per decoder layer and routes each token to two experts. It uses grouped-query attention, biased linear projections,
layer normalization, and LongRoPE position embeddings with separate short- and long-context scaling factors.

The native implementation supports the released configuration and safetensors directly, without remote code.

## Usage

```python
>>> from transformers import AutoModelForCausalLM, AutoTokenizer

>>> model = AutoModelForCausalLM.from_pretrained("microsoft/Phi-3.5-MoE-instruct")
>>> tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3.5-MoE-instruct")

>>> messages = [{"role": "user", "content": "Can you provide ways to eat combinations of bananas and dragonfruits?"}]
>>> inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
>>> outputs = model.generate(inputs, max_new_tokens=32)
>>> text = tokenizer.batch_decode(outputs)[0]
```

## PhimoeConfig

[[autodoc]] PhimoeConfig

<frameworkcontent>
<pt>

## PhimoeModel

[[autodoc]] PhimoeModel
    - forward

## PhimoeForCausalLM

[[autodoc]] PhimoeForCausalLM
    - forward
    - generate

## PhimoeForSequenceClassification

[[autodoc]] PhimoeForSequenceClassification
    - forward

</pt>
</frameworkcontent>
