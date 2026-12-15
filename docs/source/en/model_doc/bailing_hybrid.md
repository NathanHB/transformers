<!--Copyright 2026 Ant Group and The HuggingFace Inc. team. All rights reserved.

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

Bailing Hybrid is the architecture used by [Ling-3.0-flash](https://huggingface.co/inclusionAI/Ling-3.0-flash), Ant
Group's sparse hybrid-attention language model. Most decoder layers use Kimi Delta Attention (KDA), whose short
convolutions and channel-wise forget gates maintain a recurrent state. Periodic and trailing layers use multi-head
latent attention (MLA) with interleaved rotary embeddings and a head-wise output gate. The feed-forward network starts
with dense layers and then uses grouped top-k routing across experts, with an additional shared expert in each sparse
block.

The native implementation loads the released checkpoint directly; no remote code is required. The checkpoint's layer
schedule is exposed through the standard `layer_types` and `mlp_layer_types` config fields. KDA uses a pure PyTorch
fallback on CPU and can dispatch to compatible kernels when they are installed.

## Usage examples

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "inclusionAI/Ling-3.0-flash"
model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(model_name)

messages = [{"role": "user", "content": "Explain hybrid attention in two sentences."}]
inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to(model.device)
generated = model.generate(**inputs, max_new_tokens=64)
new_tokens = generated[0, inputs.input_ids.shape[1] :]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
```

## Notes

- Use left padding for batched generation. Padded states are zeroed before the KDA convolutions so they cannot leak
  into real tokens' recurrent windows.
- The final layer in the checkpoint is a multi-token-prediction module. It is used when labels are supplied, but not
  during ordinary causal-LM inference.

## BailingHybridConfig

[[autodoc]] BailingHybridConfig

## BailingHybridModel

[[autodoc]] BailingHybridModel
    - forward

## BailingHybridForCausalLM

[[autodoc]] BailingHybridForCausalLM
    - forward
