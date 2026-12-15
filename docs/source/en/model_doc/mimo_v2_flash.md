<!--Copyright 2025 Xiaomi Corporation and the HuggingFace Team. All rights reserved.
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

# MiMo-V2-Flash

MiMo-V2-Flash is Xiaomi's mixture-of-experts causal language model. Its architecture combines:

- Alternating full and 128-token sliding-window attention, with separate query/key/value head counts and RoPE bases.
- Partial rotary embeddings, value scaling, and learned attention-sink logits on sliding-window layers.
- Sigmoid-scored, auxiliary-loss-free top-k expert routing with grouped expert selection.
- A dense first feed-forward layer followed by routed MoE layers.

The released per-expert tensors are converted automatically to Transformers' fused expert layout during loading.
The auxiliary MTP weights in the released repository are not part of `MiMoV2FlashForCausalLM` and are ignored.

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

## Attention backends

Eager attention implements the released sink-softmax computation. As in the released implementation, generic SDPA
receives but does not consume the sink keyword. FlashAttention and flex attention are not enabled for this model.
Standard `attention_mask` padding and `position_ids` conventions apply to both full and sliding-window layers.

## MiMoV2FlashConfig

[[autodoc]] MiMoV2FlashConfig

## MiMoV2FlashModel

[[autodoc]] MiMoV2FlashModel
    - forward

## MiMoV2FlashForCausalLM

[[autodoc]] MiMoV2FlashForCausalLM
    - forward
