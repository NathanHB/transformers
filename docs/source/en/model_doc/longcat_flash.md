<!--Copyright 2025 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on 2025-09-01 and added to Hugging Face Transformers on 2025-09-17.*

# LongCat-Flash

## Overview

[LongCat-Flash](https://huggingface.co/papers/2509.01322) is a Mixture-of-Experts language model developed by Meituan. It combines multi-head latent attention (MLA), a shortcut-connected MoE block, and parameter-free identity experts. Each decoder block contains two attention and dense MLP sublayers, with the MoE computed between them and added through the shortcut connection.

The released [meituan-longcat/LongCat-Flash-Chat](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat) checkpoint uses remote code. Convert it to a native checkpoint before loading it without `trust_remote_code`:

```bash
python src/transformers/models/longcat_flash/convert_longcat_flash_to_hf.py \
    --input_dir ./LongCat-Flash-Chat \
    --output_dir ./LongCat-Flash-Chat-hf
```

The converter preserves all model tensors and copies the tokenizer and generation configuration. You can then load and generate with the model using the standard classes:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "./LongCat-Flash-Chat-hf"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint, dtype=torch.bfloat16, device_map="auto")

messages = [{"role": "user", "content": "What is the capital of France?"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=64)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

## LongcatFlashConfig

[[autodoc]] LongcatFlashConfig

## LongcatFlashModel

[[autodoc]] LongcatFlashModel
    - forward

## LongcatFlashForCausalLM

[[autodoc]] LongcatFlashForCausalLM
    - forward
