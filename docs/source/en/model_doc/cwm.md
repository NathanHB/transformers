<!--Copyright 2025 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be rendered properly in your Markdown viewer.

-->
*This model was released on {release_date} and added to Hugging Face Transformers on 2026-12-09.*

# CWM

[CWM (Code World Model)](https://huggingface.co/facebook/cwm) is a dense decoder-only language model from Meta for code generation and reasoning about code. It uses grouped-query attention, Llama-3 RoPE scaling, and a 3:1 pattern of sliding-window and full-attention layers. The final layer uses full attention.

The released checkpoint uses the Llama configuration and weight naming conventions. Convert its model type before loading it with the dedicated CWM classes:

```bash
python src/transformers/models/cwm/convert_cwm_weights_to_hf.py \
    --input_dir /path/to/facebook-cwm \
    --output_dir /path/to/cwm-converted
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "/path/to/cwm-converted"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint)
inputs = tokenizer("Write a Python function that computes factorials.", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## CwmConfig

[[autodoc]] CwmConfig

## CwmForCausalLM

[[autodoc]] CwmForCausalLM
    - forward

## CwmModel

[[autodoc]] CwmModel
    - forward

## CwmPreTrainedModel

[[autodoc]] CwmPreTrainedModel
