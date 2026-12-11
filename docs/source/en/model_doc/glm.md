<!--Copyright 2024 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# GLM

## Overview

GLM-4 is a decoder-only language model from THUDM. The architecture uses grouped-query attention, interleaved rotary
position embeddings on half of each attention head, and gated SiLU feed-forward layers.

The released `THUDM/glm-4-9b-chat` checkpoint uses remote code with `model_type="chatglm"`. Convert it before loading
it with the native GLM classes:

```bash
python src/transformers/models/glm/convert_glm_weights_to_hf.py \
    --input_dir /path/to/glm-4-9b-chat \
    --output_dir /path/to/glm-4-9b-chat-hf
```

```python
>>> from transformers import AutoModelForCausalLM, AutoTokenizer

>>> model = AutoModelForCausalLM.from_pretrained("/path/to/glm-4-9b-chat-hf")
>>> tokenizer = AutoTokenizer.from_pretrained("/path/to/glm-4-9b-chat-hf", trust_remote_code=True)
>>> inputs = tokenizer("Hello", return_tensors="pt")
>>> outputs = model.generate(**inputs, max_new_tokens=20, do_sample=False)
```

The conversion script can also be used on a directory containing only `config.json` (and optionally the released weight
index). In that case it writes only the converted `config.json`.

## GlmConfig

[[autodoc]] GlmConfig

## GlmModel

[[autodoc]] GlmModel
    - forward

## GlmForCausalLM

[[autodoc]] GlmForCausalLM
    - forward
