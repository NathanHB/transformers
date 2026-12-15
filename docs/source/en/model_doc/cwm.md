<!--Copyright 2025 Meta Platforms, Inc. and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on 2025-09-25 and added to Hugging Face Transformers on 2026-12-14.*

# CWM

[CWM (Code World Model)](https://huggingface.co/facebook/cwm) is a 32B-parameter decoder-only language model from Meta for code generation and reasoning about program execution. It uses grouped-query attention, SwiGLU feed-forward layers, scaled rotary position embeddings, and alternating full and sliding-window attention. Every fourth layer uses full attention, the other layers use an 8192-token sliding window, and the final layer uses full attention.

The released checkpoint uses the Llama weight layout and `model_type`. Convert its configuration to the native CWM format before loading it with the auto classes:

```bash
python src/transformers/models/cwm/convert_cwm_to_hf.py \
    --input_dir cwm \
    --output_dir cwm-transformers
```

```py
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("cwm-transformers", dtype="bfloat16")
tokenizer = AutoTokenizer.from_pretrained("facebook/cwm", revision="35e58094e5")
inputs = tokenizer("def fibonacci(n):", return_tensors="pt")
generated = model.generate(**inputs, max_new_tokens=50)
print(tokenizer.decode(generated[0], skip_special_tokens=True))
```

The model class can also load the released layout directly:

```py
from transformers import CwmForCausalLM

model = CwmForCausalLM.from_pretrained("facebook/cwm", revision="35e58094e5", dtype="bfloat16")
```

## CwmConfig

[[autodoc]] CwmConfig

## CwmModel

[[autodoc]] CwmModel
    - forward

## CwmForCausalLM

[[autodoc]] CwmForCausalLM
    - forward
