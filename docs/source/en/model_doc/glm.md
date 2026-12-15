<!--Copyright 2024 THUDM and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->

# GLM

## Overview

GLM-4 is a decoder-only language model from THUDM. The Transformers implementation supports the architecture used by
[`THUDM/glm-4-9b-chat`](https://huggingface.co/THUDM/glm-4-9b-chat), with grouped-query attention, partial interleaved
rotary position embeddings, SwiGLU feed-forward layers, and RMS normalization.

The released checkpoint uses the original `chatglm` configuration and fused projection tensors. Convert it before
loading it with the native `glm` classes:

```bash
python src/transformers/models/glm/convert_glm_to_hf.py --input_dir THUDM/glm-4-9b-chat --output_dir glm-4-9b-chat-hf
```

The input directory should contain the files downloaded from `THUDM/glm-4-9b-chat` at revision `eb55a443d665`.
Conversion also works when only `config.json` is present, in which case only the native configuration is written.
After conversion, `AutoConfig` and `AutoModelForCausalLM` load the checkpoint without remote code.

## GlmConfig

[[autodoc]] GlmConfig

## GlmModel

[[autodoc]] GlmModel
    - forward

## GlmForCausalLM

[[autodoc]] GlmForCausalLM
    - forward
