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
*This model was released on 2025-06-27 and added to Hugging Face Transformers on 2025-07-01.*

# HunYuan MoE V1

## Overview

HunYuan MoE V1 is the architecture used by Tencent's Hunyuan-A13B models. It combines grouped-query attention with
query/key RMS normalization and a mixture-of-experts MLP in every decoder layer. Each layer has routed experts and a
shared expert. The router uses capacity-based top-k dispatch, matching the released implementation.

The released remote-code checkpoint can be converted without changing any tensor names or layouts:

```bash
python src/transformers/models/hunyuan_v1_moe/convert_hunyuan_v1_moe_to_hf.py \
    --input_dir /path/to/Hunyuan-A13B-Instruct \
    --output_dir /path/to/converted-checkpoint
```

The converted checkpoint can then be loaded directly:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("/path/to/converted-checkpoint")
tokenizer = AutoTokenizer.from_pretrained("tencent/Hunyuan-A13B-Instruct")
```

## HunYuanMoEV1Config

[[autodoc]] HunYuanMoEV1Config

## HunYuanMoEV1Model

[[autodoc]] HunYuanMoEV1Model
    - forward

## HunYuanMoEV1ForCausalLM

[[autodoc]] HunYuanMoEV1ForCausalLM
    - forward
