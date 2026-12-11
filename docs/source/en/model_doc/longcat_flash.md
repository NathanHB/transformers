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
*This model was released on {release_date} and added to Hugging Face Transformers on 2025-12-01.*

# LongCat-Flash

## Overview

LongCat-Flash is a mixture-of-experts causal language model from Meituan. It uses multi-head latent attention (MLA),
two attention sublayers per decoder block, and a router that selects both trained experts and parameter-free identity
experts. The released checkpoint is [meituan-longcat/LongCat-Flash-Chat](https://huggingface.co/meituan-longcat/LongCat-Flash-Chat).

The released checkpoint uses remote-code configuration metadata. After downloading it, convert the configuration and
copy its safetensors files to a native checkpoint directory:

```bash
python src/transformers/models/longcat_flash/convert_longcat_flash.py \
    --input_dir /path/to/LongCat-Flash-Chat \
    --output_dir /path/to/LongCat-Flash-Chat-native
```

The tensor names and layouts are unchanged by conversion. The converted directory can be loaded without
`trust_remote_code`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "/path/to/LongCat-Flash-Chat-native"
tokenizer = AutoTokenizer.from_pretrained("/path/to/LongCat-Flash-Chat")
model = AutoModelForCausalLM.from_pretrained(checkpoint, device_map="auto")
```

## LongcatFlashConfig

[[autodoc]] LongcatFlashConfig

## LongcatFlashModel

[[autodoc]] LongcatFlashModel
    - forward

## LongcatFlashForCausalLM

[[autodoc]] LongcatFlashForCausalLM
    - forward
