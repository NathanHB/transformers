<!--Copyright 2025 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an
"AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->
*This model was released on {release_date} and added to Hugging Face Transformers on 2026-12-09.*

# NanoChat

## Overview

NanoChat is a decoder-only Transformer language model with rotary position embeddings, parameter-free RMS normalization,
query/key normalization, grouped-query attention, ReLU-squared MLPs, untied token embeddings, and softcapped output
logits.

Native NanoChat checkpoints consist of a `model_<step>.pt` file and a `meta_<step>.json` file. Convert them with:

```bash
python src/transformers/models/nanochat/convert_nanochat_weights_to_hf.py \
    --input_dir /path/to/native/checkpoint \
    --output_dir /path/to/converted/checkpoint
```

The converted checkpoint can be loaded with [`AutoModelForCausalLM`] or [`NanoChatForCausalLM`]. The converter also
accepts a directory containing only `meta_<step>.json`, in which case it writes only the Transformers configuration.

## NanoChatConfig

[[autodoc]] NanoChatConfig

## NanoChatModel

[[autodoc]] NanoChatModel
    - forward

## NanoChatForCausalLM

[[autodoc]] NanoChatForCausalLM
    - forward
