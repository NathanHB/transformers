<!--Copyright 2025 Liquid AI and the HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# LFM2

## Overview

LFM2 is a family of hybrid decoder-only language models developed by Liquid AI for efficient on-device inference. Its
decoder combines grouped-query attention blocks with double-gated short-convolution blocks. Each block uses RMS
normalization, residual connections, and a SwiGLU feed-forward network.

The native implementation supports the released [LiquidAI/LFM2-1.2B](https://huggingface.co/LiquidAI/LFM2-1.2B)
checkpoint. Convert an original Hub checkpoint with:

```bash
python src/transformers/models/lfm2/convert_lfm2_to_hf.py \
    --input_dir /path/to/LFM2-1.2B \
    --output_dir /path/to/LFM2-1.2B-hf
```

The converted checkpoint can be loaded directly with [`AutoModelForCausalLM`] or [`Lfm2ForCausalLM`]. The converter also
accepts a directory containing only `config.json`, in which case it writes only the converted configuration.

## Lfm2Config

[[autodoc]] Lfm2Config

## Lfm2Model

[[autodoc]] Lfm2Model
    - forward

## Lfm2ForCausalLM

[[autodoc]] Lfm2ForCausalLM
    - forward
