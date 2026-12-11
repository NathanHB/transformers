<!--Copyright 2025 DeepSeek-AI and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->

# DeepSeek-V3

<div class="flex flex-wrap space-x-1">
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-DE3412?style=flat&logo=pytorch&logoColor=white">
<img alt="SDPA" src="https://img.shields.io/badge/SDPA-DE3412?style=flat&logo=pytorch&logoColor=white">
</div>

## Overview

[DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) is a decoder-only language model developed by DeepSeek-AI.
It combines multi-head latent attention (MLA) with mixture-of-experts feed-forward layers. MLA compresses queries,
keys, and values through low-rank projections. The MoE layers use grouped sigmoid routing with shared experts, while
the first decoder layers are dense. Rotary embeddings use DeepSeek's YaRN configuration.

The released checkpoint uses remote code and FP8 block quantization. Convert it to the native format with:

```bash
python src/transformers/models/deepseek_v3/convert_deepseek_v3.py \
    --input_dir /path/to/DeepSeek-V3 \
    --output_dir /path/to/DeepSeek-V3-native
```

The converter preserves decoder weight names, dequantizes FP8 weights, and removes FP8 scale metadata and the unused
next-token-prediction layer. It can also be run on a directory containing only `config.json` to produce a native config.

```python
>>> from transformers import AutoModelForCausalLM, AutoTokenizer

>>> tokenizer = AutoTokenizer.from_pretrained("/path/to/DeepSeek-V3-native")
>>> model = AutoModelForCausalLM.from_pretrained("/path/to/DeepSeek-V3-native")
>>> inputs = tokenizer("The capital of France is", return_tensors="pt")
>>> output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
>>> tokenizer.decode(output[0], skip_special_tokens=True)
```

## DeepseekV3Config

[[autodoc]] DeepseekV3Config

## DeepseekV3Model

[[autodoc]] DeepseekV3Model
    - forward

## DeepseekV3ForCausalLM

[[autodoc]] DeepseekV3ForCausalLM
    - forward

## DeepseekV3ForSequenceClassification

[[autodoc]] DeepseekV3ForSequenceClassification
    - forward
