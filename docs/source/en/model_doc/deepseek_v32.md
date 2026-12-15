<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->
*This model was contributed to Hugging Face Transformers on 2026-12-14.*

# DeepSeek-V3.2

## Overview

[DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) combines multi-head latent attention (MLA)
with DeepSeek Sparse Attention (DSA). A lightweight indexer selects the keys each query can attend to, while the
feed-forward stack uses dense layers followed by mixture-of-experts layers with shared experts.

The released FP8 checkpoint loads directly with `AutoModelForCausalLM`. Its block-scaled weights are
dequantized during loading, including fused mixture-of-experts projections, and can be used with `AutoTokenizer`.

## DeepseekV32Config

[[autodoc]] DeepseekV32Config

## DeepseekV32Model

[[autodoc]] DeepseekV32Model
    - forward

## DeepseekV32ForCausalLM

[[autodoc]] DeepseekV32ForCausalLM
    - forward
