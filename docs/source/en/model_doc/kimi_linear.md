<!--Copyright 2026 The HuggingFace Inc. team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was contributed to Hugging Face Transformers on 2026-12-09.*

# Kimi Linear

## Overview

[Kimi-Linear-48B-A3B-Instruct](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct) is a decoder-only
language model from Moonshot AI. Its hybrid decoder combines Kimi Delta Attention (KDA) layers with multi-latent
attention (MLA) layers. KDA uses short convolutions and a per-channel gated delta rule, while sparse feed-forward
layers combine routed experts with a shared expert. The released checkpoint contains 48B parameters and activates
approximately 3B parameters per token.

The native `kimi_linear` configuration and checkpoint layout are supported directly. The model uses the standard
Transformers cache, attention-mask, and generation APIs.

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "moonshotai/Kimi-Linear-48B-A3B-Instruct",
    device_map="auto",
)
```

## KimiLinearConfig

[[autodoc]] KimiLinearConfig

## KimiLinearModel

[[autodoc]] KimiLinearModel

## KimiLinearForCausalLM

[[autodoc]] KimiLinearForCausalLM
