<!--Copyright 2026 The HuggingFace Inc. team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on 2026-05-18 and added to Hugging Face Transformers on 2026-05-18.*

# HRM-Text

## Overview

HRM-Text is a decoder-only language model with two recurrent transformer stacks. A low-level (L) stack runs for
`l_cycles` iterations before each high-level (H) stack update, and the pair repeats for `h_cycles` iterations. Each
stack contains `num_hidden_layers`; this value is per stack, rather than the total number of recurrent executions.
The architecture also uses gated attention, scaled token embeddings, rotary position embeddings, and parameter-free
RMS normalization.

Convert an original local checkpoint before loading it. Conversion does not require network access and can also write
a configuration from a config-only directory:

```bash
python src/transformers/models/hrm_text/convert_hrm_text_to_hf.py \
  --input_dir /path/to/original/checkpoint \
  --output_dir /path/to/converted/checkpoint
```

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("/path/to/converted/checkpoint")
outputs = model.generate(input_ids, max_new_tokens=32)
```

## Prefix LM attention

Attention is causal by default, including when `prefix_lm=True`. To make a prefix bidirectional, mark its tokens with
`prefix_lm_mask` or pass the number of non-padding prefix tokens in each sequence with `prefix_lens`:

```python
prefix_lm_mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool)
logits = model(input_ids, prefix_lm_mask=prefix_lm_mask).logits
```

Only prefix queries attend bidirectionally to other prefix tokens. Tokens after the prefix remain causal. With left
padding, `prefix_lens` counts real tokens, excluding padding.

## HrmTextConfig

[[autodoc]] HrmTextConfig

## HrmTextModel

[[autodoc]] HrmTextModel

## HrmTextForCausalLM

[[autodoc]] HrmTextForCausalLM
