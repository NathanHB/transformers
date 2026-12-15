<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on 2026-12-14 and added to Hugging Face Transformers on 2026-12-14.*

# HRM-Text

## Overview

HRM-Text is a decoder-only language model that applies two transformer stacks recurrently. Each high-level (H) cycle
runs several low-level (L) iterations before updating the high-level state. `num_hidden_layers` counts the layers in
each stack, not the total number of recurrent applications.

The attention projection fuses an output gate, query, key, and value. RMS normalization is parameter-free, and token
embeddings are scaled before entering the recurrent stacks.

## Prefix LM inputs

Set `prefix_lm=True` in the configuration to enable prefix-LM attention. Pass a boolean `prefix_mask` with the same
shape as `input_ids`; tokens marked `True` attend bidirectionally to other prefix tokens, while suffix tokens remain
causal. Padding is specified independently with `attention_mask`.

If `prefix_mask` is omitted, every token uses causal attention, including when `prefix_lm=True`.

```python
import torch
from transformers import HrmTextForCausalLM, HrmTextConfig

config = HrmTextConfig(prefix_lm=True)
model = HrmTextForCausalLM(config).eval()
input_ids = torch.tensor([[4, 8, 15, 16, 23, 42]])
prefix_mask = torch.tensor([[True, True, True, False, False, False]])

with torch.no_grad():
    outputs = model(input_ids, prefix_mask=prefix_mask)
```

## Converting an original checkpoint

The converter accepts the original training configuration and distributed checkpoint. It also works when only the
configuration files are present, in which case it writes only `config.json`.

```bash
python src/transformers/models/hrm_text/convert_hrm_text_to_hf.py \
    --input_dir ./original-checkpoint \
    --output_dir ./hrm-text-hf
```

The resulting directory is directly compatible with `AutoConfig` and `AutoModelForCausalLM`.

## HrmTextConfig

[[autodoc]] HrmTextConfig

## HrmTextModel

[[autodoc]] HrmTextModel
    - forward

## HrmTextForCausalLM

[[autodoc]] HrmTextForCausalLM
    - forward
