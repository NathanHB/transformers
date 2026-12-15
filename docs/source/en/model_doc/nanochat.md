<!--Copyright 2026 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on 2025-10-16 and added to Hugging Face Transformers on 2026-12-14.*

# NanoChat

NanoChat is a decoder-only Transformer language model. Its architecture uses parameter-free RMSNorm, half-split rotary
position embeddings followed by query/key normalization, grouped-query attention, ReLU² MLPs, untied input/output token
embeddings, and tanh-softcapped float32 logits.

Original NanoChat checkpoints consist of `model_<step>.pt` and `meta_<step>.json`. Download and convert the released
d32 checkpoint, then load it with [`AutoModelForCausalLM`]:

```py
import tempfile
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM
from transformers.models.nanochat.convert_nanochat_to_hf import convert_checkpoint

native_checkpoint = snapshot_download("karpathy/nanochat-d32")
with tempfile.TemporaryDirectory() as converted_checkpoint:
    convert_checkpoint(Path(native_checkpoint), Path(converted_checkpoint))
    model = AutoModelForCausalLM.from_pretrained(converted_checkpoint)
    input_ids = torch.tensor([[1, 306, 4658, 278]])
    print(model.generate(input_ids, max_new_tokens=20))
```

The same conversion is available through `convert_nanochat_to_hf.py --input_dir --output_dir`. The converter also
accepts a directory containing only `meta_<step>.json`, in which case it writes only `config.json`. The resulting
configuration can be loaded with [`AutoConfig`].

## NanoChatConfig

[[autodoc]] NanoChatConfig

## NanoChatModel

[[autodoc]] NanoChatModel
    - forward

## NanoChatForCausalLM

[[autodoc]] NanoChatForCausalLM
    - forward
