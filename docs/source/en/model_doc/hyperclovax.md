<!--Copyright 2026 NAVER Corp. and the HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contains specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on 2025-07-21 and added to Hugging Face Transformers on 2026-12-09.*

# HyperCLOVAX

HyperCLOVAX is a decoder-only language model from NAVER. HyperCLOVA X SEED 14B Think combines a dense Transformer
architecture with Peri-Layer Normalization and Maximal Update Parameterization (μP). The model scales its token
embeddings, attention scores, residual branches, and output logits separately, and normalizes each attention and MLP
branch before adding it back to the residual stream.

The released checkpoint is available as [`naver-hyperclovax/HyperCLOVAX-SEED-Think-14B`](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-14B).
It can be loaded directly; its tensor names are compatible with the native implementation. The conversion utility can
also normalize the released remote-code configuration without loading the weights:

```bash
python src/transformers/models/hyperclovax/convert_hyperclovax_to_hf.py \
    --input_dir /path/to/HyperCLOVAX-SEED-Think-14B \
    --output_dir /path/to/converted-model
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint = "naver-hyperclovax/HyperCLOVAX-SEED-Think-14B"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForCausalLM.from_pretrained(checkpoint)

messages = [{"role": "user", "content": "Explain quantum computing in simple terms."}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True))
```

## HyperCLOVAXConfig

[[autodoc]] HyperCLOVAXConfig

## HyperCLOVAXModel

[[autodoc]] HyperCLOVAXModel
    - forward

## HyperCLOVAXForCausalLM

[[autodoc]] HyperCLOVAXForCausalLM
    - forward
