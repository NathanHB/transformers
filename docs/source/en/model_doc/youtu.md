<!--Copyright 2025 Tencent Youtu Lab and The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on {release_date} and added to Hugging Face Transformers on 2026-12-09.*

# Youtu

[Youtu-LLM](https://huggingface.co/tencent/Youtu-LLM-2B) is a decoder-only language model from Tencent Youtu Lab. It
uses dense feed-forward layers and multi-latent attention (MLA), with low-rank query and key/value projections and
interleaved partial rotary position embeddings. The released 2B model supports a context length of 131,072 tokens.

## Usage

Convert the released checkpoint to the native Transformers format first. The converter also supports config-only
directories, in which case it writes only the converted `config.json`.

```bash
python src/transformers/models/youtu/convert_youtu_checkpoint.py \
  --input_dir /path/to/Youtu-LLM-2B \
  --output_dir /path/to/converted/Youtu-LLM-2B
```

The converted checkpoint can be loaded through the standard auto classes without remote code.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("/path/to/converted/Youtu-LLM-2B")
tokenizer = AutoTokenizer.from_pretrained("/path/to/Youtu-LLM-2B")
inputs = tokenizer("Hello, how are you?", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=30)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## YoutuConfig

[[autodoc]] YoutuConfig

## YoutuModel

[[autodoc]] YoutuModel
    - forward

## YoutuForCausalLM

[[autodoc]] YoutuForCausalLM
    - forward
