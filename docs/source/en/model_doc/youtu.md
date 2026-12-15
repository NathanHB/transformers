<!--Copyright 2025 Tencent Youtu Lab and the HuggingFace Inc. team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.

⚠️ Note that this file is in Markdown but contain specific syntax for our doc-builder (similar to MDX) that may not be
rendered properly in your Markdown viewer.

-->
*This model was released on 2025-12-31 and added to Hugging Face Transformers on 2026-12-14.*

# Youtu-LLM

## Overview

[Youtu-LLM-2B](https://huggingface.co/tencent/Youtu-LLM-2B) is a 1.96B-parameter causal language model from Tencent
Youtu Lab. It uses dense multi-latent attention (MLA), supports a context length of 131,072 tokens, and is available in
base and instruction-tuned versions.

The released checkpoint uses remote code and the `youtu_llm` model type. Before loading it with the native classes
below, convert it with `convert_youtu_weights_to_hf.py` and its `--input_dir` and `--output_dir` arguments. The
conversion preserves every weight tensor and translates the legacy RoPE settings into `rope_parameters`. A directory
containing only the released `config.json` can also be converted; in that case, the converter writes only the native
configuration and does not initialize model weights.

The instruction-tuned checkpoint is `tencent/Youtu-LLM-2B`; the base checkpoint is `tencent/Youtu-LLM-2B-Base`. Both
use the same architecture and conversion procedure.

## YoutuConfig

[[autodoc]] YoutuConfig

## YoutuPreTrainedModel

[[autodoc]] YoutuPreTrainedModel
    - forward

## YoutuModel

[[autodoc]] YoutuModel
    - forward

## YoutuForCausalLM

[[autodoc]] YoutuForCausalLM
    - forward
