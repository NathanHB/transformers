<!--Copyright 2025 The HuggingFace Team. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with
 the License. You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on
an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
-->

# xLSTM

## Overview

xLSTM is a recurrent language-modeling architecture based on matrix-memory LSTM (mLSTM) blocks. The xLSTM-7B
architecture combines exponential gating with stabilized recurrent state updates, multi-head normalization, and
gated feed-forward layers. It was introduced in [xLSTM: Extended Long Short-Term Memory](https://arxiv.org/abs/2405.04517)
and optimized for large-scale language modeling in [xLSTM 7B: A Recurrent LLM for Fast and Efficient Inference](https://arxiv.org/abs/2503.13427).

The original checkpoint can be loaded directly with `AutoModelForCausalLM.from_pretrained`. Its configuration and
weight names are converted while loading.

The model accepts `attention_mask` for API compatibility, but padding is intentionally passed through the recurrence
and the mask is not used.

## xLSTMConfig

[[autodoc]] xLSTMConfig

## xLSTMCache

[[autodoc]] xLSTMCache

## xLSTMModel

[[autodoc]] xLSTMModel
    - forward

## xLSTMForCausalLM

[[autodoc]] xLSTMForCausalLM
    - forward
