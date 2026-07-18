# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from sglang.srt.models.qwen2_vl import (
    Qwen2VLForConditionalGeneration as OriginalQwen2VLForConditionalGeneration,
)
from sglang.srt.multimodal.processors.qwen_vl import QwenVLImageProcessor


class Qwen2VLForConditionalGeneration(OriginalQwen2VLForConditionalGeneration):
    def __init__(self, config, quant_config, prefix: str = "") -> None:
        super().__init__(config, quant_config, prefix)
        print("init custom model:", self.__class__.__name__)


class CustomProcessor(QwenVLImageProcessor):
    models = [Qwen2VLForConditionalGeneration]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        print("init custom processor:", self.__class__.__name__)


EntryClass = Qwen2VLForConditionalGeneration
