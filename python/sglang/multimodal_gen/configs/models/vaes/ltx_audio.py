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

# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass, field
from typing import Optional, Tuple

from sglang.multimodal_gen.configs.models.vaes.base import VAEArchConfig, VAEConfig


@dataclass
class LTXAudioVAEArchConfig(VAEArchConfig):
    # Architecture params
    causality_axis: str = "height"
    attn_resolutions: Optional[Tuple[int, ...]] = None
    base_channels: int = 128
    latent_channels: int = 8
    output_channels: int = 2
    ch_mult: Tuple[int, ...] = (1, 2, 4)
    num_res_blocks: int = 2
    norm_type: str = "pixel"
    dropout: float = 0.0
    mid_block_add_attention: bool = False
    sample_rate: int = 16000
    mel_hop_length: int = 160
    is_causal: bool = True
    mel_bins: Optional[int] = 64
    double_z: bool = True


@dataclass
class LTXAudioVAEConfig(VAEConfig):
    arch_config: LTXAudioVAEArchConfig = field(default_factory=LTXAudioVAEArchConfig)
