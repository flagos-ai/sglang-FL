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

# Copied and adapted from: mossVG/mova/diffusion/models/dac_vae.py
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, field
from typing import List

from sglang.multimodal_gen.configs.models.base import ArchConfig, ModelConfig


@dataclass
class DacVAEArchConfig(ArchConfig):
    codebook_dim: int = 8
    codebook_size: int = 1024
    continuous: bool = True
    decoder_dim: int = 2048
    decoder_rates: List[int] = field(default_factory=lambda: [8, 5, 4, 3, 2])
    encoder_dim: int = 128
    encoder_rates: List[int] = field(default_factory=lambda: [2, 3, 4, 5, 8])
    hop_length: int = 3840
    latent_dim: int = 128
    n_codebooks: int = 9
    quantizer_dropout: bool = False
    sample_rate: int = 48000


@dataclass
class DacVAEConfig(ModelConfig):
    arch_config: DacVAEArchConfig = field(default_factory=DacVAEArchConfig)
    load_encoder: bool = True
    load_decoder: bool = True
