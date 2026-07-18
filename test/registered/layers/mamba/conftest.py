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

import pytest

from sglang.srt.layers.attention.mamba.ops import ssu_dispatch
from sglang.srt.layers.attention.mamba.ops.ssu_dispatch import (
    initialize_mamba_selective_state_update_backend,
)
from sglang.srt.server_args import ServerArgs


@pytest.fixture(scope="session", autouse=True)
def _init_mamba_ssu_backend():
    """Initialize the Mamba SSU dispatch backend for the test session.

    In production this happens in Scheduler.init_mamba_backend(). Tests have no
    scheduler, so we do it here via the same public API.
    """
    initialize_mamba_selective_state_update_backend(ServerArgs(model_path="dummy"))
    yield
    ssu_dispatch._mamba_ssu_backend = None
