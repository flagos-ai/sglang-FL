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

import random
from collections import defaultdict

from sglang.srt.debug_utils.schedule_simulator.request import SimRequest
from sglang.srt.debug_utils.schedule_simulator.routers.base import RouterPolicy


class StickyRouter(RouterPolicy):
    def __init__(self, num_gpus: int):
        self._num_gpus = num_gpus
        self._group_to_gpu = defaultdict(self._assign_gpu)

    def _assign_gpu(self) -> int:
        return random.randint(0, self._num_gpus - 1)

    def route(self, incoming_request: SimRequest) -> int:
        group_id = incoming_request.group_id
        if group_id is None:
            return random.randint(0, self._num_gpus - 1)
        return self._group_to_gpu[group_id]
