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

import json
from pathlib import Path
from typing import List, Union

from sglang.srt.debug_utils.schedule_simulator.request import SimRequest


def load_from_request_logger(file_path: Union[str, Path]) -> List[SimRequest]:
    requests = []
    file_path = Path(file_path)

    with file_path.open(encoding="utf-8") as f:
        for line_num, line in enumerate(f):
            line = line.strip()
            if not line or not line.startswith("{"):
                continue

            data = json.loads(line)

            if data.get("event") != "request.finished":
                continue

            rid = data.get("rid", f"req_{line_num}")
            meta_info = data["out"]["meta_info"]

            requests.append(
                SimRequest(
                    request_id=rid,
                    input_len=meta_info["prompt_tokens"],
                    output_len=meta_info["completion_tokens"],
                )
            )

    return requests
