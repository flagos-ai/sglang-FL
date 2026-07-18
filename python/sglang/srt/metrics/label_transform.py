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

from typing import Optional

_PRIORITY_MIN = 0
_PRIORITY_MAX = 31
_LOW_PRIORITY_VALUE = "LOW"
_HIGH_PRIORITY_VALUE = "HIGH"

UNKNOWN_PRIORITY_VALUE = "UNKNOWN"


def transform_priority(priority: Optional[int]) -> str:
    """Transform the priority to a string for metrics reporting.
    Limit the range to prevent high cardinality issues.

    Args:
        priority: The priority to transform.
    Returns:
        The transformed priority.
    """
    if priority is None:
        return UNKNOWN_PRIORITY_VALUE
    elif priority < _PRIORITY_MIN:
        return _LOW_PRIORITY_VALUE
    elif priority >= _PRIORITY_MAX:
        return _HIGH_PRIORITY_VALUE
    else:
        return str(priority)
