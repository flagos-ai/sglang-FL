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

import unittest

from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=400, suite="nightly-4-npu-a3", nightly=True)


class TestKimiVLA3BInstruct(GSM8KAscendMixin, CustomTestCase):
    model = "/root/.cache/modelscope/hub/models/Kimi/Kimi-VL-A3B-Instruct"
    accuracy = 0.66
    other_args = [
        "--trust-remote-code",
        "--max-running-requests",
        2048,
        "--mem-fraction-static",
        0.7,
        "--attention-backend",
        "ascend",
        "--tp-size",
        "4",
        "--disable-cuda-graph",
    ]


if __name__ == "__main__":
    unittest.main()
