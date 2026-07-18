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

"""Smoke test: intentionally trigger a CUDA illegal memory access
to verify the coredump collection pipeline works end-to-end.

Manual use:  python3 test/registered/debug_utils/test_cuda_coredump_smoke.py
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=10,
    suite="stage-a-test-1",
    disabled="Manual only: triggers intentional CUDA crash for coredump verification",
)


class TestCudaCoredumpSmoke(unittest.TestCase):
    def test_trigger_illegal_memory_access(self):
        x = torch.zeros(10, device="cuda")
        y = torch.arange(10, device="cuda")
        x[y * y] = 1
        torch.cuda.synchronize()


if __name__ == "__main__":
    unittest.main()
