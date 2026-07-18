#!/usr/bin/env python3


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

import argparse
from pathlib import Path

from utils import bump_version


def main():
    parser = argparse.ArgumentParser(
        description="Bump SGLang version across all relevant files"
    )
    parser.add_argument(
        "new_version",
        help="New version (e.g., 0.5.4, 0.5.3rc0, or 0.5.3.post1)",
    )
    args = parser.parse_args()

    version_file = Path("python/sglang/version.py")

    files_to_update = [
        Path("benchmark/deepseek_v3/README.md"),
        Path("docker/Dockerfile"),
        Path("docker/rocm.Dockerfile"),
        Path("docs/get_started/install.md"),
        Path("docs/platforms/amd_gpu.md"),
        Path("docs/platforms/ascend_npu.md"),
        Path("python/pyproject.toml"),
        Path("python/pyproject_other.toml"),
        Path("python/pyproject_npu.toml"),
        Path("python/pyproject_cpu.toml"),
        Path("python/pyproject_xpu.toml"),
        Path("python/sglang/version.py"),
    ]

    bump_version(args.new_version, version_file, files_to_update)


if __name__ == "__main__":
    main()
