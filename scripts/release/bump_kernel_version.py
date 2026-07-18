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
        description="Bump sgl-kernel version across all relevant files"
    )
    parser.add_argument(
        "new_version",
        help="New version (e.g., 0.3.12, 0.3.11rc0, or 0.3.11.post1)",
    )
    args = parser.parse_args()

    version_file = Path("sgl-kernel/python/sgl_kernel/version.py")

    files_to_update = [
        Path("sgl-kernel/pyproject.toml"),
        Path("sgl-kernel/pyproject_cpu.toml"),
        Path("sgl-kernel/pyproject_rocm.toml"),
        Path("sgl-kernel/python/sgl_kernel/version.py"),
    ]

    bump_version(args.new_version, version_file, files_to_update)


if __name__ == "__main__":
    main()
