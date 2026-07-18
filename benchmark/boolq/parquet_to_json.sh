#!/bin/bash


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

#define input and output direction
input_dir="./boolq/data"
output_dir="./boolq/data"

#define files needed to be handled
files=(
        "train-00000-of-00001.parquet"
        "validation-00000-of-00001.parquet"
)

#foe files above, use python script to convert the form
for file in "${files[@]}"; do
    input_file="${input_dir}/${file}"
    output_file="${output_dir}/${file%.parquet}.json"

    echo "Converting ${input_file} to ${output_file} ..."
    python3 convert_parquet_to_json.py "${input_file}" "${output_file}"

    if [ $? -eq 0 ]; then
        echo "Conversion successful: ${output_file}"
    else
        echo "Conversion failed: ${input_file}"
    fi
done
