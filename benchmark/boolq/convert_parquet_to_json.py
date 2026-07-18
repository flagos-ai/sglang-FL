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

import sys

import pyarrow.parquet as pq


def convert_parquet_to_json(input_file, output_file):
    # read parquet file
    table = pq.read_table(input_file)

    # turn parquet data to dataframe
    df = table.to_pandas()

    # turn dataframe to json form
    json_data = df.to_json(orient="records", lines=True)

    # write json to file
    with open(output_file, "w") as f:
        f.write(json_data)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage:python convert_parquet_to_json.py <input_file> <output_file>")

    input_file = sys.argv[1]
    output_file = sys.argv[2]

    convert_parquet_to_json(input_file, output_file)
