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

import numpy
import triton_python_backend_utils as pb_utils
from pydantic import BaseModel

import sglang as sgl
from sglang import function
from sglang.srt.constrained.outlines_backend import build_regex_from_object

sgl.set_default_backend(sgl.RuntimeEndpoint("http://localhost:30000"))


class Character(BaseModel):
    name: str
    eye_color: str
    house: str


@function
def character_gen(s, name):
    s += (
        name
        + " is a character in Harry Potter. Please fill in the following information about this character.\n"
    )
    s += sgl.gen(
        "json_output", max_tokens=256, regex=build_regex_from_object(Character)
    )


class TritonPythonModel:
    def initialize(self, args):
        print("Initialized.")

    def execute(self, requests):
        responses = []
        for request in requests:
            tensor_in = pb_utils.get_input_tensor_by_name(request, "INPUT_TEXT")
            if tensor_in is None:
                return pb_utils.InferenceResponse(output_tensors=[])

            input_list_names = [
                i.decode("utf-8") if isinstance(i, bytes) else i
                for i in tensor_in.as_numpy().tolist()
            ]

            input_list_dicts = [{"name": i} for i in input_list_names]

            states = character_gen.run_batch(input_list_dicts)
            character_strs = [state.text() for state in states]

            tensor_out = pb_utils.Tensor(
                "OUTPUT_TEXT", numpy.array(character_strs, dtype=object)
            )

            responses.append(pb_utils.InferenceResponse(output_tensors=[tensor_out]))
        return responses
