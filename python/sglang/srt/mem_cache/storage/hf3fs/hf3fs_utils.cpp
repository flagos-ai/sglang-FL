// Copyright 2026 FlagOS Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <torch/extension.h>

#include <cstring>
#include <vector>

void read_shm(const torch::Tensor &shm, std::vector<torch::Tensor> dst) {
  py::gil_scoped_release release;
  char *src_ptr = static_cast<char *>(shm.data_ptr());
  size_t current = 0;
  for (size_t i = 0; i < dst.size(); ++i) {
    auto &t = dst[i];
    size_t t_bytes = t.numel() * t.element_size();
    char *dst_ptr = static_cast<char *>(t.data_ptr());
    std::memcpy(dst_ptr, src_ptr + current, t_bytes);
    current += t_bytes;
  }
}

void write_shm(const std::vector<torch::Tensor> src, torch::Tensor &shm) {
  py::gil_scoped_release release;
  char *dst_ptr = static_cast<char *>(shm.data_ptr());
  size_t current = 0;
  for (size_t i = 0; i < src.size(); ++i) {
    auto &t = src[i];
    size_t t_bytes = t.numel() * t.element_size();
    char *src_ptr = static_cast<char *>(t.data_ptr());
    std::memcpy(dst_ptr + current, src_ptr, t_bytes);
    current += t_bytes;
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("read_shm", &read_shm, "Read tensors from shared memory");
  m.def("write_shm", &write_shm, "Write tensors to shared memory");
}
