# Copyright 2026 tau-ao
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List
from dataclasses import dataclass

from .custom_backend_ir import IR, ConvIR


@dataclass(frozen=True)
class Buffer:
    name: str
    size: int

@dataclass(frozen=True)
class Allocation:
    buffer: Buffer
    offset: int


class MemoryPlanner:
    def __init__(self):
        self._alignment = 64
        self._tile = 4
        self._allocations: List[Allocation] = []
        self._offset = 0

    def allocate_op_memory(self, op: IR):
        if not isinstance(op, ConvIR):
            raise TypeError(f"Unsupported IR type: {type(op).__name__}")

        cout, cin, kh, kw = op.weight_shape
        _, _, oh, ow = op.output_shape

        tile = min(self._tile, oh * ow)

        k = cin * kh * kw
        element_size = 4  # FP32

        buffers = [
            Buffer(
                name="patch",
                size=tile * k * element_size,
            ),
            Buffer(
                name="acc",
                size= tile * cout * element_size,
            )
        ]

        self._allocate_aligned_buffers(buffers=buffers)

    def get_arena_size(self) -> int:
        return self._offset

    def get_allocations(self) -> List[Allocation]:
        return self._allocations

    def _allocate_aligned_buffers(self, buffers: List[Buffer]):
        for buffer in buffers:
            self._allocations.append(
                Allocation(buffer=buffer, offset=self._offset)
            )
            self._offset = self._align_up(self._offset + buffer.size)


    def _align_up(self, n: int):
        return (n + self._alignment - 1) & -self._alignment