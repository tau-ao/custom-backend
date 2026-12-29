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

import struct

class Serializer:
    def __init__(self):
        self._magic = int.from_bytes(b"CBV1", "little")
        self._version = 1
        self._header = struct.Struct("<24I")

    def serialize(
        self,
        ir,
        weights,
        bias,
        allocations,
        arena_size,
        tile=4,
    ):
        n, ci, h, w = ir.input_shape
        co, _, kh, kw = ir.weight_shape
        _, _, oh, ow = ir.output_shape

        sh, sw = ir.stride
        ph, pw = ir.padding
        dh, dw = ir.dilation

        tile = min(tile, oh * ow)

        offsets = {
            a.buffer.name: a.offset
            for a in allocations
        }

        header = self._header.pack(
            self._magic,
            self._version,
            self._header.size,
            0,  # flags

            n, ci, h, w,
            co, kh, kw,

            sh, sw,
            ph, pw,
            dh, dw,

            oh, ow,

            tile,
            offsets["patch"],
            offsets["acc"],
            arena_size,

            weights.numel(),
        )

        weight_data = (
            weights.detach()
            .cpu()
            .contiguous()
            .numpy()
            .astype("<f4")
            .tobytes()
        )

        bias_data = (
            bias.detach()
            .cpu()
            .contiguous()
            .numpy()
            .astype("<f4")
            .tobytes()
        )

        return header + weight_data + bias_data
