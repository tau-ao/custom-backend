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

from torch.export.exported_program import ExportedProgram
from torch._export.utils import get_param
from executorch.exir.dialects._ops import ops
from executorch.exir.backend.compile_spec_schema import CompileSpec

from .serialize import Serializer
from .memory_planner import MemoryPlanner
from .custom_backend_ir import ConvIR

class CustomBackendCompiler:
    def __init__(self, compile_specs: CompileSpec):
        self.memory_planner = MemoryPlanner()
        self.serializer = Serializer()

    def compile(self, exported_program: ExportedProgram):
        for node in exported_program.graph.nodes:
            if node.op != "call_function":
                continue

            if node.target != ops.edge.aten.convolution.default:
                raise ValueError("Currently, the only supported op is Conv")

            (
                x, weight, bias,
                stride, padding, dilation,
                transposed, output_padding, groups
            ) = node.args

            ir = ConvIR(
                input_shape=tuple(x.meta["val"].shape),
                weight_shape=tuple(weight.meta["val"].shape),
                output_shape=tuple(node.meta["val"].shape),
                stride=tuple(stride),
                padding=tuple(padding),
                dilation=tuple(dilation),
            )

            self.memory_planner.allocate_op_memory(ir)
            weight_tensor = get_param(exported_program, weight).detach().cpu().contiguous()
            bias_tensor = get_param(exported_program, bias).detach().cpu().contiguous()

            payload = self.serializer.serialize(
                ir,
                weight_tensor,
                bias_tensor,
                self.memory_planner.get_allocations(),
                self.memory_planner.get_arena_size(),
            )

            print("Payload size:", len(payload))
            print("Scratch arena:", self.memory_planner.get_arena_size())

            return payload

