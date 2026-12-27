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

import logging

from executorch.exir.backend.canonical_partitioners.pattern_op_partitioner import (
    generate_partitions_from_list_of_nodes,
)
from executorch.exir.backend.partitioner import (
    DelegationSpec,
    Partitioner,
    PartitionResult,
)
from executorch.exir.backend.utils import tag_constant_data
from torch.export import ExportedProgram
from torch.fx.passes.infra.partitioner import Partition

from ..backend import CustomBackend
from .config import (
    CustomBackendOperatorSupport,
)

logger = logging.getLogger(__name__)


class CustomBackendPartitioner(Partitioner):
    def __init__(
        self,
        **kwargs,
    ):
        delegation_spec = DelegationSpec(CustomBackend.__name__, [])
        self.partition_tags: dict[str, DelegationSpec] = {}
        super().__init__(spec=delegation_spec) # pyrefly: ignore[bad-argument-type]

    def generate_partitions(self, exported_program: ExportedProgram) -> list[Partition]:
        op_support_checker = CustomBackendOperatorSupport()

        return generate_partitions_from_list_of_nodes(
            graph_module=exported_program.graph_module,
            op_support=op_support_checker,
        )

    def tag_nodes(
        self, partitions: list[Partition], exported_program: ExportedProgram
    ) -> None:
        """Tags nodes in the given partitions and the edge program's graph with delegation tags."""
        # Adapted from PyTorch ExecuTorch (Qualcomm backend)
        # Copyright (c) Qualcomm Innovation Center, Inc.
        # Licensed under BSD-3-Clause (see THIRD_PARTY_LICENSES in repo root).
        for partition in partitions:
            for node in partition.nodes:
                delegation_tag = f"{CustomBackend.__name__}_{partition.id}"
                node.meta["delegation_tag"] = delegation_tag
                self.partition_tags[delegation_tag] = self._spec # pyrefly: ignore[unsupported-operation]

        # Dropping partitions can leave none, and there is no tag to reuse.
        if not partitions:
            return

        # need to take care of consumed constants
        consumed_constants = (
            *exported_program.graph_signature.inputs_to_buffers,
            *exported_program.graph_signature.inputs_to_parameters,
        )

        for node in exported_program.graph_module.graph.nodes:
            # find placeholders as lifted_constants
            if node.op != "placeholder" or len(node.users) != 0:
                continue

            if node.name in consumed_constants:
                # does not harm to merge them into last partition,
                # since they will all be removed in following stage
                node.meta["delegation_tag"] = delegation_tag # pyrefly: ignore[unbound-name]

    # Override
    def partition(self, exported_program: ExportedProgram) -> PartitionResult:
        partitions = self.generate_partitions(exported_program)
        self.tag_nodes(partitions, exported_program)
        tag_constant_data(exported_program)

        return PartitionResult(
            tagged_exported_program=exported_program,
            partition_tags=self.partition_tags,
        )