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

import torch
from torch.fx.passes.operator_support import OperatorSupportBase


class CustomBackendOperatorSupport(OperatorSupportBase):
    def __init__(self):
        pass

    def is_node_supported(self, _, node: torch.fx.Node): # pyrefly: ignore[bad-override-param-name]
        if node.op != "call_function":
            return False
        return True

__all__ = [
    "CustomBackendOperatorSupport",
]