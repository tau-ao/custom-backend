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

from dataclasses import dataclass, field


@dataclass(frozen=True, kw_only=True)
class IR:
    """Base class for operation IRs."""

    dtype: str
    layout: str

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        annotations = vars(cls).get("__annotations__", {})
        missing = [name for name in ("dtype", "layout") if name not in annotations]
        if missing:
            raise TypeError(f"{cls.__name__} must declare: {', '.join(missing)}")


@dataclass(frozen=True)
class ConvIR(IR):
    dtype: str = field(default="float32", kw_only=True)
    layout: str = field(default="NCHW", kw_only=True)

    input_shape: tuple[int, int, int, int]
    weight_shape: tuple[int, int, int, int]
    output_shape: tuple[int, int, int, int]

    stride: tuple[int, int]
    padding: tuple[int, int]
    dilation: tuple[int, int]
