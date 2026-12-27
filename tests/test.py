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

import argparse
import logging

import torch
from executorch.exir import to_edge_transform_and_lower

from custom_backend import CustomBackendPartitioner

logger = logging.getLogger(__name__)

configs = {
    "basic": ((1, 2, 5, 5), dict(in_channels=2, out_channels=3, kernel_size=3, padding=1)),
    "stride": ((1, 2, 7, 6), dict(in_channels=2, out_channels=3, kernel_size=(3,2), stride=(2,2), padding=(1,0))),
    "batch": ((2, 1, 5, 7), dict(in_channels=1, out_channels=2, kernel_size=3)),
    "no-bias": ((1, 2, 6, 5), dict(in_channels=2, out_channels=2, kernel_size=1, bias=False)),
    "dilation": ((1, 2, 7, 8), dict(in_channels=2, out_channels=3, kernel_size=(2,3), dilation=(2,2), padding=(1,2))),
    }


def main(args: argparse.Namespace) -> None:
    logger.info("Starting end-to-end verification of custom-backend")
    logger.info(f"Config: {args.config}")

    shape, kwargs = configs[args.config]
    input = torch.randn(shape)
    model = torch.nn.Conv2d(**kwargs).eval()  # pyrefly: ignore[bad-argument-type]

    # TODO: Remove noqa when the golden reference is used
    with torch.no_grad():
        golden_reference = model(input) # noqa: F841

    et_program = to_edge_transform_and_lower(
        torch.export.export(model, (input,)),
        partitioner=[CustomBackendPartitioner()],
    ).to_executorch()

    with open("model.pte", "wb") as f:
        f.write(et_program.buffer)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="custom-backend")
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        default="INFO",
        help="set the logging level (default: %(default)s)",
    )
    parser.add_argument(
        "--config",
        type=str.lower,
        choices=set(configs),
        default=list(configs)[0],
        help="set the logging level (default: %(default)s)",
    )

    args = parser.parse_args()
    logging.basicConfig(handlers=[logging.NullHandler()], force=True)

    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    logger.addHandler(handler)
    logger.setLevel(args.log_level)
    logger.propagate = False

    main(args)
