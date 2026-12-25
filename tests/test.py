import argparse
import logging

import torch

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

    with torch.no_grad():
        golden_reference = model(input) # noqa: F841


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
