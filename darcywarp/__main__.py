# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the analytical recharge check with the installed package."""

import argparse
from importlib.util import find_spec
from pathlib import Path

from . import __version__


def main():
    parser = argparse.ArgumentParser(prog="darcywarp", description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    commands = parser.add_subparsers(required=True)
    check = commands.add_parser(
        "check", help="Solve a confined aquifer and verify heads and flow."
    )
    check.add_argument(
        "--device", default="cpu", help="Execution device, e.g. cpu or cuda:0."
    )
    check.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/steady_recharge"),
        help="Write steady_recharge.npz here (default: %(default)s).",
    )
    check.add_argument(
        "--plot", action="store_true", help="Also write PNG and SVG figures."
    )
    args = parser.parse_args()
    if args.plot and find_spec("matplotlib") is None:
        check.error("--plot requires Matplotlib. Run python -m pip install matplotlib.")

    from .steady_recharge import main as solve

    solve(device=args.device, output_dir=args.output_dir, make_plot=args.plot)


if __name__ == "__main__":
    main()
