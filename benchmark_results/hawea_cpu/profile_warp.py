# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure CPU kernel submissions and graph replays on the steady solve and the first five weeks."""

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import warp as wp
from run_warp_v import run

from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662Workspace
from DARCY_WARP_PACKAGE.solvers.npf662_packed import PackedHierarchy


def profile(inputs, out):
    measurements = defaultdict(lambda: [0, 0.0])
    launch = wp.launch

    def record(name, started):
        row = measurements[name]
        row[0] += 1
        row[1] += time.process_time() - started

    def timed_launch(kernel, *args, **kwargs):
        start = time.process_time()
        result = launch(kernel, *args, **kwargs)
        record(kernel.key, start)
        return result

    def timed(name, function):
        def wrapper(*args, **kwargs):
            start = time.process_time()
            result = function(*args, **kwargs)
            record(name, start)
            return result

        return wrapper

    # These are Python submissions. Replays execute their recorded kernels
    # internally. The inclusive workspace counters overlap kernel time.
    run(inputs, out / "warmup", "auto", 0, False)
    with (
        patch.object(wp, "launch", timed_launch),
        patch.object(
            wp, "capture_launch", timed("wp.capture_launch", wp.capture_launch)
        ),
        patch.object(wp, "copy", timed("wp.copy", wp.copy)),
        patch.object(
            PackedHierarchy,
            "apply",
            timed("PackedHierarchy.apply", PackedHierarchy.apply),
        ),
        patch.object(
            NPF662Workspace,
            "evaluate",
            timed("workspace.evaluate", NPF662Workspace.evaluate),
        ),
        patch.object(
            NPF662Workspace,
            "_route_sfr",
            timed("workspace._route_sfr", NPF662Workspace._route_sfr),
        ),
    ):
        run(inputs, out / "profile", "auto", 5, False)
    with (out / "kernel_seconds.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["kernel", "calls", "process_s"])
        for name, (calls, seconds) in sorted(
            measurements.items(), key=lambda x: -x[1][1]
        ):
            writer.writerow([name, calls, seconds])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, default=Path("."))
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    profile(args.inputs, args.out)
