# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measure CPU kernel calls on the steady solve and the first five weeks."""

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import warp as wp
from run_warp_v import run

from DARCY_WARP_PACKAGE.solvers.npf662_packed import PackedHierarchy


def profile(inputs, out):
    measurements = defaultdict(lambda: [0, 0.0])
    launch = wp.launch
    apply = PackedHierarchy.apply

    def record(name, started):
        row = measurements[name]
        row[0] += 1
        row[1] += time.process_time() - started

    def timed_launch(kernel, *args, **kwargs):
        start = time.process_time()
        result = launch(kernel, *args, **kwargs)
        record(kernel.key, start)
        return result

    def timed_apply(*args, **kwargs):
        start = time.process_time()
        result = apply(*args, **kwargs)
        record("PackedHierarchy.apply", start)
        return result

    run(inputs, out / "warmup", "auto", 0, False)
    with (
        patch.object(wp, "launch", timed_launch),
        patch.object(PackedHierarchy, "apply", timed_apply),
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
