# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise the GPU-layout column kernel on Warp CPU. No GPU timings are inferred."""

import argparse
import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from benchmark_results.hawea_cpu.run_warp_v import run
from DARCY_WARP_PACKAGE.solvers import npf662_packed as packed


def check_planes(inputs, out):
    original = packed.PackedHierarchy
    submit = packed._launch_kernel
    submitted = Counter()

    class Planes(original):
        def __init__(self, workspace, controls, **kwargs):
            kwargs["direction_major"] = True
            super().__init__(workspace, controls, **kwargs)
            # The constructor built the tables on CPU. Use independent
            # lanes for subsequent coefficient refreshes and V-cycles.
            self.serial_warp = False
            if not self.three_layers or any(
                lev.column_x is not None or lev.row_views is not None
                for lev in self.levels
            ):
                raise RuntimeError("Expected direction-major three-layer solver")

    def observe(kernel, *args, **kwargs):
        if kernel is packed.columns.solve_planes:
            ids = kwargs["inputs"][0]
            if kwargs["dim"] * 3 != ids.size:
                raise RuntimeError("Expected one lane per column")
        submitted[kernel.func.__name__] += 1
        return submit(kernel, *args, **kwargs)

    with (
        patch.object(packed, "PackedHierarchy", Planes),
        patch.object(packed, "_launch_kernel", observe),
    ):
        run(inputs, out, "auto", 258, False, all_steps=True, graph_timing=True)
    if not submitted["solve_planes"] or any(
        submitted[k]
        for k in ("sweep_columns", "_short_lines", "_solve_lines", "_sweep_rows")
    ):
        raise RuntimeError("Wrong relaxation kernel")
    # These count submissions and graph recordings. Replays do not re-enter Python.
    (out / "submissions.json").write_text(json.dumps(submitted, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--graph-timing", action="store_true", required=True)
    parser.add_argument("--all-steps", action="store_true", required=True)
    args = parser.parse_args()
    check_planes(args.inputs, args.out)
