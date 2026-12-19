# SPDX-License-Identifier: AGPL-3.0-or-later
"""Record the small CPU FGMRES systems from one cold steady solve for BLAS comparison."""

import argparse
import csv
import hashlib
import json
import runpy
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_info

DRIVER = Path(__file__).resolve().parents[3] / "run_warp_v.py"


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    solve = np.linalg.solve
    records = []

    def observe(a, b):
        result = solve(a, b)
        if sys._getframe(1).f_globals["__name__"].endswith(".npf662_fgmres"):
            records.append(
                {
                    "columns": len(b),
                    "H": digest(a),
                    "g": digest(b),
                    "weights": digest(result),
                    "first_weights": result.tolist() if not records else None,
                }
            )
        return result

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "steady"
        argv = [
            str(DRIVER),
            "--inputs",
            str(args.inputs),
            "--out",
            str(raw),
            "--stop",
            "0",
        ]
        with patch.object(np.linalg, "solve", observe), patch.object(sys, "argv", argv):
            runpy.run_path(str(DRIVER), run_name="__main__")
        with (raw / "steps.csv").open() as f:
            (row,) = list(csv.DictReader(f))
        if (
            not records
            or row["sparse_solves"] != "0"
            or float(row["relative_imbalance"]) > 2e-6
        ):
            raise ValueError("Missing projected system or invalid steady solve")
        report = {
            "blas": [
                {k: item[k] for k in ("architecture", "version", "num_threads")}
                for item in threadpool_info()
                if item["internal_api"] == "openblas"
            ],
            "step": {
                k: row[k]
                for k in (
                    "newton",
                    "fgmres",
                    "relative_imbalance",
                    "head_residual_m",
                    "sparse_solves",
                )
            },
            "heads": digest(np.load(raw / "end000.npy")),
            "projected_systems": records,
        }
        with args.output.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
