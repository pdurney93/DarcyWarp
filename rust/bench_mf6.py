# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time MF6 on the exact input arrays used by the Rust CPU comparison."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rust.bench_dev import fixture
from working_tests.run_2d_unconfined_warp_vs_mf6 import (
    Unconfined2DCase,
    _build_and_run_mf6,
)

SETTINGS = {
    "native": {"complexity": "SIMPLE"},
    "strict": {
        "complexity": "SIMPLE",
        "outer_dvclose": 1e-6,
        "inner_dvclose": 1e-8,
        "rcloserecord": [1e-7, "STRICT"],
    },
    "reference": None,
}


# Large grids can exhaust SIMPLE's 25 x 50 iteration budget. Change
# only the caps for the second pair of runs, keeping CG and closure tests.
for _name in ("native", "strict"):
    SETTINGS[_name + "-extended"] = dict(
        SETTINGS[_name], outer_maximum=200, inner_maximum=2000
    )


def run(data, folder, profile, full_precision=False, dw_heads=None):
    ny, nx = data["active"].shape
    case = Unconfined2DCase(
        nx=nx,
        ny=ny,
        dx=float(data["constructor_settings"]["dx"]),
        workspace=folder,
        active=data["active"],
        bc_mask=data["bc_mask"],
        bc_values=data["bc_values"],
        top=data["top"],
        bottom=data["bottom"],
        hydraulic_conductivity=data["k_field"],
        recharge=data["recharge"],
        initial_head=data["initial_head"],
    )
    result = _build_and_run_mf6(
        case, ims_settings=SETTINGS[profile], full_precision=full_precision
    )
    mask = case.active != 0
    error = (result["heads"] - data["heads"])[mask]
    listing = (folder / "mf6" / "mfsim.lst").read_text(errors="replace")
    records = [
        line.split() for line in listing.splitlines() if line.startswith(" Model ")
    ]
    steps = [
        int(row[2])
        for row in records
        if len(row) >= 3 and row[1].isdigit() and row[2].isdigit()
    ]
    fixed = mask & (case.bc_mask != 0)
    boundary_error = np.max(
        np.abs(result["heads"][fixed] - case.bc_values[fixed]), initial=0.0
    )
    if full_precision and boundary_error != 0.0:
        raise RuntimeError(
            f"MF6 prescribed heads differ from source by {boundary_error} m"
        )
    report = {
        "profile": profile,
        "full_precision": full_precision,
        "max_prescribed_head_error_m": float(boundary_error),
        "outer_iterations": len(steps),
        "inner_iterations": sum(steps),
        "engine_s": result["engine_time"],
        "max_abs_head_error_m": float(np.max(np.abs(error))),
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "budget_discrepancy_pct": result["budget_discrepancy_max"],
    }
    if dw_heads is not None:
        difference = (dw_heads - result["heads"])[mask]
        report["max_abs_dw_minus_mf6_m"] = float(np.max(np.abs(difference)))
        report["rmse_dw_minus_mf6_m"] = float(np.sqrt(np.mean(difference**2)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument(
        "--profiles",
        nargs="+",
        choices=list(SETTINGS),
        default=["native-extended", "strict-extended", "reference"],
        help="Use native or strict for the unmodified SIMPLE iteration limits.",
    )
    parser.add_argument("--directory", type=Path)
    parser.add_argument(
        "--full-precision",
        action="store_true",
        help="Write MF6 input values with 17 significant digits and verify fixed heads.",
    )
    parser.add_argument(
        "--dw-heads",
        type=Path,
        help="Compare an FP64 dw --output file with each MF6 result.",
    )
    args = parser.parse_args()
    data = fixture(args.size)
    heads = None
    if args.dw_heads:
        heads = np.load(args.dw_heads, allow_pickle=False)
        if (
            heads.shape != data["heads"].shape
            or heads.dtype != np.float64
            or not np.all(np.isfinite(heads))
        ):
            parser.error(
                "dw heads must be finite FP64 with the same shape as the model"
            )
    print(
        "Stored MF6 engine time (s)", data["provenance"]["mf6_engine_time"], flush=True
    )
    failed = []
    for profile in args.profiles:
        print("Running", profile, flush=True)
        try:
            if args.directory:
                result = run(
                    data,
                    (args.directory / profile).resolve(),
                    profile,
                    args.full_precision,
                    heads,
                )
            else:
                with TemporaryDirectory() as tmp:
                    result = run(data, Path(tmp), profile, args.full_precision, heads)
        except RuntimeError as exc:
            print(profile, exc, flush=True)
            failed.append(profile)
        else:
            print(json.dumps(result), flush=True)
    if failed:
        raise SystemExit(f"MF6 runs failed {failed}")


if __name__ == "__main__":
    main()
