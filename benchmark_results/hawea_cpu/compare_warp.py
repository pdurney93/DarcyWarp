# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check both continuous Warp runs, MODFLOW output times and native Rust snapshots."""

import argparse
import hashlib
import json
from pathlib import Path

import flopy
import numpy as np
import pandas as pd

from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup


def check_steps(run, model, independent):
    steps = pd.read_csv(run / "steps.csv", float_precision="round_trip")
    expected = [
        (p, s, dt)
        for p, (_, times) in enumerate(model.periods)
        for s, dt in enumerate(times)
    ]
    if len(steps) != 1807 or len(expected) != 1807:
        raise ValueError("Expected the complete 1,807-step schedule")
    np.testing.assert_array_equal(
        steps[["period", "step", "dt_days"]].to_numpy(), expected
    )
    np.testing.assert_array_equal(np.load(run / "active.npy"), model.active)
    if not (
        steps.layout.eq("packed")
        & steps.cycle.eq("v")
        & steps.coefficients.eq("current")
        & steps.sparse_solves.eq(0)
        & steps.mg_applications.gt(0)
        & steps.fgmres.gt(0)
    ).all():
        raise ValueError("Unexpected solver path")
    if independent:
        if (
            not steps.independent_accepted.eq(True).all()
            or not steps.audit_s.gt(0).all()
        ):
            raise ValueError("Missing independent acceptance")
    else:
        if not (
            steps.independent_accepted.isna()
            & steps.audit_imbalance.isna()
            & steps.audit_s.eq(0)
        ).all():
            raise ValueError("Unexpected independent check in device run")
        steps = steps.drop(columns=["independent_accepted", "audit_imbalance"])
    if not np.isfinite(steps.select_dtypes(include="number")).all().all():
        raise ValueError("Non-finite step diagnostic")
    if steps.relative_imbalance.max() > 2e-6 or steps.head_residual_m.max() > 1e-6:
        raise ValueError("Hydraulic tolerance exceeded")
    return steps


def vector(h):
    if (
        h.shape != (32436,)
        or h.dtype != np.float64
        or not np.isfinite(h).all()
        or abs(h).max() >= 1e5
    ):
        raise ValueError("Expected finite double precision heads on all active cells")
    return h


def metrics(row, h, other, label):
    delta = h - vector(other)
    row[label + "_rmse_m"] = np.sqrt(np.mean(delta**2))
    row[label + "_max_m"] = np.max(abs(delta))


def compare(inputs, default, audited, model_dir, native, out, pack):
    m = PreparedSetup(path=(inputs / "model.dw").resolve()).model
    a = check_steps(default, m, False)
    b = check_steps(audited, m, True)
    common = a.columns.drop(["seconds", "audit_s"])
    pd.testing.assert_frame_equal(a[common], b[common], check_exact=True)
    steps = b.rename(columns={"seconds": "checked_seconds"})
    steps["default_seconds"] = a.seconds
    active = m.active
    count = int(active[0].sum())
    bed = m.interfaces[1][active[0]]
    records = [(0, 0)] + [(4, p) for p in range(1, 259)]
    days = np.cumsum(a.dt_days.to_numpy())
    budget = pd.read_csv(model_dir / "hawea.bud.csv")
    np.testing.assert_allclose(budget.time, days, rtol=0, atol=1e-7)
    if not np.isfinite(budget.PERCENT_DIFFERENCE).all():
        raise ValueError("Invalid MODFLOW budget")
    out.mkdir(parents=True, exist_ok=False)
    if pack:
        (out / "heads").mkdir()
    rows, checksums = [], []
    with flopy.utils.HeadFile(str(model_dir / "hawea.hds"), precision="double") as mf6:
        if mf6.get_kstpkper() != records:
            raise ValueError("Unexpected MODFLOW output schedule")
        np.testing.assert_allclose(
            mf6.get_times(), days[[0, *range(5, 1807, 7)]], rtol=0, atol=1e-7
        )
        for start in range(0, 259, 40):
            end = min(start + 40, 259)
            block = f"heads_{start:03}_{end - 1:03}.npz"
            snapshots = {"active": active}
            with np.load(native / block) as rust:
                np.testing.assert_array_equal(rust["active"], active)
                for p in range(start, end):
                    s, _ = records[p]
                    row = {"period": p, "step": s, "day": mf6.get_times()[p]}
                    for prefix in ("p", "end"):
                        name = f"{prefix}{p:03}"
                        h = vector(np.load(default / (name + ".npy")))
                        other = vector(np.load(audited / (name + ".npy")))
                        if h.tobytes() != other.tobytes():
                            raise ValueError(f"Independent run differs at {name}")
                        snapshots[name] = h
                        if prefix == "p":
                            mf = mf6.get_data(kstpkper=(s, p))[active]
                            metrics(row, h, mf, "mf6")
                            row["wet_mismatch"] = int(
                                np.count_nonzero(
                                    (h[:count] > bed) != (mf[:count] > bed)
                                )
                            )
                            metrics(row, h, rust[name], "rust")
                        else:
                            metrics(row, h, rust[name], "rust_end")
                    rows.append(row)
            if pack:
                path = out / "heads" / block
                np.savez_compressed(path, **snapshots)
                checksums.append(
                    f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {block}\n"
                )
    if pack:
        (out / "heads" / "SHA256SUMS").write_text("".join(checksums))
    weekly = pd.DataFrame(rows)
    summary = {
        "steps": len(steps),
        "independent_accepted": int(steps.independent_accepted.sum()),
        "periods": len(weekly),
        "matching_vectors": 2 * len(weekly),
        "active_cells": int(active.sum()),
        "mf6_values": int(active.sum()) * len(weekly),
        "wet_mismatch": int(weekly.wet_mismatch.sum()),
        "max_relative_imbalance": float(steps.relative_imbalance.max()),
        "max_audit_imbalance": float(steps.audit_imbalance.max()),
        "max_head_residual_m": float(steps.head_residual_m.max()),
        "mf6_max_abs_budget_pct": float(budget.PERCENT_DIFFERENCE.abs().max()),
        "audit_s": float(steps.audit_s.sum()),
    }
    for key in ("newton", "fgmres", "mg_applications", "backtracks", "sparse_solves"):
        summary[key] = int(steps[key].sum())
    for label in ("mf6", "rust", "rust_end"):
        summary[label + "_rmse_m"] = float(
            np.sqrt(np.mean(weekly[label + "_rmse_m"] ** 2))
        )
        summary[label + "_max_m"] = float(weekly[label + "_max_m"].max())
    for label, run in (("device", default), ("independent", audited)):
        timing = json.loads((run / "warp.json").read_text())
        if timing.setdefault("acceptance_mode", label) != label or timing[
            "periods"
        ] != len(weekly):
            raise ValueError("Inconsistent timing record")
        summary[label] = timing
    steps.to_csv(out / "steps.csv", index=False)
    weekly.to_csv(out / "weekly.csv", index=False)
    result = json.dumps(summary, indent=2, allow_nan=False)
    (out / "comparison.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, default=Path("."))
    cli.add_argument("--default", type=Path, required=True)
    cli.add_argument("--audited", type=Path, required=True)
    cli.add_argument("--model-dir", type=Path, required=True)
    cli.add_argument(
        "--native", type=Path, help="Directory of native Rust heads_*.npz blocks"
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--pack", action="store_true", help="Write lossless Warp head vectors"
    )
    args = cli.parse_args()
    compare(
        args.inputs,
        args.default,
        args.audited,
        args.model_dir,
        args.native or args.inputs / "results" / "rust_cpu" / "heads",
        args.out,
        args.pack,
    )
