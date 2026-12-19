# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check both Hāwea trajectories, their native replays and original MF6 times."""

import argparse
import json
from pathlib import Path

import flopy
import numpy as np
import pandas as pd
from run_rust import head_digest, verify_replay

from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup


def timing(run, steps, mode, threads):
    info = json.loads((run / "rust.json").read_text())
    if (
        info["acceptance_mode"] != mode
        or info["backend"] != "rust"
        or info["threads"] != threads
        or info["method"] != "FGMRES"
        or info["linear_tolerance"] != 1e-5
    ):
        raise ValueError(f"Unexpected solver controls in {run}")
    memory = json.loads((run / "memory.json").read_text())
    return {
        "native_s": float(steps.native_s.sum()),
        "elapsed_s": info["elapsed_s"],
        "process_cpu_s": info["process_cpu_s"],
        "peak_rss_kib": memory["process_peak_rss_kib"],
    }


def read_steps(run, schedule):
    steps = pd.read_csv(run / "steps.csv", float_precision="round_trip")
    np.testing.assert_array_equal(steps[["period", "step", "dt_days"]], schedule)
    if not np.isfinite(steps.select_dtypes(include="number")).all().all():
        raise ValueError(f"Non-finite step diagnostic in {run}")
    return steps


def check_runs(root, version, schedule, active):
    checked = root / f"{version}_1_independent"
    steps = read_steps(checked, schedule)
    np.testing.assert_array_equal(np.load(checked / "active.npy"), active)
    if not (
        steps.independent_accepted.eq(True)
        & steps.verification_s.gt(0)
        & steps.fgmres.gt(0)
        & steps.trials.ge(steps.newton)
        & steps.dry_source_cells.ge(steps.seeded_cells)
        & steps.seeded_cells.ge(steps.stalled_seeds)
        & steps.stalled_seeds.ge(0)
        & steps.audit_imbalance.le(2e-6)
        & steps.head_residual_m.le(1e-6)
    ).all():
        raise ValueError(f"Independent acceptance or diagnostics failed in {checked}")
    transient = steps[steps.period > 0]
    summary = {
        "independent_accepted": int(steps.independent_accepted.sum()),
        "head_sha256": head_digest(checked),
        "max_relative_imbalance": float(steps.relative_imbalance.max()),
        "max_audit_imbalance": float(steps.audit_imbalance.max()),
        "max_head_residual_m": float(steps.head_residual_m.max()),
        "max_exchange_error_m3_day": float(steps.max_exchange_error_m3_day.max()),
        "transient_dry_source_cells": int(transient.dry_source_cells.sum()),
        "transient_seeded_cells": int(transient.seeded_cells.sum()),
        "transient_seeded_steps": int(transient.seeded_cells.gt(0).sum()),
        "stalled_steps": int(steps.stalled_seeds.gt(0).sum()),
        "independent_1": timing(checked, steps, "independent", 1),
    }
    summary["independent_1"]["verification_s"] = float(steps.verification_s.sum())
    for key in ("newton", "fgmres", "trials"):
        summary[key] = int(steps[key].sum())
    for threads in (1, 4):
        run = root / f"{version}_{threads}_native"
        native = read_steps(run, schedule)
        matches = verify_replay(run, checked, legacy=version == "before")
        if version == "before":
            # The original runner also compared against the published 1c1afeb run.
            original = json.loads((run / "rust.json").read_text())
            if any(original[k] != n for k, n in matches.items()):
                raise ValueError("Baseline did not match the archived Rust run")
        key = f"native_{threads}"
        summary[key] = timing(run, native, "native", threads) | matches
        steps[f"{key}_s"] = native.native_s
        steps[f"workflow_{threads}_s"] = native.seconds
    return summary, steps


def compare_heads(root, model, model_dir, times):
    budget = pd.read_csv(model_dir / "hawea.bud.csv")
    np.testing.assert_allclose(budget.time, times, rtol=0, atol=1e-7)
    if not np.isfinite(budget.PERCENT_DIFFERENCE).all():
        raise ValueError("Invalid MODFLOW budget")
    active = model.active
    convertible = model.cell_type[active] != 0
    bottom = model.interfaces[1:][active][convertible]
    records = [(0, 0)] + [(4, p) for p in range(1, 259)]
    rows = []

    def metrics(row, label, a, b):
        delta = a - b
        row[label + "_rmse_m"] = np.sqrt(np.mean(delta**2))
        row[label + "_max_m"] = np.max(abs(delta))
        row[label + "_wet_mismatch"] = np.count_nonzero(
            (a[convertible] > bottom) != (b[convertible] > bottom)
        )

    with flopy.utils.HeadFile(str(model_dir / "hawea.hds"), precision="double") as mf6:
        if mf6.get_kstpkper() != records:
            raise ValueError("Unexpected MODFLOW output schedule")
        np.testing.assert_allclose(
            mf6.get_times(), times[[0, *range(5, 1807, 7)]], rtol=0, atol=1e-7
        )
        for (step, period), day in zip(records, mf6.get_times(), strict=True):
            row = {"period": period, "step": step, "day": day}

            reference = mf6.get_data(kstpkper=(step, period))[active]
            if not np.isfinite(reference).all() or np.max(abs(reference)) >= 1e5:
                raise ValueError(f"Invalid active MF6 heads at period {period}")
            for stem in ("p", "end"):
                before, after = (
                    np.load(root / f"{v}_1_independent" / f"{stem}{period:03}.npy")
                    for v in ("before", "after")
                )
                if period == 0:
                    np.testing.assert_array_equal(before, after)
                if stem == "p":
                    metrics(row, "before_mf6", before, reference)
                    metrics(row, "after_mf6", after, reference)
                    metrics(row, "after_before", after, before)
                else:
                    metrics(row, "end_after_before", after, before)
            rows.append(row)

    weekly = pd.DataFrame(rows)
    summary = {
        "mf6_max_abs_budget_pct": float(budget.PERCENT_DIFFERENCE.abs().max()),
        "values_per_comparison": int(active.sum()) * len(rows),
        "convertible_per_snapshot": int(convertible.sum()),
    }
    for key in ("before_mf6", "after_mf6", "after_before", "end_after_before"):
        summary[key] = {
            "rmse_m": float(np.sqrt(np.mean(weekly[key + "_rmse_m"] ** 2))),
            "max_m": float(weekly[key + "_max_m"].max()),
            "wet_mismatch": int(weekly[key + "_wet_mismatch"].sum()),
        }
    return summary, weekly


def compare_all_steps(root, model, schedule):
    """Compare the two Rust solutions even where MF6 did not write heads."""
    active = model.active
    cells = np.argwhere(active)
    bottom = model.interfaces[1:][active]
    convertible = model.cell_type[active] != 0
    rows = []
    changes = []
    for period, step, _ in schedule:
        if period == 0 or step == 4:
            name = f"p{period:03}.npy"
        elif step == 6:
            name = f"end{period:03}.npy"
        else:
            name = f"t{period:03}_{step}.npy"
        before, after = (
            np.load(root / f"{v}_1_independent" / name) for v in ("before", "after")
        )
        for head in (before, after):
            if (
                head.shape != bottom.shape
                or not np.isfinite(head).all()
                or np.max(abs(head)) >= 1e5
            ):
                raise ValueError(f"Invalid active heads for {name}")
        delta = abs(after - before)
        mismatch = convertible & ((before > bottom) != (after > bottom))
        for i in np.flatnonzero(mismatch):
            changes.append((period, step, *cells[i], bottom[i], before[i], after[i]))
        cell = np.argmax(delta)
        layer, row, column = cells[cell]
        rows.append(
            {
                "period": period,
                "step": step,
                "rmse_m": np.sqrt(np.mean(delta**2)),
                "max_m": delta[cell],
                "max_layer": layer,
                "max_row": row,
                "max_column": column,
                "wet_mismatch": mismatch.sum(),
                "max_wet_mismatch_delta_m": delta[mismatch].max(initial=0.0),
            }
        )
    table = pd.DataFrame(rows)
    changes = pd.DataFrame(
        changes,
        columns=[
            "period",
            "step",
            "layer",
            "row",
            "column",
            "bottom_m",
            "before_m",
            "after_m",
        ],
    )
    return (
        {
            "values": len(rows) * len(cells),
            "rmse_m": float(np.sqrt(np.mean(table.rmse_m**2))),
            "max_m": float(table.max_m.max()),
            "wet_mismatch": int(table.wet_mismatch.sum()),
            "max_wet_mismatch_delta_m": float(table.max_wet_mismatch_delta_m.max()),
        },
        table,
        changes,
    )


def compare(inputs, runs, model_dir, out):
    model = PreparedSetup(path=(inputs / "model.dw").resolve()).model
    schedule = [
        (p, s, dt)
        for p, (_, lengths) in enumerate(model.periods)
        for s, dt in enumerate(lengths)
    ]
    if len(schedule) != 1807 or len(model.periods) != 259:
        raise ValueError("Expected the complete Hāwea schedule")
    summary = {"steps": len(schedule), "periods": len(model.periods), "reaches": 419}
    tables = {}
    for version in ("before", "after"):
        summary[version], tables[version] = check_runs(
            runs, version, schedule, model.active
        )
    times = np.cumsum([dt for _, _, dt in schedule])
    summary["heads"], weekly = compare_heads(runs, model, model_dir, times)
    summary["heads"]["all_after_before"], every_step, changes = compare_all_steps(
        runs, model, schedule
    )
    out.mkdir(parents=True, exist_ok=False)
    for version, table in tables.items():
        table.to_csv(out / f"{version}_steps.csv", index=False)
    weekly.to_csv(out / "weekly.csv", index=False)
    every_step.to_csv(out / "heads_by_step.csv", index=False)
    changes.to_csv(out / "wet_dry.csv", index=False)
    result = json.dumps(summary, indent=2, allow_nan=False)
    (out / "comparison.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs", type=Path, required=True)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--model-dir", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    compare(args.inputs, args.runs, args.model_dir, args.out)
