# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify unseeded Warp trajectories against each other and MODFLOW 6.6.2."""

import argparse
import datetime as dt
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_results.rust_cpu.hawea.audit.verify import (
    file_hash,
    mf6_observations,
    read_csv,
    read_json,
    record_text,
    require,
    timetable,
    write_json,
)
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup

INPUT = "3f0cb887954db9fb0db93f15d4919f05b473d8e4ef0e81123028abd412adba2e"
RUNS = ("before", "replay", "checked", "after")


def load_run(root, name, model, schedule, out):
    path = root / name
    log = read_csv(path / "steps.csv")
    process = read_json(root / (name + ".time.json"))
    solver = read_json(path / "warp.json")
    require(process["exit_code"] == 0 and solver["periods"] == 259, name)
    require(solver["backend"] == "warp" and solver["profile"] == "auto", name)
    np.testing.assert_array_equal(np.load(path / "active.npy"), model.active)
    np.testing.assert_array_equal(log[schedule.columns].values, schedule.values)
    require((log.layout == "packed").all() and (log.cycle == "v").all(), name)
    require((log.coefficients == "current").all(), name)
    np.testing.assert_array_equal(
        log.inner_forcing, np.where(log.period == 0, 1.0e-5, 1.0e-8)
    )
    require((log.sparse_solves == 0).all() and (log.fgmres > 0).all(), name)
    require(log.head_residual_m.between(0, 1.e-6).all(), "head residual")
    np.testing.assert_array_equal(log.fgmres, log.mg_applications)
    require(
        np.isfinite(log[["physical", "net_exchange", "head_residual_m"]]).all().all(),
        name,
    )
    require(log.relative_imbalance.between(0, 2.0e-6).all(), name)
    if name == "checked":
        require(solver["acceptance_mode"] == "independent", name)
        require(log.independent_accepted.eq(True).all(), "independent audit")
        require(log.audit_imbalance.between(0, 2.0e-6).all(), name)
    else:
        require(
            solver["acceptance_mode"] == "device"
            and log.independent_accepted.isna().all(),
            name,
        )
    if name != "before":
        require(not log.graph_failed.any() and log.reuse_trial_state.all(), "replay")
        require(
            solver["device"] == "cpu" and solver["initial_head"] == "model.initial",
            name,
        )
    if name in ("checked", "after"):
        require(log.packed_jacobian.all(), "face cache was not active")
    totals = {
        key: int(log[key].sum())
        for key in (
            "newton",
            "fgmres",
            "backtracks",
            "restarts",
            "mg_applications",
            "sparse_solves",
            "readbacks",
            "graph_solves",
            "linear_solves",
            "jacobian_products",
            "linear_misses",
        )
        if key in log
    }
    totals.update(
        steps=len(log),
        independent_checks=int(log.independent_accepted.count()),
        max_relative_imbalance=float(log.relative_imbalance.max()),
        max_head_residual_m=float(log.head_residual_m.max()),
    )
    if "signed_imbalance" in log:
        totals["max_abs_signed_imbalance_m3_d"] = float(
            log.signed_imbalance.abs().max()
        )
    if name == "checked":
        totals["max_audit_imbalance"] = float(log.audit_imbalance.max())
    record_text(root / (name + ".log"), out / (name + ".log.gz"))
    (out / (name + ".csv.gz")).write_bytes(
        gzip.compress((path / "steps.csv").read_bytes(), mtime=0)
    )
    return {"solver": solver, "process": process, "totals": totals}, log


def snapshot(path, p, s, end, net):
    heads = np.load(path / f"t{p:03}_{s}.npy")
    rates = np.load(path / f"q{p:03}_{s}.npy")
    for values, n in ((heads, 32436), (rates, 419)):
        require(
            values.shape == (n,)
            and values.dtype == np.float64
            and np.isfinite(values).all(),
            path,
        )
    require(abs(heads).max() < 1.0e5 and rates.sum() == net, (p, s, path))
    if s == (4 if p else 0):
        np.testing.assert_array_equal(heads, np.load(path / f"p{p:03}.npy"))
    if s == end:
        np.testing.assert_array_equal(heads, np.load(path / f"end{p:03}.npy"))
    return heads, rates


def difference(a, b, bottom, convertible):
    heads, rates = a
    other, ref_rates = b
    dh, dq = heads - other, rates - ref_rates
    flip = convertible & ((heads <= bottom) != (other <= bottom))
    return {
        "head_sq": dh @ dh,
        "head_max": abs(dh).max(),
        "wet_dry": np.count_nonzero(flip),
        "flow_sq": dq @ dq,
        "flow_max": abs(dq).max(),
        "flow_net": dq.sum(),
    }


def summarize(rows):
    cells = 32436 * len(rows)
    reaches = 419 * len(rows)
    return {
        "vectors": len(rows),
        "head_values": cells,
        "reach_values": reaches,
        "head_rms_m": float(np.sqrt(rows.head_sq.sum() / cells)),
        "head_max_m": float(rows.head_max.max()),
        "wet_dry_disagreements": int(rows.wet_dry.sum()),
        "reach_rms_m3_d": float(np.sqrt(rows.flow_sq.sum() / reaches)),
        "reach_max_m3_d": float(rows.flow_max.max()),
        "max_abs_net_difference_m3_d": float(rows.flow_net.abs().max()),
    }


def verify(root, inputs, mf6, out):
    out.mkdir(parents=True, exist_ok=True)
    source = (inputs / "model.dw").resolve()
    require(file_hash(source) == INPUT, "model.dw")
    model = PreparedSetup(path=source).model
    schedule = timetable(model)
    heads, gains, _, _, indices = mf6_observations(model, schedule, mf6)
    convertible = model.cell_type[model.active] != 0
    bottom = model.interfaces[1:][model.active]
    # Keep every actual MODFLOW observation alongside the Warp trajectories.
    # The offline reader needs neither a model reader nor a MODFLOW binary.
    for start in range(0, len(heads), 65):
        sl = slice(start, start + 65)
        np.savez_compressed(
            out / f"mf6_{start:03}.npz",
            heads=heads[sl],
            rates=gains[sl],
            bottom=bottom,
            convertible=convertible,
            keys=schedule.iloc[indices[sl]][["period", "step"]].to_numpy(),
        )
    results, steps = {}, {}
    end = 0.0
    for name in RUNS:
        results[name], steps[name] = load_run(root, name, model, schedule, out)
        process = results[name]["process"]
        start = dt.datetime.fromisoformat(process["start_utc"]).timestamp()
        require(end <= start, "overlapping measurements")
        end = start + process["wall_s"]
    digests = {name: (hashlib.sha256(), hashlib.sha256()) for name in RUNS}
    rows = []
    for i, (p, s, _) in enumerate(schedule.itertuples(index=False, name=None)):
        last = len(model.periods[p][1]) - 1
        states = {}
        for name in RUNS:
            state = snapshot(root / name, p, s, last, steps[name].net_exchange.iat[i])
            states[name] = state
            for digest, data in zip(digests[name], state, strict=True):
                digest.update(data.astype("<f8", copy=False).tobytes())
        sampled = i in indices
        for left, right in (
            ("after", "before"),
            ("checked", "after"),
            ("after", "replay"),
        ):
            rows.append(
                dict(
                    period=p,
                    step=s,
                    sampled=sampled,
                    last=s == last,
                    pair=left + "_vs_" + right,
                    **difference(states[left], states[right], bottom, convertible),
                )
            )
        if sampled:
            for name in RUNS:
                rows.append(
                    dict(
                        period=p,
                        step=s,
                        sampled=True,
                        last=s == last,
                        pair=name + "_vs_mf6",
                        **difference(
                            states[name], (heads[p], gains[p]), bottom, convertible
                        ),
                    )
                )
    for name, (h, q) in digests.items():
        results[name]["sha256"] = {
            "active_heads": h.hexdigest(),
            "signed_reach_exchange": q.hexdigest(),
        }
    frame = pd.DataFrame(rows)
    comparison = {}
    for pair, group in frame.groupby("pair"):
        require(len(group) == (259 if pair.endswith("_mf6") else 1807), pair)
        comparison[pair] = summarize(group)
        if not pair.endswith("_mf6"):
            # Both sets contain the steady head, just as in the historical archives.
            archived = pd.concat([group[group.sampled], group[group["last"]]])
            require(len(archived) == 518, "incomplete archive")
            comparison[pair + "_518"] = summarize(archived)
    frame.to_csv(
        out / "differences.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    times = {k: r["solver"]["elapsed_s"] for k, r in results.items()}
    timings = {
        "speedup": times["before"] / times["after"],
        "speedup_prior_to_face_cache": times["before"] / times["replay"],
        "speedup_from_face_cache": times["replay"] / times["after"],
        "elapsed_reduction": 1.0 - times["after"] / times["before"],
        "readback_reduction": 1.0
        - results["after"]["totals"]["readbacks"]
        / results["before"]["totals"]["readbacks"],
    }
    report = {
        "model_sha256": INPUT,
        "mf6_sha256": {
            name: file_hash(mf6 / name)
            for name in ("hawea.hds", "hawea.sfr.bud", "hawea.bud.csv")
        },
        "runs": results,
        "comparisons": comparison,
        "timing": timings,
    }
    write_json(out / "result.json", report)
    require(
        results["checked"]["sha256"] == results["after"]["sha256"],
        "independent rerun differs",
    )
    print(timings, comparison["after_vs_mf6"], comparison["after_vs_before"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for option in ("root", "inputs", "mf6", "out"):
        cli.add_argument("--" + option, required=True, type=Path)
    args = cli.parse_args()
    verify(args.root, args.inputs, args.mf6, args.out)
