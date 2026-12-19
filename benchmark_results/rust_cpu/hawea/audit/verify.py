# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check completed runs against raw MF6 and the two archived trajectories."""

import argparse
import datetime
import gzip
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
from flopy.utils import CellBudgetFile, HeadFile

from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    )


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record_text(src, target):
    log = src.read_text().replace(str(Path.cwd()), "<experiment>")
    log = log.replace(str(Path(__file__).resolve().parent), "<audit>")
    log = re.sub(r"/[^ ]*/venv/", "<venv>/", log)
    log = log.replace(str(Path.cwd().parent / "cache" / "warp"), "<warp-cache>")
    log = log.replace(str(Path.cwd().parent / "model.dw"), "<inputs>/model.dw")
    if target.suffix == ".gz":
        target.write_bytes(gzip.compress(log.encode(), mtime=0))
    else:
        target.write_text(log)


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def environment(inputs, out):
    versions = {
        k: importlib.metadata.version(k)
        for k in ("warp-lang", "numpy", "scipy", "pandas", "flopy", "maturin", "pytest")
    }
    meta = {
        "cpu": next(
            x.split(":")[1].strip()
            for x in Path("/proc/cpuinfo").read_text().splitlines()
            if "model name" in x
        ),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "rustc": command("rustc", "--version"),
        "cargo": command("cargo", "--version"),
        "packages": versions,
        "mf6": command("mf6", "-v"),
        "mf6_sha256": file_hash(Path(shutil.which("mf6"))),
        "inputs": {},
    }
    if Path("/sys/fs/cgroup/cpu.max").exists():
        meta["cpu_max"] = Path("/sys/fs/cgroup/cpu.max").read_text().strip()
    for tree in ["upstream", "feature", "dev"]:
        meta[tree] = command("git", "-C", tree, "rev-parse", "HEAD")
    for tree in ["feature", "dev"]:
        record_text(Path(f"build-{tree}.log"), out / f"build-{tree}.log")
        (binary,) = Path(tree + "-whl/darcywarp_rust").glob("*.so")
        meta[tree + "_binary"] = file_hash(binary)
        meta[tree + "_libs"] = re.findall(
            r"^\s*([\w.-]+) =>", command("ldd", binary), re.MULTILINE
        )
    for file in [
        "model.dw",
        "hawea-mf6.zip",
        "steady_seed.npz",
        "results/rust_cpu/native_4_steps.csv",
    ]:
        sha = command(
            "git", "-C", "upstream", "rev-parse", "HEAD:benchmark_results/hawea/" + file
        )
        require(sha == command("git", "hash-object", inputs / file), file)
        meta["inputs"][file] = {"git": sha, "sha256": file_hash(inputs / file)}
    for src, name in [
        (inputs / "results/rust_cpu/heads", "rust"),
        (Path("dev/benchmark_results/hawea_cpu/results/heads"), "packed"),
    ]:
        manifest = src / "SHA256SUMS"
        if name == "rust":
            manifest = Path(
                "upstream/benchmark_results/hawea/results/rust_cpu/heads/SHA256SUMS"
            )
        hashes = {}
        for line in manifest.read_text().splitlines():
            digest, block = line.split()
            require(file_hash(src / block) == digest, block)
            hashes[block] = digest
        require(len(hashes) == 7, "archives")
        meta[name + "_heads"] = hashes
    write_json(out / "environment.json", meta)
    return meta


def errors(x):
    return {
        "values": x.size,
        "rms": float(np.sqrt(np.mean(x * x))),
        "max_abs": float(np.max(np.abs(x))),
    }


def mf6_observations(model, schedule, src):
    """Read and validate both timed series without loading a pilot head."""
    budget = read_csv(src / "hawea.bud.csv")
    require(len(budget) == 1807 and np.isfinite(budget.values).all(), "MF6 budget")
    pct = (
        200
        * (budget.TOTAL_IN - budget.TOTAL_OUT)
        / (budget.TOTAL_IN + budget.TOTAL_OUT)
    )
    np.testing.assert_allclose(pct, budget.PERCENT_DIFFERENCE, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        budget.time, schedule.dt_days.cumsum(), rtol=0, atol=1e-7
    )
    records = [(0, 0), *((4, p) for p in range(1, 259))]
    sampled = [0, *range(5, 1807, 7)]
    heads = []
    gains = []
    with (
        HeadFile(src / "hawea.hds", precision="double") as h,
        CellBudgetFile(src / "hawea.sfr.bud", precision="double") as b,
    ):
        for f in (h, b):
            require(records == f.get_kstpkper(), "MF6 observation steps")
            np.testing.assert_allclose(
                f.get_times(), budget.time.iloc[sampled], rtol=0, atol=1e-7
            )
        for pair in records:
            heads.append(h.get_data(kstpkper=pair)[model.active])
            (q,) = b.get_data(text="GWF", kstpkper=pair)
            np.testing.assert_array_equal(q.node, np.arange(1, 420))
            gains.append(q.q.copy())
    heads, gains = np.asarray(heads), np.asarray(gains)
    require(heads.shape == (259, 32436) and np.max(np.abs(heads)) < 1e5, "MF6 heads")
    require(gains.shape == (259, 419) and np.isfinite(gains).all(), "MF6 exchange")
    return heads, gains, budget, pct, sampled


def reference(model, inputs, schedule, out):
    src = Path("model")
    log = Path("runs/mf6.log")
    require("Normal termination of simulation" in log.read_text(), "MF6 termination")
    require(
        len(re.findall(r"Solving:\s+Stress period:", log.read_text())) == 1807,
        "MF6 solve count",
    )
    record_text(log, out / "mf6.log.gz")
    record_text(src / "hawea.bud.csv", out / "mf6.bud.csv.gz")
    heads, gains, budget, pct, sampled = mf6_observations(model, schedule, src)
    ic = np.array(
        [
            np.fromstring(x, sep=" ")
            for x in (src / "hawea.ic").read_text().splitlines()
            if len(x.split()) == 170
        ]
    )
    ic = ic.reshape(model.shape)[model.active]
    initial = model.initial[model.active]
    with np.load(inputs / "steady_seed.npz") as npz:
        seed = npz["head"][model.active]
    ref = {
        "steps": len(budget),
        "head_values": heads.size,
        "reach_records": gains.size,
        "max_abs_percent_difference": float(abs(pct).max()),
        "max_abs_signed_budget_m3_d": float(
            (budget.TOTAL_IN - budget.TOTAL_OUT).abs().max()
        ),
        "max_abs_sfr_net_vs_package_m3_d": float(
            abs(
                (budget["SFR(SFR)_OUT"] - budget["SFR(SFR)_IN"]).iloc[sampled]
                - gains.sum(axis=1)
            ).max()
        ),
        "cold_vs_mf6_ic_m": errors(initial - ic),
        "seed_vs_mf6_ic_m": errors(seed - ic),
        "seed_vs_mf6_steady_m": errors(seed - heads[0]),
        "cold_vs_mf6_steady_m": errors(initial - heads[0]),
        "files": {
            f: file_hash(src / f)
            for f in (
                "hawea.hds",
                "hawea.sfr.bud",
                "hawea.bud.csv",
                "hawea.ims",
                "hawea.ic",
            )
        },
    }
    write_json(out / "mf6.json", ref)
    return heads, gains, budget


def timetable(model):
    table = pd.DataFrame(
        [
            (p, s, float(dt))
            for p, (_, lengths) in enumerate(model.periods)
            for s, dt in enumerate(lengths)
        ],
        columns=["period", "step", "dt_days"],
    )
    require(len(table) == 1807 and len(model.periods) == 259, "Hāwea schedule")
    return table


def rounding(setup, out):
    """Use a separate matrix-free assembly on an already saved cold steady result."""
    from DARCY_WARP_PACKAGE.validation.npf662_matrix_free import (
        NPF662MatrixFreeReference,
    )
    from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662LayeredCase

    m = setup.model
    path = Path("runs/dev_one-ppm_cold_1_probe")
    h = m.initial.copy()
    h[m.active] = np.load(path / "p000.npy")
    with setup.for_run(routing_backend="device") as reader:
        f, _ = reader.read(kper=0, kstp=0)
        require(f.get("R_field") is None, "Expected embedded recharge")
        src = f["rhs"].copy()
        for cell, q in f["wel_entries"]:
            src[cell] += q
        case = NPF662LayeredCase(
            kx=m.kx,
            ky=m.ky,
            kz=m.kz,
            active=m.active,
            fixed=f["bc_mask"].astype(bool),
            values=f["bc_values"],
            source=src,
            initial=m.initial,
            dx=m.dx,
            dy=m.dy,
            z_interfaces=m.interfaces,
            cell_type=m.cell_type,
            ghb_head=f["ghb_head"],
            ghb_conductance=f["ghb_conductance"],
            sfr_packages=f["sfr_packages"],
            pass_through=m.pass_through,
            reducing_wel_entries=f["reducing_wel_entries"],
        )
        ref = NPF662MatrixFreeReference(case=case)
        status, fields = ref.evaluate(
            head=h, relative_tolerance=1e-10, head_tolerance_m=1e-8
        )
        r = fields["residual"]
        np.testing.assert_allclose(
            status["physical_rms"],
            read_csv(path / "steps.csv").physical_rms[0],
            rtol=1e-7,
        )
        mask = (case.ghb_conductance > 0) & m.active
        quantum = np.spacing(h[mask]) * case.ghb_conductance[mask]
        # Independently round each GHB exchange to the nearest representable rate,
        # holding all other fluxes at their observed values. Not a global bound.
        rem = r[mask] - quantum * np.rint(r[mask] / quantum)
        through = status["gross_throughput"]
        stats = {
            "state": path.name,
            "cells": int(mask.sum()),
            "conductances": np.unique(case.ghb_conductance[mask]).tolist(),
            "rate_increment_m3_d": np.unique(quantum).tolist(),
            "relative": float(status["relative_cell_imbalance"]),
            "head_rms_m": float(status["acceptance_head_residual_rms"]),
            "strict_accepted": bool(status["independent_accepted"]),
            "max_abs_cell_m3_d": float(abs(r).max()),
            "share_sum_squares_ghb": float((r[mask] ** 2).sum() / (r * r).sum()),
            "share_l1_ghb": float(abs(r[mask]).sum() / abs(r).sum()),
            "relative_from_nearest_ghb_with_other_flows_held": float(
                abs(rem).sum() / through
            ),
            "throughput_m3_d": float(through),
            "strict_l1_budget_m3_d": float(through * 1e-10),
            "nearest_ghb_l1_m3_d": float(abs(rem).sum()),
            "nearest_ghb_rms_over_grid_m3_d": float(
                np.sqrt((rem**2).sum() / m.active.sum())
            ),
        }
        write_json(out / "roundoff.json", stats)
        pd.DataFrame(
            {
                "cell_flat": np.flatnonzero(mask),
                "head_m": h[mask],
                "increment": quantum,
                "residual": r[mask],
                "nearest_remainder": rem,
            }
        ).to_csv(out / "ghb.csv", index=False)


def archive_comparison(base, path, model, heads, gains, out):
    """Compare both saved steps, then compare only contemporaneous states to MF6."""
    n = heads.shape[0]
    direct = base is None
    if not direct:
        np.testing.assert_array_equal(model.active, np.load(path / "active.npy"))
    convertible = model.cell_type[model.active] != 0
    bottom = model.interfaces[1:][model.active]
    cells = np.argwhere(model.active)
    digest = hashlib.sha256(model.active.astype(bool).tobytes())
    weekly = []
    disagreements = []
    by_kind = {"p": [], "end": []}
    native = (path / "reach000.npy").exists()
    for first in range(0, n, 40):
        with ExitStack() as stack:
            if not direct:
                block = stack.enter_context(
                    np.load(base / f"heads_{first:03}_{min(first + 39, n - 1):03}.npz")
                )
                np.testing.assert_array_equal(block["active"], model.active)
            for p in range(first, min(first + 40, n)):
                row = {"period": p, "step": 4 if p else 0}
                for kind in ("p",) if direct else ("p", "end"):
                    stem = f"{kind}{p:03}"
                    x = np.load(path / (stem + ".npy"))
                    require(x.shape == (32436,) and np.max(abs(x)) < 1e5, stem)
                    digest.update(x.astype("<f8", copy=False).tobytes())
                    if not direct:
                        y = block[stem]
                        require(y.shape == x.shape and np.max(abs(y)) < 1e5, stem)
                        delta = x - y
                        mismatch = np.count_nonzero(
                            convertible & ((x > bottom) != (y > bottom))
                        )
                        row.update(
                            {
                                kind + "_archive_sq_m2": float(delta @ delta),
                                kind + "_archive_max_m": float(abs(delta).max()),
                                kind + "_archive_exact": bool(np.array_equal(x, y)),
                                kind + "_archive_wetdry": mismatch,
                            }
                        )
                        by_kind[kind].append(
                            (
                                row[kind + "_archive_sq_m2"],
                                row[kind + "_archive_max_m"],
                                row[kind + "_archive_exact"],
                                mismatch,
                            )
                        )
                    if kind == "p":
                        delta = x - heads[p]
                        flipped = np.flatnonzero(
                            convertible & ((x > bottom) != (heads[p] > bottom))
                        )
                        for j in flipped:
                            disagreements.append(
                                [
                                    p,
                                    row["step"],
                                    *cells[j],
                                    bottom[j],
                                    x[j],
                                    heads[p, j],
                                ]
                            )
                        i = int(np.argmax(abs(delta)))
                        z, r, c = cells[i]
                        row.update(
                            mf6_sq_m2=float(delta @ delta),
                            mf6_max_m=abs(delta[i]),
                            layer=z,
                            row=r,
                            column=c,
                            run_m=x[i],
                            mf6_m=heads[p, i],
                            mf6_wetdry=len(flipped),
                            mf6_dry=np.count_nonzero(
                                convertible & (heads[p] <= bottom)
                            ),
                            run_dry=np.count_nonzero(convertible & (x <= bottom)),
                        )
                if native:
                    q = np.load(path / f"reach{p:03}.npy")
                    require(
                        q.shape == (419,) and np.isfinite(q).all(), "reach exchange"
                    )
                    dq = q - gains[p]
                    row.update(
                        reach_sq=float(dq @ dq),
                        reach_max=float(abs(dq).max()),
                        reach_net=float(dq.sum()),
                        reach_index=int(np.argmax(abs(dq))),
                    )
                weekly.append(row)
    frame = pd.DataFrame(weekly)
    frame.to_csv(out / "weekly.csv", index=False)
    if disagreements:
        pd.DataFrame(
            disagreements,
            columns=[
                "period",
                "step",
                "layer",
                "row",
                "column",
                "bottom_m",
                "run_m",
                "mf6_m",
            ],
        ).to_csv(out / "mf6_wet_dry.csv", index=False)
    maximum = frame.loc[frame.mf6_max_m.idxmax()]
    result = {
        "head_sha256": digest.hexdigest(),
        "mf6": {
            "values": heads.size,
            "convertible_classifications": int(convertible.sum() * n),
            "rms_mm": float(np.sqrt(frame.mf6_sq_m2.sum() / heads.size) * 1000),
            "max_abs_mm": float(frame.mf6_max_m.max() * 1000),
            "argmax_period_step_layer_row_column": [
                int(maximum[k]) for k in ("period", "step", "layer", "row", "column")
            ],
            "wet_dry_disagreements": int(frame.mf6_wetdry.sum()),
            "dry_total": int(frame.run_dry.sum()),
            "reference_dry_total": int(frame.mf6_dry.sum()),
        },
    }
    if native:
        result["mf6"].update(
            reach_values=gains.size,
            reach_rms_m3_d=float(np.sqrt(frame.reach_sq.sum() / gains.size)),
            reach_max_abs_m3_d=float(frame.reach_max.max()),
            max_abs_net_difference_m3_d=float(frame.reach_net.abs().max()),
        )
    if not direct:
        result["archive"] = str(
            base.relative_to(Path("dev"))
            if base.is_relative_to("dev")
            else "upstream/results/rust_cpu/heads"
        )
        for kind, items in {**by_kind, "both": by_kind["p"] + by_kind["end"]}.items():
            a = np.asarray(items)
            result["archive_" + kind] = {
                "vectors": len(items),
                "exact": int(a[:, 2].sum()),
                "rms_mm": float(np.sqrt(a[:, 0].sum() / (len(items) * 32436)) * 1000),
                "max_abs_mm": float(a[:, 1].max() * 1000),
                "wet_dry_disagreements": int(a[:, 3].sum()),
            }
    return result


def same_steps(table, ref, keys):
    require(len(table) == len(ref) == 1807, "missing step")
    return int(sum((table[keys].to_numpy() == ref[keys].to_numpy()).all(axis=1)))


def check_run(label, inputs, results, model, schedule, mf6, meta):
    path = Path("runs") / label
    out = results / label
    out.mkdir(exist_ok=True)
    native = label not in ("packed", "direct")
    timing = read_json(path.with_suffix(".time.json"))
    record_text(
        path.with_suffix(".log"), out / ("output.log" if native else "output.log.gz")
    )
    summary = {"process": timing}
    if native:
        data = read_json(path / "run.json")
        summary["solver"] = data
        branch = label.split("_")[0]
        require(
            meta[branch] == data["revision"]
            and meta[branch + "_binary"] == data["binary_sha256"],
            "version",
        )
        accepted = data["accepted"]
        require((timing["exit_code"] == 0) == accepted, "exit status")
        require(
            data["forbidden_calls"] == 0
            and data["engine_calls"] == data["completed_steps"] + int(not accepted),
            "execution path",
        )
        require(
            not data["workers_requested"]
            or data["workers_requested"] == data["workers"],
            "worker count",
        )
        if not accepted:
            require(
                data.get("error") and "RuntimeError" in data["error"],
                "unexpected failure",
            )
        if data["completed_steps"] == 0:
            require(not accepted and data["at"] == [0, 0], "empty run")
            return summary
    else:
        require(timing["exit_code"] == 0, "Warp failed")
        if label == "direct":
            path = path / "dw_output"
            (elapsed,) = re.findall(
                r"^258 ([0-9.]+) ", Path("runs/direct.log").read_text(), re.MULTILINE
            )
            summary["solver"] = {
                "workflow_s": float(elapsed),
                "acceptance": "independent",
                "linear": "SuperLU",
            }
        else:
            summary["solver"] = read_json(path / "warp.json")
            summary["solver"]["workflow_s"] = summary["solver"]["elapsed_s"]
    steps = read_csv(path / "steps.csv")
    record_text(path / "steps.csv", out / "steps.csv.gz")
    require(
        len(steps) == (data["completed_steps"] if native else 1807), "log truncation"
    )
    for k in schedule.columns:
        if k != "dt_days" or label != "direct":
            np.testing.assert_array_equal(steps[k], schedule[k][: len(steps)])
    stats = {"steps": len(steps)}
    for k in (
        "fgmres",
        "newton",
        "trials",
        "sparse_solves",
        "mg_applications",
        "backtracks",
        "dry_source_cells",
        "seeded_cells",
        "stalled_seeds",
        "native_s",
        "audit_s",
    ):
        if k in steps:
            stats[k] = steps[k].sum().item()
    for k in (
        "linear_relative",
        "relative_imbalance",
        "physical_rms",
        "head_rms",
        "max_cell_residual",
        "signed_imbalance",
        "audit_imbalance",
        "audit_head_rms",
        "exchange_error",
        "routing_error",
        "head_residual",
        "head_residual_m",
    ):
        if k in steps and steps[k].notna().any():
            stats["max_abs_" + k] = float(abs(steps[k]).max())
    summary["diagnostics"] = stats
    if native:
        require(np.isfinite(steps.values).all(), "nonfinite diagnostics")
        ctrl = data["controls"]
        require((steps.free_rows == 32436).all(), "unknowns")
        require(
            (
                (steps.physical_rms <= ctrl["npf_final_physical_tolerance"])
                | (steps.relative_imbalance <= ctrl["npf_final_relative_tolerance"])
            ).all()
            and (steps.head_rms <= ctrl["npf_final_head_tolerance_m"]).all(),
            "acceptance",
        )
        if "audit_imbalance" in steps:
            stats["independently_accepted"] = len(steps)
            stats["reach_checks"] = 419 * len(steps)
            stats["max_abs_difference_in_imbalance"] = float(
                abs(steps.audit_imbalance - steps.relative_imbalance).max()
            )
        if not accepted or data["steady_only"]:
            return summary
    require(len(steps) == 1807, "incomplete trajectory")
    heads, gains, budget = mf6
    common = ["period", "step", "dt_days", "newton", "fgmres"]
    if native:
        stats["signed_balance_volume_m3"] = float(
            (steps.signed_imbalance * steps.dt_days).sum()
        )
        stats["absolute_net_balance_volume_m3"] = float(
            (steps.signed_imbalance.abs() * steps.dt_days).sum()
        )
        stats["net_sfr_gain_volume_m3"] = float(
            ((steps.sfr_gain - steps.sfr_loss) * steps.dt_days).sum()
        )
        stats["steps_above_one_ppm"] = int((steps.relative_imbalance > 1e-6).sum())
        stats["steps_above_production_head_threshold"] = int(
            (steps.head_rms > 1e-8).sum()
        )
        stats["steps_outside_production_acceptance"] = int(
            (
                ((steps.relative_imbalance > 1e-10) & (steps.physical_rms > 1e-12))
                | (steps.head_rms > 1e-8)
            ).sum()
        )
        stats["max_abs_net_sfr_difference_vs_mf6_budget_m3_d"] = float(
            abs(
                steps.sfr_gain
                - steps.sfr_loss
                - (budget["SFR(SFR)_OUT"] - budget["SFR(SFR)_IN"])
            ).max()
        )
        stats["delta_net_sfr_volume_vs_mf6_m3"] = float(
            (
                (
                    steps.sfr_gain
                    - steps.sfr_loss
                    - (budget["SFR(SFR)_OUT"] - budget["SFR(SFR)_IN"])
                )
                * steps.dt_days
            ).sum()
        )
        base = inputs / "results/rust_cpu/heads"
        orig = read_csv(inputs / "results/rust_cpu/native_4_steps.csv")
        require(orig.independent_accepted.all(), "prior checks")
        keys = common + ["trials", "linear_relative", "relative_imbalance"]
        stats["exact_steps_vs_original"] = same_steps(steps, orig, keys)
        prior = Path("dev/benchmark_results/rust_cpu/hawea/warm_start")
        after = read_csv(prior / "after_steps.csv")
        stats["exact_steps_vs_dev"] = same_steps(steps, after, keys)
        if "seeded_cells" in steps:
            stats["exact_steps_vs_dev_including_seeds"] = same_steps(
                steps,
                after,
                keys + ["seeded_cells", "dry_source_cells", "stalled_seeds"],
            )
    elif label == "packed":
        base = Path("dev/benchmark_results/hawea_cpu/results/heads")
        require(
            (steps.sparse_solves == 0).all()
            and (steps.layout == "packed").all()
            and (steps.cycle == "v").all(),
            "Warp dispatch",
        )
        stats["exact_steps_vs_packed"] = same_steps(
            steps,
            read_csv(base.parent / "steps.csv"),
            common
            + [
                "mg_applications",
                "backtracks",
                "sparse_solves",
                "relative_imbalance",
                "head_residual_m",
            ],
        )
    else:
        base = None
        stats["exact_steps_vs_direct"] = same_steps(
            steps,
            read_csv(
                "upstream/benchmark_results/hawea/results/rust_cpu/warp_steps.csv"
            ),
            list(steps.columns),
        )
    summary.update(archive_comparison(base, path, model, heads, gains, out))
    if native:
        compare = read_json(prior / "comparison.json")
        for key in ("before", "after"):
            summary["digest_matches_" + key] = (
                summary["head_sha256"] == compare[key]["head_sha256"]
            )
    return summary


def group_runs(all_runs):
    groups = {}
    for label, data in all_runs.items():
        solver = data["solver"]
        if "all_heads" in solver and not solver["steady_only"]:
            key = label.rsplit("_checked", 1)[0].rsplit("_", 1)[0]
            groups.setdefault(key, []).append(label)
    report = {}
    for name, labels in groups.items():
        initial = all_runs[labels[0]]
        table = read_csv(Path("runs") / labels[0] / "steps.csv")
        keys = [
            k
            for k in table
            if not k.endswith("_s")
            and k != "seconds"
            and k
            not in (
                "audit_imbalance",
                "audit_head_rms",
                "exchange_error",
                "routing_error",
            )
        ]
        records = {}
        for label in labels:
            data = all_runs[label]
            records[label] = {
                "all_active_heads_bitwise": data["solver"]["all_heads"]
                == initial["solver"]["all_heads"],
                "all_reach_fields_bitwise": data["solver"]["all_reaches"]
                == initial["solver"]["all_reaches"],
                "exact_step_records": same_steps(
                    table, read_csv(Path("runs") / label / "steps.csv"), keys
                ),
            }
        report[name] = {"reference": labels[0], "cases": records, "step_columns": keys}
    return report


def every_step(model, table, all_runs, out):
    """Check the entire trajectories, including the 1,548 times absent from MF6."""
    before = "feature_published_seed_1_checked"
    after = "dev_published_seed_1_checked"
    cold = "dev_published_cold_1_checked"
    active = model.active
    cells = np.argwhere(active)
    bottom = model.interfaces[1:][active]
    convertible = model.cell_type[active] != 0
    for name, left, right in [("branches", before, after), ("initial", after, cold)]:
        if not all(k in all_runs and "mf6" in all_runs[k] for k in (left, right)):
            continue
        rows = []
        differences = []
        streams = [hashlib.sha256(), hashlib.sha256()]
        for p, s, _ in table.itertuples(index=False, name=None):
            key = (
                f"p{p:03}"
                if s == (4 if p else 0)
                else f"end{p:03}"
                if s == 6
                else f"t{p:03}_{s}"
            )
            x, y = (
                np.load(Path("runs") / label / (key + ".npy"))
                for label in (left, right)
            )
            for d, v in zip(streams, (x, y), strict=True):
                d.update(v.tobytes())
            delta = x - y
            mismatch = np.flatnonzero(convertible & ((x > bottom) != (y > bottom)))
            i = int(np.argmax(abs(delta)))
            z, r, c = cells[i]
            rows.append(
                {
                    "period": p,
                    "step": s,
                    "squared_sum_m2": delta @ delta,
                    "max_abs_m": abs(delta[i]),
                    "layer": z,
                    "row": r,
                    "column": c,
                    "wet_dry": len(mismatch),
                }
            )
            for j in mismatch:
                z, r, c = cells[j]
                differences.append(
                    {
                        "period": p,
                        "step": s,
                        "layer": z,
                        "row": r,
                        "column": c,
                        "bottom_m": bottom[j],
                        "left_m": x[j],
                        "right_m": y[j],
                    }
                )
        for d, label in zip(streams, (left, right), strict=True):
            require(
                d.hexdigest() == all_runs[label]["solver"]["all_heads"],
                "checked trajectory",
            )
        frame = pd.DataFrame(rows)
        info = {
            "left": left,
            "right": right,
            "values": len(rows) * len(bottom),
            "rms_mm": float(
                1000 * np.sqrt(frame.squared_sum_m2.sum() / (len(rows) * len(bottom)))
            ),
            "max_mm": float(1000 * frame.max_abs_m.max()),
            "wet_dry": len(differences),
        }
        if name == "branches":
            prev = read_csv(
                "dev/benchmark_results/rust_cpu/hawea/warm_start/heads_by_step.csv"
            )
            info["previous_max_and_wet_count_matching_steps"] = int(
                (
                    (prev.max_m == frame.max_abs_m)
                    & (prev.wet_mismatch == frame.wet_dry)
                ).sum()
            )
        write_json(out / (name + ".json"), info)
        frame.to_csv(out / (name + "_steps.csv"), index=False)
        pd.DataFrame(
            differences,
            columns=[
                "period",
                "step",
                "layer",
                "row",
                "column",
                "bottom_m",
                "left_m",
                "right_m",
            ],
        ).to_csv(out / (name + "_wet_dry.csv"), index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    inp = args.inputs.resolve()
    setup = PreparedSetup(path=inp / "model.dw")
    schedule = timetable(setup.model)
    meta = environment(inp, out)
    mf6 = reference(setup.model, inp, schedule, out)
    if Path("runs/dev_one-ppm_cold_1_probe/p000.npy").exists():
        rounding(setup, out)
    all_runs = {}
    for name in ["api-env", "api-warp", "api-default", "import-raw", "import-prepared"]:
        path = Path("runs") / name
        if path.with_suffix(".json").exists():
            for suffix in [".log", ".json"]:
                record_text(path.with_suffix(suffix), out / (name + suffix))
    for path in sorted(Path("runs").glob("*.time.json")):
        label = path.name.removesuffix(".time.json")
        if label == "mf6":
            shutil.copyfile(path, out / path.name)
            continue
        print("Validating", label, flush=True)
        result = check_run(label, inp, out, setup.model, schedule, mf6, meta)
        write_json(out / label / "result.json", result)
        all_runs[label] = result
    every_step(setup.model, schedule, all_runs, out)
    write_json(out / "replays.json", group_runs(all_runs))
    sequence = []
    for run in [
        read_json(out / "mf6.time.json") | {"run": "mf6", "steps": 1807},
        *[
            x["process"]
            | {
                "run": name,
                "steps": x.get("diagnostics", {}).get("steps", 0),
                "workflow_s": x["solver"].get("workflow_s"),
            }
            for name, x in all_runs.items()
        ],
    ]:
        sequence.append(
            {
                k: run.get(k)
                for k in (
                    "run",
                    "start_utc",
                    "steps",
                    "exit_code",
                    "wall_s",
                    "workflow_s",
                    "cpu_s",
                    "mean_cores",
                    "peak_rss_kib",
                )
            }
        )
    seq = pd.DataFrame(sequence).sort_values("start_utc")
    start = seq.start_utc.map(lambda t: datetime.datetime.fromisoformat(t).timestamp())
    require(
        ((start + seq.wall_s).iloc[:-1].to_numpy() <= start.iloc[1:].to_numpy()).all(),
        "overlapping measurements",
    )
    seq.to_csv(out / "sequence.csv", index=False)
    mf6_time = read_json(out / "mf6.time.json")["wall_s"]
    complete = []
    for name in seq.loc[seq.steps == 1807, "run"]:
        if name == "mf6":
            continue
        item = all_runs[name]
        process = item["process"]
        require(process["exit_code"] == 0, f"Rejected {name}")
        complete.append(
            {
                "run": name,
                "workflow_s": item["solver"]["workflow_s"],
                "wall_s": process["wall_s"],
                "cpu_s": process["cpu_s"],
                "mean_cores": process["mean_cores"],
                "mf6_wall_over_run_wall": mf6_time / process["wall_s"],
                **item["diagnostics"],
                **{k: v for k, v in item["mf6"].items() if not isinstance(v, list)},
                "archive_vectors": item.get("archive_both", {}).get("vectors"),
                "archive_exact": item.get("archive_both", {}).get("exact"),
                "head_sha256": item["head_sha256"],
            }
        )
    pd.DataFrame(complete).to_csv(out / "complete.csv", index=False)


if __name__ == "__main__":
    main()
