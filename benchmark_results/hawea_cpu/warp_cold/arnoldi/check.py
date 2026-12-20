# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check paired logs, CPU traces, profiles, independent replay and archived states offline."""

import argparse
import csv
import itertools
import math
from pathlib import Path
from statistics import median

from trajectory import HERE, ROOT, archive, read, require, steps, verify_trajectory


def contention(folder):
    process = read(folder / "process.json")
    require(process["max_threads_verified"] == 1 and process["exit_code"] == 0, folder)
    with (folder / "vcpu.csv").open() as f:
        samples = list(csv.DictReader(f))
    seconds = float(samples[-1]["elapsed_s"])
    ticks = process["ticks_per_s"]
    lost = (int(samples[-1]["steal"]) - int(samples[0]["steal"])) / ticks
    busy = (
        sum(
            int(samples[-1][k]) - int(samples[0][k])
            for k in ("user", "nice", "system", "irq", "softirq")
        )
        / ticks
    )
    intervals = []
    for a, b in itertools.pairwise(samples):
        dt = float(b["elapsed_s"]) - float(a["elapsed_s"])
        require(dt > 0, "Non-monotonic host clock")
        if dt >= 0.95:
            intervals.append((int(b["steal"]) - int(a["steal"])) / (ticks * dt))
    return {
        "process_wall_s": seconds,
        "guest_vcpu_busy_pct": 100 * busy / seconds,
        "steal_s": lost,
        "steal_pct": 100 * lost / seconds,
        "median_interval_steal_pct": 100 * median(intervals),
        "max_interval_steal_pct": 100 * max(intervals),
    }


def diagnostics(results, name):
    folder = results / name
    run = read(folder / "warp.json")
    checked = name == "checked"
    require(
        run["initial_head"] == "model.initial"
        and run["save_all_steps"]
        and run["periods"] == 259
        and run["method"] == "FGMRES"
        and run["relative_imbalance_limit"] == 2.0e-6
        and run["profile"] == "auto"
        and run["device"] == "cpu"
        and run["backend"] == "warp"
        and run["acceptance_mode"] == ("independent" if checked else "device"),
        (name, "driver settings"),
    )
    rows = steps(folder / "steps.csv.gz")
    ref = steps(ROOT / "after.csv.gz")
    production = steps(results / "after/steps.csv.gz") if checked else None
    require(len(rows) == len(ref) == 1807, "Wrong schedule length")
    for i, (r, old) in enumerate(zip(rows, ref, strict=True)):
        require(
            all(r[f] == old[f] for f in ("period", "step", "dt_days")),
            (name, i, "schedule"),
        )
        require(
            r["layout"] == "packed"
            and r["coefficients"] == "current"
            and r["cycle"] == "v"
            and r["packed_jacobian"] == "True"
            and r["graph_failed"] == "False"
            and r["linear_misses"] == r["sparse_solves"] == "0"
            and r["fgmres"] == r["mg_applications"]
            and int(r["fgmres"]) > 0
            and float(r["inner_forcing"]) == (1.0e-8 if i else 1.0e-5)
            and 0 <= float(r["max_linear_target_fraction"]) <= 1.0
            and 0 <= float(r["head_residual_m"]) <= 1.0e-6
            and 0 <= float(r["relative_imbalance"]) <= 2.0e-6,
            (name, i, "acceptance"),
        )
        require(
            int(r["graph_solves"]) == (int(r["linear_solves"]) if i else 0)
            and (not i or r["readbacks"] == r["linear_solves"])
            and (float(r["graph_cpu_s"]) > 0) == bool(i),
            (name, i, "graph"),
        )
        changed = name != "before" and i != 0
        require(
            float(r["coarse_gain"]) == (1.0 if changed else 1.5)
            and float(r["horizontal_coarse_scale"]) == (0.5 if changed else 1.0)
            and 0
            <= int(r["skipped_second_passes"])
            <= (int(r["fgmres"]) if changed else 0),
            (name, i, "coarse inverse and Arnoldi settings"),
        )
        if checked:
            require(
                r["independent_accepted"] == "True"
                and 0 <= float(r["audit_imbalance"]) <= 2.0e-6,
                (i, "independent acceptance"),
            )
            for key in (
                "newton",
                "fgmres",
                "restarts",
                "skipped_second_passes",
                "relative_imbalance",
                "head_residual_m",
                "net_exchange",
                "max_linear_target_fraction",
            ):
                require(r[key] == production[i][key], (i, key))
    total = {
        key: sum(int(x[key]) for x in rows)
        for key in (
            "newton",
            "fgmres",
            "mg_applications",
            "restarts",
            "linear_solves",
            "linear_misses",
            "sparse_solves",
            "graph_solves",
            "skipped_second_passes",
        )
    }
    for key in ("relative_imbalance", "head_residual_m", "max_linear_target_fraction"):
        total["peak_" + key.removeprefix("max_")] = max(float(x[key]) for x in rows)
    if checked:
        total["peak_independent_imbalance"] = max(
            float(x["audit_imbalance"]) for x in rows
        )
    graph = math.fsum(float(r["graph_cpu_s"]) for r in rows)
    transient = total["fgmres"] - int(rows[0]["fgmres"])
    return dict(
        steps=len(rows),
        wall_s=run["elapsed_s"],
        process_cpu_s=run["process_cpu_s"],
        steady_fgmres=int(rows[0]["fgmres"]),
        transient_fgmres=transient,
        graph_cpu_s=graph,
        graph_us_per_column=1.0e6 * graph / transient,
        scheduler_wait_to_final_step_s=int(rows[-1]["runqueue_wait_ns"]) * 1.0e-9,
        **total,
        **contention(folder),
    )


def check_profile(results, name, trajectory):
    folder = results / ("profile-" + name)
    profile = read(folder / "profile/profile.json")
    require(
        profile["threads"] == 1
        and profile["matched_saved_iterations_and_imbalance"] == 141
        and profile["profiled_steps"] == 140
        and profile["initial_head"] == "model.initial"
        and profile["preparation"] == "numpy"
        and profile["backend"] == "warp"
        and [
            profile["heads_sha256_including_steady"],
            profile["flow_sha256_including_steady"],
        ]
        == trajectory["first_20_periods_sha256"],
        (name, "profile"),
    )
    require(
        read(folder / "process.json")["source_sha256"]
        == read(results / name / "process.json")["source_sha256"],
        (name, "profile source"),
    )
    return dict(
        cpu_s=profile["process_cpu_s"],
        graph_cpu_s=profile["exclusive_cpu_s"]["graph"],
        newton=profile["newton"],
        fgmres=profile["fgmres"],
        **contention(folder),
    )


def paired_periods(results, *, by_step=False):
    """Match each transient step or seven-step period to the same forcing."""
    fields = ("fgmres", "graph_cpu_s", "seconds")

    def periods(name):
        rows = steps(results / name / "steps.csv.gz")[1:]
        if by_step:
            return {key: [float(r[key]) for r in rows] for key in fields}
        values = {key: [] for key in fields}
        for _, group in itertools.groupby(rows, key=lambda r: r["period"]):
            items = list(group)
            require(len(items) == 7, "Incomplete period")
            for key in fields:
                values[key].append(math.fsum(float(r[key]) for r in items))
        return values

    old, new = periods("before"), periods("after")
    comparison = {}
    for key in fields:
        ratios = [b / a for a, b in zip(old[key], new[key], strict=True)]
        require(len(ratios) == (1806 if by_step else 258), "Missing comparison")
        comparison[key] = {
            "improved": sum(r < 1.0 for r in ratios),
            "unchanged": sum(r == 1.0 for r in ratios),
            "worse": sum(r > 1.0 for r in ratios),
            "median_reduction_pct": 100 * (1.0 - median(ratios)),
        }
    return comparison


def check(results):
    runs = {}
    pre, post = read(results / "pre.json"), read(results / "post.json")
    for name in ("before", "after", "checked"):
        process = read(results / name / "process.json")
        require(
            process["driver_sha256"]
            == read(results / "before/process.json")["driver_sha256"],
            "Different driver",
        )
        for key in ("model", "vcpu"):
            require(process[key] == pre[key] == post[key], "Machine or CPU changed")
        stats = diagnostics(results, name)
        trajectory = verify_trajectory(results, name)
        require(trajectory["vs_mf6"]["wet_dry_disagreements"] == 0, (name, "wet/dry"))
        if name != "checked":
            stats["profile"] = check_profile(results, name, trajectory)
        else:
            require(
                trajectory["sha256"]
                == read(results / "after/trajectory.json")["sha256"]
                and process["source_sha256"]
                == read(results / "after/process.json")["source_sha256"],
                "Independent replay mismatch",
            )
        stats["vs_mf6"] = trajectory["vs_mf6"]
        runs[name] = stats
    a, b = runs["before"], runs["after"]
    changes = {
        key: 100 * (1.0 - b[key] / a[key])
        for key in (
            "fgmres",
            "transient_fgmres",
            "graph_cpu_s",
            "graph_us_per_column",
            "process_cpu_s",
            "wall_s",
        )
    }
    return {
        "runs": runs,
        "percent_reduction": changes,
        "paired_steps": paired_periods(results, by_step=True),
        "paired_periods": paired_periods(results),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=HERE / "results")
    cli.add_argument(
        "--save",
        action="store_true",
        help="Write a fresh summary after all checks pass",
    )
    args = cli.parse_args()
    report = check(args.results)
    if args.save:
        archive._write(args.results / "summary.json", report)
    else:
        require(read(args.results / "summary.json") == report, "Saved summary differs")
    print(report["percent_reduction"])
