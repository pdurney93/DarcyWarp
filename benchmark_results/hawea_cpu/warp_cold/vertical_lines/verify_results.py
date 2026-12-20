# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit full Hāwea runs against the saved FP64 trajectory and CPU counters."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "arnoldi"))
sys.path.insert(0, str(HERE.parent / "column_sweeps"))
import pinned
from check import check_profile, diagnostics, read, require, steps
from measure import write
from trajectory import blocks

ARCHIVE = HERE.parent / "arnoldi/results"
EXPECTED = read(ARCHIVE / "after/trajectory.json")
CLOCK = {"runqueue_wait_ns", "seconds", "graph_cpu_s", "audit_s"}
AUDIT = {"independent_accepted", "audit_imbalance"}


def record(raw, dest, *, compare_arrays=False):
    # Hash every active head and signed reach rate. The local audit additionally
    # decodes and compares all FP64 bits of the archived state in small blocks.
    hashes = pinned.hash_warp(raw)
    write(dest / "hashes.json", hashes)
    require(hashes == EXPECTED["sha256"], (dest, "FP64 trajectory changed"))
    if compare_arrays:
        count = sum(len(data) for _, data, _ in blocks(ARCHIVE, "checked", raw))
        require(count == 1807, "Incomplete decoded archive")


def profile_data(root, name):
    stats = check_profile(root, name, EXPECTED)
    with (root / ("profile-" + name) / "profile/samples.csv").open() as f:
        entries = [r for r in csv.DictReader(f) if r["phase"] == "graph"]
    stats["graph_samples"] = sum(int(r["samples"]) for r in entries)
    stats["by_kernel"] = {
        r["symbol"]: int(r["samples"]) for r in entries if r["module"] == "warp-kernel"
    }
    return stats


def validate(root, name):
    info = diagnostics(root, name)
    folder = root / name
    require(read(folder / "hashes.json") == EXPECTED["sha256"], (name, "hashes"))
    actual = steps(folder / "steps.csv.gz")
    reference = steps(ARCHIVE / "after/steps.csv.gz")
    for i, (a, b) in enumerate(zip(actual, reference, strict=True)):
        fields = set(b) - CLOCK
        if name == "checked":
            fields -= AUDIT
        for key in fields:
            require(a[key] == b[key], (name, i, key, a[key], b[key]))
    info["matched_archived_steps"] = len(actual)
    info["source_sha256"] = read(folder / "process.json")["source_sha256"]
    return info


def check(root, *, revisions=None):
    """Audit a pair of cold Warp runs against the same archived trajectory."""
    if revisions is None:
        revisions = (
            read(ARCHIVE / "after/process.json")["source_sha256"],
            "f3773170f2376970d9f58e94d3856d6e5ee673b48067f3db0e45afa749d13bcd",
        )
    baseline, updated = revisions
    pre, post = read(root / "pre.json"), read(root / "post.json")
    result = {}
    for name in ("baseline", "after", "checked", "planes"):
        if name in {"checked", "planes"} and not (root / name).exists():
            continue
        proc = read(root / name / "process.json")
        for k in ("model", "vcpu"):
            require(proc[k] == pre[k] == post[k], "CPU changed during measurement")
        driver = read(ARCHIVE / "after/process.json")["driver_sha256"]
        if name == "planes":
            driver = hashlib.sha256((HERE / "planes.py").read_bytes()).hexdigest()
            submitted = read(root / name / "submissions.json")
            require(submitted["solve_planes"] > 0, "Missing per-column launch")
            for other in (
                "sweep_columns",
                "_solve_lines",
                "_short_lines",
                "_sweep_rows",
            ):
                require(not submitted.get(other), ("Unexpected kernel", other))
        require(proc["driver_sha256"] == driver, "Different driver")
        data = result[name] = validate(root, name)
        require(
            proc["source_sha256"] == (baseline if name == "baseline" else updated),
            (name, "Unexpected solver source"),
        )
        if name == "checked":
            require(
                data["source_sha256"] == result["after"]["source_sha256"],
                "Independent replay used different source",
            )
        if (root / ("profile-" + name)).is_dir():
            data["profile"] = profile_data(root, name)
    a, b = result["baseline"], result["after"]
    result["reduction_pct"] = {
        k: 100 * (1 - b[k] / a[k]) for k in ("wall_s", "graph_cpu_s", "process_cpu_s")
    }
    result["median_probe_s"] = {
        name: median(s["wall_s"] for s in item["samples"])
        for name, item in (("pre", pre), ("post", post))
    }
    before, after = [
        steps(root / name / "steps.csv.gz")[1:] for name in ("baseline", "after")
    ]
    result["blocks"] = pinned.compare_blocks(root, "baseline", "after")
    result["transients"] = {}
    for field in ("graph_cpu_s", "seconds"):
        ratios = [
            float(b[field]) / float(a[field])
            for a, b in zip(before, after, strict=True)
        ]
        result["transients"][field] = {
            "improved": sum(x < 1 for x in ratios),
            "median_reduction_pct": 100 * (1 - median(ratios)),
        }
    if (root / "micro.json").is_file():
        micro = read(root / "micro.json")
        require(
            micro["cpu"] == pre["vcpu"] and micro["model"] == pre["model"],
            "Microbenchmark machine",
        )
        for name in ("baseline", "after"):
            require(
                micro["source_sha256"][name] == result[name]["source_sha256"],
                "Microbenchmark source",
            )
        for stage in ("sweep", "cycles", "refresh"):
            samples = [r for r in micro["samples"] if r["stage"] == stage]
            require(
                [r["name"] for r in samples]
                == ["baseline", "after", "after", "baseline"] * 4,
                ("Incorrect order", stage),
            )
            for name in ("baseline", "after"):
                rows = [r for r in samples if r["name"] == name]
                value = median(r["wall_s"] * 1.0e6 / r["calls"] for r in rows)
                require(micro["median_us"][stage][name] == value, (stage, name))
        result["micro_median_us"] = micro["median_us"]
    if (root / "rust").is_dir():
        ref = read(root / "rust/run.json")
        if (root / "build.txt").is_file():
            binary = (root / "build.txt").read_text().splitlines()[-1].split()[0]
            require(binary == ref["binary_sha256"], "Rust wheel digest mismatch")
        result["rust"] = pinned.check(root / "rust", ref["binary_sha256"])
        rust_proc = read(root / "rust/rust.time.json")
        require(
            all(rust_proc[k] == pre[k] for k in ("model", "vcpu")),
            "Reference CPU changed",
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    result = check(args.root)
    summary = args.root / "summary.json"
    if args.save:
        write(summary, result)
    else:
        require(result == read(summary), "Mismatched summary")
    print(result["reduction_pct"])
