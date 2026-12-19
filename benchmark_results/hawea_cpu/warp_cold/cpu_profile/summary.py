# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check Hāwea CPU evidence without importing either solver or rerunning it."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WARP = HERE.parent / "results"
RUST = HERE.parents[2] / "rust_cpu/hawea/defaults/dev_defaults_cold_0"
sys.path.insert(0, str(HERE.parent))
import archive


def read(path):
    return json.loads(path.read_text())


def saved_outputs(steps):
    # Compare against the independent copy of all FP64 fields in the existing archive.
    heads, flows = hashlib.sha256(), hashlib.sha256()
    for chunk in read(WARP / "states/index.json")["chunks"]:
        _, values = next(archive._decode(WARP, chunk, ["after"]))
        heads.update(values[:steps, : archive.NHEAD].tobytes())
        flows.update(values[:steps, archive.NHEAD :].tobytes())
        steps -= min(steps, len(values))
        if not steps:
            return heads.hexdigest(), flows.hexdigest()
    raise ValueError("Incomplete saved archive")


def check(root, name, trajectory):
    directory = root / name
    prof = read(directory / "profile.json")
    cpu = prof["process_cpu_s"]
    n = prof["samples"]
    warp = name != "rust20"
    assert prof["backend"] == ("warp" if warp else "rust")
    assert prof["initial_head"] == "model.initial" and prof["profiled_steps"] == 140
    assert prof["matched_saved_iterations_and_imbalance"] == 141
    assert prof["model_sha256"] == read(WARP / "result.json")["model_sha256"]
    assert math.isclose(sum(prof["exclusive_cpu_s"].values()), cpu)
    assert prof["calls"]["solve"] == 140
    with (directory / "samples.csv").open() as stream:
        samples = list(csv.DictReader(stream))

    def count(**match):
        return sum(
            int(s["samples"])
            for s in samples
            if all(s[k] == v for k, v in match.items())
        )

    assert count() == n
    with gzip.open(WARP / "after.csv.gz" if warp else RUST / "steps.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))[1:141]
    for metric in ("newton", "fgmres"):
        assert sum(int(r[metric]) for r in rows) == prof[metric]
    print(
        f"{name:10}  {cpu:.3f} CPU s   {prof['wall_s']:.3f} wall s   {n} samples"
        f"   {prof['newton']} Newton   {prof['fgmres']} FGMRES"
    )
    if warp:
        assert prof["calls"]["graph"] == prof["calls"]["linear"] == prof["newton"]
        assert (
            prof["heads_sha256_including_steady"],
            prof["flow_sha256_including_steady"],
        ) == trajectory
        grouped = name == "vector20"
        assert prof.get("grouped_projection", False) == grouped
        assert count(symbol="project_and_dot" if grouped else "grouped_cpu") == 0
        parts = {
            "DarcyWarp kernels": count(module="warp-kernel"),
            "CPython executable": sum(
                int(s["samples"]) for s in samples if s["symbol"].startswith("python3.")
            ),
            "projection": count(symbol="grouped_cpu" if grouped else "project_and_dot"),
            "vertical sweep": count(symbol="_solve_lines"),
            "packed action": count(symbol="_packed_action"),
        }
        print(
            f"  graph replay {prof['exclusive_cpu_s']['graph']:.3f} CPU s"
            f"    kernels in graph {count(phase='graph', module='warp-kernel')}/{count(phase='graph')}"
        )
    else:
        assert prof["forbidden_calls"] == 0 and prof["engine_calls"] == 141
        assert prof["binary_sha256"] == read(root / "codegen.json")["rust"]["sha256"]
        parts = {
            "native library": count(module="rust-binary"),
            "projection": count(symbol="dw_core::linear::project::{closure#0}"),
            "vertical sweep": count(symbol="<dw_core::linear::Lines>::sweep"),
        }
        print(f"  archived release binary matched = {prof['same_binary']}")
    for label, total in parts.items():
        print(
            f"  {label:22} {total:5}   {total / n:6.2%}   ~{cpu * total / n:.3f} CPU s"
        )
    return cpu


def matched_steps():
    with (
        gzip.open(WARP / "after.csv.gz", "rt") as f,
        gzip.open(RUST / "steps.csv.gz", "rt") as g,
    ):
        pairs = list(zip(csv.DictReader(f), csv.DictReader(g), strict=True))
    assert len(pairs) == 1807
    for w, r in pairs:
        assert (w["period"], w["step"]) == (r["period"], r["step"])
    matches = [
        (w, r)
        for w, r in pairs[1:]
        if w["newton"] == r["newton"] and w["fgmres"] == r["fgmres"]
    ]
    warp = sum(float(w["seconds"]) for w, _ in matches)
    rust = sum(float(r["seconds"]) for _, r in matches)
    print(
        f"{len(matches)} transient steps with equal Newton and FGMRES counts    "
        f"{warp:.4f} s / {rust:.4f} s = {warp / rust:.3f}x"
    )


def run(root):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for verification")
    warp = read(WARP / "result.json")["runs"]["after"]
    rust = read(RUST / "result.json")
    times = warp["solver"]["elapsed_s"] / rust["solver"]["workflow_s"]
    work = warp["totals"]["fgmres"] / rust["diagnostics"]["fgmres"]
    print(
        f"Archived 1807 steps, Warp / Rust    driver {times:.3f}x   "
        f"FGMRES count {work:.3f}x   driver per iteration {times / work:.3f}x"
    )
    matched_steps()
    trajectory = saved_outputs(141)
    base = check(root, "warp20", trajectory)
    native = check(root, "rust20", trajectory)
    grouped = check(root, "vector20", trajectory)
    repeat = check(root, "repeat20", trajectory)
    print(f"Profiled 140 steps, Warp / Rust    CPU {base / native:.3f}x")
    print(
        f"Grouped CPU time reduction vs each Warp run   {1 - grouped / base:.2%}   {1 - grouped / repeat:.2%}"
    )
    micro = read(root / "micro.json")
    assert micro["bitwise_equal"] and micro["rows"] == archive.NHEAD
    for name, measurements in micro["us_per_projection"].items():
        assert len(measurements) == micro["rounds"]
        assert statistics.median(measurements) == micro["median_us"][name]
        print(f"  {name:22} {statistics.median(measurements):7.3f} us")
    print(
        "All three Warp profiles match the archived 141 states bit for bit (heads and signed exchanges)."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", nargs="?", default=HERE / "results", type=Path)
    run(cli.parse_args().results)
