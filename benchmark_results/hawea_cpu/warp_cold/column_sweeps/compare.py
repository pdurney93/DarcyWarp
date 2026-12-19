# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify the paired Hāwea runs and their CPU profiles without replaying a solver."""

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "packed_cpu"))
import verify

RUST = HERE.parents[2] / "rust_cpu/hawea/defaults/dev_defaults_cold_0"
read, require, steps = verify.read, verify.require, verify.steps


def save_rust(raw, dest):
    dest.mkdir()
    for name in (
        "rust.time.json",
        "rust/run.json",
        "rust20/profile.json",
        "rust20/samples.csv",
    ):
        shutil.copyfile(raw / name, dest / Path(name).name)
    for name in ("rust.log", "rust/steps.csv"):
        data = (raw / name).read_bytes()
        (dest / (Path(name).name + ".gz")).write_bytes(gzip.compress(data, mtime=0))


def binary_digest(wheel):
    if wheel is None:
        return read(RUST / "result.json")["solver"]["binary_sha256"]
    (library,) = (wheel / "darcywarp_rust").glob("*.so")
    return hashlib.sha256(library.read_bytes()).hexdigest()


def check_rust(dest, binary_sha256):
    run, process = read(dest / "run.json"), read(dest / "rust.time.json")
    reference = read(RUST / "result.json")["solver"]
    require(run["binary_sha256"] == binary_sha256, "Rust binary changed")
    for key in ("controls", "all_heads", "all_reaches"):
        require(run[key] == reference[key], ("Rust", key))
    require(
        process["exit_code"] == 0
        and run["accepted"]
        and run["mapped_from_wheel"]
        and run["profile"] == "defaults"
        and run["start"] == "cold"
        and not run["overrides"]
        and run["workers"] == 1
        and run["workers_requested"] is None
        and run["completed_steps"] == run["engine_calls"] == 1807
        and run["forbidden_calls"] == 0,
        "Invalid Rust execution",
    )
    rows = steps(dest / "steps.csv.gz")
    require(len(rows) == 1807, "Incomplete Rust trajectory")
    for i, (a, b) in enumerate(zip(rows, steps(RUST / "steps.csv.gz"), strict=True)):
        require(a.keys() == b.keys(), ("Rust columns", i))
        for k in b.keys() - {"native_s", "seconds"}:
            require(a[k] == b[k], ("Rust", i, k, a[k], b[k]))
    return run["workflow_s"]


def profile(path, engine, *, binary_sha256=None):
    data = read(path / "profile.json")
    with (path / "samples.csv").open() as f:
        samples = list(csv.DictReader(f))
    require(
        data["backend"] == engine
        and data["profiled_steps"] == 140
        and data["matched_saved_iterations_and_imbalance"] == 141
        and data["initial_head"] == "model.initial"
        and data["model_sha256"]
        == read(verify.archive.RESULTS / "result.json")["model_sha256"]
        and data["samples"] == sum(int(row["samples"]) for row in samples),
        ("Invalid profile", path),
    )
    if engine == "rust":
        require(
            data["binary_sha256"]
            == (binary_sha256 or read(path / "run.json")["binary_sha256"])
            and data["forbidden_calls"] == 0
            and data["engine_calls"] == 141,
            "Wrong Rust profile",
        )
    return data


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--record", type=Path, help="Directory containing completed fresh runs"
    )
    cli.add_argument("--inputs", type=Path)
    cli.add_argument(
        "--wheel", type=Path, help="Directory of an independently rebuilt release"
    )
    cli.add_argument("--results", type=Path, default=HERE / "results")
    args = cli.parse_args()
    raw, dest = args.record, args.results
    if raw:
        if not args.inputs:
            cli.error("--record needs --inputs")
        dest.mkdir()
        for stage in ("before", "after"):
            verify.capture(raw / stage, args.inputs, dest / stage)
        save_rust(raw, dest / "rust")

    # Raw generation checks every byte of both fresh trajectories against
    # the archived independent replay. Offline checks use its lossless data.
    for stage in ("before", "after"):
        verify.verify(
            dest / stage,
            raw / stage / "after" if raw else None,
            previous=dest / "before" if stage == "after" else None,
        )
    before, after = [
        read(dest / stage / "result.json") for stage in ("before", "after")
    ]
    require(
        "_sweep_rows_estimated_cpu_s" in before
        and "_short_lines_estimated_cpu_s" in after,
        "Wrong column implementations",
    )
    require(before["sha256"] == after["sha256"], "Trajectory mismatch")
    rust_s = check_rust(dest / "rust", binary_digest(args.wheel))
    profiles = {
        k: profile(dest / k, "rust" if k == "rust" else "warp")
        for k in ("before", "after", "rust")
    }
    for key in (
        "heads_sha256_including_steady",
        "flow_sha256_including_steady",
        "newton",
        "fgmres",
    ):
        require(profiles["before"][key] == profiles["after"][key], key)
    comparison = {
        "before_s": before["elapsed_s"],
        "after_s": after["elapsed_s"],
        "rust_s": rust_s,
        "fraction_saved": after["time_reduction"],
        "speedup": before["elapsed_s"] / after["elapsed_s"],
        "before_over_rust": before["elapsed_s"] / rust_s,
        "after_over_rust": after["elapsed_s"] / rust_s,
        "profile_cpu_s": {k: v["process_cpu_s"] for k, v in profiles.items()},
    }
    path = dest / "comparison.json"
    if raw:
        path.write_text(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
    else:
        require(read(path) == comparison, "Summary mismatch")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
