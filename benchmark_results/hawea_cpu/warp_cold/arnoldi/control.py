# SPDX-License-Identifier: AGPL-3.0-or-later
"""Record the same-runner Rust reference and verify a reverse-order timing control."""

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from check import HERE, archive, diagnostics, paired_periods, read, require

sys.path.insert(0, str(HERE.parent / "column_sweeps"))
import pinned


def capture(work, wheel, inputs):
    root = work / "results"
    for name in ("after", "before"):
        stats = diagnostics(root, name)
        print(name, stats, flush=True)
        archive._write(
            root / name / "hashes.json", pinned.hash_warp(work / "raw" / name)
        )
    # Use the same single-worker public defaults and wheel guard as in the
    # existing Hāwea comparison. Only the Warp source changed in this study.
    for key in ("DARCYWARP_CPU_BACKEND", "DARCYWARP_CPU_THREADS", "DARCYWARP_PREP"):
        os.environ.pop(key, None)
    args = SimpleNamespace(
        wheel=wheel,
        sources=work / "sources",
        inputs=inputs,
        results=root,
        pair=False,
        cpu=read(root / "pre.json")["vcpu"],
    )
    pinned.run(args, "rust")


def check_control(root, primary):
    host = read(root / "pre.json")
    data = {}
    for name in ("after", "before"):
        data[name] = diagnostics(root, name)
        verify = read(root / name / "process.json")
        for field in ("source_sha256", "driver_sha256"):
            require(
                verify[field] == read(primary / name / "process.json")[field],
                (name, field),
            )
        data[name]["exact_trajectory_match"] = (
            read(root / name / "hashes.json")
            == read(primary / name / "trajectory.json")["sha256"]
        )
    rust = root / "rust"
    binary = read(rust / "run.json")["binary_sha256"]
    if (root / "build.txt").is_file():
        require(
            (root / "build.txt").read_text().splitlines()[-1].split()[0] == binary,
            "Rust build hash",
        )
    data["rust"] = pinned.check(rust, binary)
    for file in [
        root / "post.json",
        rust / "rust.time.json",
        root / "after/process.json",
        root / "before/process.json",
    ]:
        require(all(read(file)[k] == host[k] for k in ("model", "vcpu")), file)
    data["steps"] = paired_periods(root, by_step=True)
    data["periods"] = paired_periods(root)
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path)
    cli.add_argument("--wheel", type=Path)
    cli.add_argument("--inputs", type=Path)
    cli.add_argument("--control", type=Path, default=HERE / "control")
    cli.add_argument("--primary", type=Path, default=HERE / "results")
    args = cli.parse_args()
    if args.work:
        capture(args.work, args.wheel, args.inputs)
    else:
        result = check_control(args.control, args.primary)
        if (args.control / "summary.json").is_file():
            require(
                read(args.control / "summary.json") == result,
                "Control summary mismatch",
            )
        print(result)
