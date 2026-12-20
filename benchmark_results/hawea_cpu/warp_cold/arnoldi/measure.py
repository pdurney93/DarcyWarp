# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run one pinned Hāwea process, with no saved heads or models as a seed."""

import argparse
import gzip
import hashlib
import os
import platform
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "column_sweeps"))
from pinned import DRIVER, measure, require, verify, write

PROFILE = HERE.parent / "cpu_profile/profile_cpu.py"


def sources(root):
    """Fingerprint the actual Python implementations in each import path."""
    digest = hashlib.sha256()
    for path in sorted((root / "DARCY_WARP_PACKAGE").rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode() + b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run(args):
    root = args.source.resolve()
    name = args.name
    out = args.output.resolve()
    inputs = args.inputs.resolve()
    require(
        verify.archive._hash(inputs / "model.dw")
        == verify.read(verify.archive.RESULTS / "result.json")["model_sha256"],
        "model.dw",
    )
    dest = out / ("profile-" + name if args.library else name)
    env = dict(
        os.environ,
        PYTHONPATH=str(root),
        DARCY_FLOAT="float64",
        DARCYWARP_CPU_BACKEND="warp",
        DARCYWARP_PREP="numpy",
        WARP_DEVICE="cpu",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        DARCYWARP_TEST_CPU_ONLY="1",
    )
    env.pop("PYTHONOPTIMIZE", None)
    fingerprint = sources(root)
    dest.mkdir(parents=True, exist_ok=False)
    if args.library:
        require(name != "checked", "Profile the production path")
        command = [
            PROFILE,
            "warp",
            "--inputs",
            inputs,
            "--library",
            args.library.resolve(),
            "--out",
            dest / "profile",
            "--periods",
            "20",
            "--reference-steps",
            out / name / "steps.csv.gz",
        ]
    else:
        raw = args.raw.resolve() / name
        command = [
            DRIVER,
            "--inputs",
            inputs,
            "--out",
            raw,
            "--all-steps",
            "--graph-timing",
        ]
        if name == "checked":
            command.append("--independent")
    process = measure([sys.executable, "-u", *command], dest, args.cpu, env)
    require(process["max_threads_verified"] == 1, "Expected a single thread")
    require(sources(root) == fingerprint, "Source changed during measurement")
    process.update(
        python=platform.python_version(),
        source_sha256=fingerprint,
        driver_sha256=verify.archive._hash(command[0]),
    )
    write(dest / "process.json", process)
    if not args.library:
        shutil.copyfile(raw / "warp.json", dest / "warp.json")
        (dest / "steps.csv.gz").write_bytes(
            gzip.compress((raw / "steps.csv").read_bytes(), mtime=0)
        )
        print(name, verify.read(raw / "warp.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=["before", "after", "checked"])
    for option in ("inputs", "output", "source", "raw"):
        cli.add_argument("--" + option, type=Path, required=True)
    cli.add_argument("--cpu", type=int, required=True)
    cli.add_argument("--library", type=Path, help="Collect a separate sample profile")
    run(cli.parse_args())
