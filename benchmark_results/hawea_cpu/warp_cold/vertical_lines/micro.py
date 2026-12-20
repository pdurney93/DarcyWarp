# SPDX-License-Identifier: AGPL-3.0-or-later
"""Alternate fixed work on one real transient Hāwea operator, outside the timed runs."""

import argparse
import hashlib
import importlib.util
import os
import sys
import tempfile
import time
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import warp as wp

from benchmark_results.hawea_cpu.run_warp_v import run
from DARCY_WARP_PACKAGE.solvers import npf662_packed as current

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "arnoldi"))
from measure import sources
from verify_results import pinned, require, write


def load_baseline(root):
    # The packed solver is the only pre-existing solver module changed.
    file = root / "DARCY_WARP_PACKAGE/solvers/npf662_packed.py"
    spec = importlib.util.spec_from_file_location(
        "DARCY_WARP_PACKAGE.solvers.column_baseline", file
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def first_transient(inputs):
    # Capture physical coefficients once. Never use a saved head as a seed.
    original = current.PackedHierarchy.refresh_current_operator
    snapshot = SimpleNamespace(device="cpu", transient=True)

    class SnapshotReady(Exception):
        pass

    def capture(self, *, workspace, mode):
        original(self, workspace=workspace, mode=mode)
        if self.transient_lines:
            snapshot.mode = mode
            snapshot.controls = self.controls
            for name in ("shape", "confined", "active_snapshot", "fixed_snapshot"):
                setattr(snapshot, name, getattr(workspace, name))
            for name in (
                "c0",
                "c",
                "left",
                "right",
                "dl",
                "dr",
                "scale",
                "linear_operator_tangent",
                "previous_operator_tangent",
            ):
                setattr(snapshot, name, wp.clone(getattr(workspace, name)))
            raise SnapshotReady

    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(current.PackedHierarchy, "refresh_current_operator", capture),
    ):
        try:
            run(inputs, Path(tmp) / "capture", "auto", 1, False)
        except SnapshotReady:
            return snapshot
    raise RuntimeError("No transient operator")


def prepare(module, snapshot):
    mg = module.PackedHierarchy(snapshot, snapshot.controls, short_lines=True)
    fine = mg.levels[0]
    require(
        fine.n == 32436 and fine.red_factors is not None, "Expected cached Hāwea grid"
    )
    rng = np.random.default_rng(8359)
    rhs = wp.array(rng.normal(size=fine.n), device="cpu")
    initial = rng.normal(size=fine.n)
    compact = getattr(fine, "column_x", None)
    x = fine.x if compact is None else compact
    src = wp.array(rng.normal(size=(5, fine.n)), device="cpu")
    dest, vector = wp.empty_like(src), wp.empty_like(src)
    norm = wp.array(np.array([3.7]), device="cpu")

    def refresh():
        mg.refresh_current_operator(workspace=snapshot, mode=snapshot.mode)
        require(mg.invalid_count == 0, "Invalid operator")

    refresh()
    require(mg.factor_graph is not None, "Missing refresh graph")
    fine.b.assign(rhs)
    if compact is None:
        x.assign(initial)
    else:
        x.assign(np.ascontiguousarray(initial.reshape(3, -1).T))

    def sweep():
        # No two black rows in the same layer depend on each other.
        mg._smooth(fine, fine.black, x)

    def cycles():
        for i in range(5):
            mg.enqueue_normalized(
                src=src[i],
                norm=norm,
                index=0,
                vector=vector[i],
                out=dest[i],
                diagonal=snapshot.scale,
            )

    def record(call):
        call()
        with wp.ScopedCapture(device="cpu") as cap:
            call()
        return lambda: wp.capture_launch(cap.graph)

    black = record(sweep)
    black()
    correction = x.numpy() if compact is None else x.numpy().T
    sweep_hash = hashlib.sha256(correction.tobytes()).hexdigest()
    graph = record(cycles)
    dest.fill_(float("nan"))
    graph()
    require(np.isfinite(dest.numpy()).all(), "Nonfinite correction")
    return {
        "sweep": black,
        "cycles": graph,
        "refresh": refresh,
        "arrays": (rhs, src, dest, vector, norm),
        "state": {
            "black_sha256": sweep_hash,
            "cycles_sha256": hashlib.sha256(dest.numpy().tobytes()).hexdigest(),
            "factors_sha256": hashlib.sha256(
                b"".join(
                    a.numpy().tobytes()
                    for lev in mg.levels
                    for a in (lev.inv, lev.below)
                )
            ).hexdigest(),
        },
        "hierarchy_bytes": mg.allocated_bytes(),
    }


def sample(cpu, call, count, per_launch):
    start = pinned.counters(cpu)
    wait = int(Path("/proc/self/schedstat").read_text().split()[1])
    then = time.monotonic_ns()
    for _ in range(count):
        call()
    elapsed = (time.monotonic_ns() - then) * 1e-9
    queued = int(Path("/proc/self/schedstat").read_text().split()[1]) - wait
    end = pinned.counters(cpu)
    return {
        "calls": count * per_launch,
        "wall_s": elapsed,
        "us": elapsed * 1e6 / (count * per_launch),
        "steal_s": (end[7] - start[7]) / os.sysconf("SC_CLK_TCK"),
        "runqueue_wait_ns": queued,
    }


def compare(work, inputs):
    (cpu,) = os.sched_getaffinity(0)
    names = ["baseline", "after"]
    snapshot = first_transient(inputs)
    cases = dict(
        zip(
            names,
            [
                prepare(load_baseline(work / "baseline"), snapshot),
                prepare(current, snapshot),
            ],
            strict=True,
        )
    )
    require(
        cases["baseline"]["state"] == cases["after"]["state"], "Kernel result mismatch"
    )
    results = {
        "cpu": cpu,
        "model": pinned.cpu_model(),
        "warp": wp.__version__,
        "state": cases["after"]["state"],
        "hierarchy_bytes": {k: cases[k]["hierarchy_bytes"] for k in names},
        "source_sha256": {k: sources(work / k) for k in names},
        "samples": [],
        "median_us": {},
    }
    for stage, count, size in (
        ("sweep", 2000, 1),
        ("cycles", 100, 5),
        ("refresh", 100, 1),
    ):
        for repeat in range(8):
            for name in names if repeat % 2 == 0 else names[::-1]:
                data = sample(cpu, cases[name][stage], count, size)
                results["samples"].append(
                    dict(name=name, stage=stage, repeat=repeat, **data)
                )
        results["median_us"][stage] = {
            k: median(
                r["us"]
                for r in results["samples"]
                if r["stage"] == stage and r["name"] == k
            )
            for k in names
        }
    print(results["median_us"])
    write(work / "results/micro.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("inputs", type=Path)
    args = cli.parse_args()
    require(
        Path(current.__file__)
        .resolve()
        .is_relative_to((args.work / "after").resolve()),
        "Set PYTHONPATH to the after tree",
    )
    compare(args.work, args.inputs)
