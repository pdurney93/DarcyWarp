# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check full public CPU solves on independent models with the two pinned trees."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FREYBERG = REPO / "benchmark_results/freyberg/results/freyberg.dw"
CASES = {
    "Freyberg": (None, None), "flat": ((1, 83, 109), .43),
    "shallow": ((2, 53, 71), .34), "layered": ((5, 45, 63), .5),
    "broad": ((7, 43, 59), .92),
}


def run(root, name):
    import numpy as np

    from DARCY_WARP_PACKAGE import mf6_import
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
    from benchmark_results.hawea_cpu.run_warp_v import iterative_only
    from working_tests.benchmark_npf_packed import build
    from audit import SOURCES, require, write
    from micro import pinned, sample, sources

    (cpu,) = os.sched_getaffinity(0)
    require(Path(mf6_import.__file__).resolve().is_relative_to(root / name), "Wrong solver")
    sha = sources(root / name)
    require(sha == SOURCES[name], "Source mismatch")
    result = dict(vcpu=cpu, model=pinned.cpu_model(), source_sha256=sha, cases={},
                  freyberg_sha256=hashlib.sha256(FREYBERG.read_bytes()).hexdigest())
    solve = WarpDarcySolver3D.solve

    def record(model, **kwargs):
        head, info = solve(model, **kwargs)
        require(info["converged"] and info["independent_acceptance"]["independent_accepted"],
                "Independent acceptance")
        require(not info.get("sparse_recovery_solves", 0), "Unexpected direct solve")
        heads = np.asarray(head)
        require(heads.dtype == np.float64 and heads.ndim == 3, "Missing FP64 heads")
        steps.append(dict(
            layout=info["npf_layout"], method=info["krylov_method"],
            cached=bool(info["multigrid"].get("packed_jacobian")),
            iterations=int(info["krylov_iterations"]),
            shape=list(heads.shape), heads=hashlib.sha256(heads.tobytes()).hexdigest(),
            independent_accepted=bool(info["independent_acceptance"]["independent_accepted"]),
            sparse_recovery_solves=int(info.get("sparse_recovery_solves", 0)),
        ))
        return head, info

    def freyberg():
        with tempfile.TemporaryDirectory(dir=root) as folder:
            report = mf6_import.run_mf6_model(
                FREYBERG, Path(folder)/"flow", device="cpu", verbose=False,
                acceptance_mode="independent",
            )
            require(report["accepted_steps"] == 25, "Incomplete Freyberg history")
            flows = [r["sfr"]["net"] for r in report["steps"]]
            require(np.isfinite(flows).all(), "Invalid stream budget")
            for step, net in zip(steps, flows, strict=True):
                step["sfr_net"] = net

    def strip():
        # Sinusoidal top, spatially varying anisotropy, CHD and GHB, convertible top.
        solver, active, _, _, _, _, z = build(shape, fraction, "cpu")
        with solver:
            prev = np.full(shape, 11.5)
            for dt in (.5, 1., .25):
                head, _ = solver.solve(
                    unconfined=True, npf_cell_type=(z == 0).astype(int),
                    transient=True, dt=dt, head_prev=prev, ss=.0009, sy=.15,
                    acceptance_mode="independent",
                )
                prev[active] = head[active]

    with iterative_only(), patch.object(WarpDarcySolver3D, "solve", record):
        for label, (shape, fraction) in CASES.items():
            steps = []
            counters = sample(cpu, freyberg if not shape else strip, 1, 1)
            require(len(steps) == (25 if not shape else 3), "Incomplete public solve")
            result["cases"][label] = dict(steps=steps, counters=counters)
            print(name, label, len(steps), steps[0]["layout"], steps[0]["cached"], flush=True)
    write(root / f"models-{name}.json", result)


def simulate(root):
    for name in ("baseline", "after"):
        # The public MF6 importer loads its runtime profile relative to the package.
        profiles = root / name / "working_tests"
        if not profiles.exists():
            profiles.symlink_to(REPO / "working_tests", target_is_directory=True)
        env = dict(os.environ, DARCYWARP_CPU_BACKEND="warp", DARCYWARP_PREP="numpy",
                   DARCY_FLOAT="float64", WARP_DEVICE="cpu", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTHONPATH=os.pathsep.join(map(str, (root/name, REPO))))
        subprocess.run([sys.executable, __file__, str(root), "--tree", name], env=env, check=True)


def compare(root):
    from audit import SOURCES, require

    results = {}
    for name, sha in SOURCES.items():
        data = results[name] = json.loads((root / f"models-{name}.json").read_text())
        require(data["source_sha256"] == sha, "Source")
        require(data["freyberg_sha256"] == hashlib.sha256(FREYBERG.read_bytes()).hexdigest(),
                "Freyberg input changed")
        require(data["cases"].keys() == CASES.keys(), "Case list")
        for label, (shape, _) in CASES.items():
            rows = data["cases"][label]["steps"]
            require(len(rows) == (3 if shape else 25), label)
            for step in rows:
                require(step["independent_accepted"] and step["sparse_recovery_solves"] == 0, label)
                require(step["shape"] == list(shape) if shape else "sfr_net" in step, label)
                require(step["layout"] == "packed" and step["method"] == "FGMRES", label)
                expected = name == "after" and label in {"flat", "shallow", "layered"}
                require(step["cached"] == expected, (name, label, "unexpected cache selection"))
    for name, case in results["baseline"]["cases"].items():
        after = results["after"]["cases"][name]["steps"]
        for old, new in zip(case["steps"], after, strict=True):
            if any(old[k] != new[k] for k in old if k != "cached"):
                raise RuntimeError((name, old, new))
    print("All 37 steps match, including the 25 Freyberg stream budgets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tree", choices=("baseline", "after"))
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.tree:
        run(args.work.resolve(), args.tree)
    else:
        if not args.check:
            simulate(args.work.resolve())
        compare(args.work.resolve())
