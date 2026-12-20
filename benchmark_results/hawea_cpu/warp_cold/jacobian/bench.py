# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare fixed work on varied DIS grids and a real transient Jacobian."""
import argparse
import hashlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.solvers import npf662_packed as current
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662Workspace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vertical_lines"))
from micro import first_transient, load_baseline, pinned, require, sample, sources, write


def array(values):
    return wp.array(values, device="cpu")


def grid(shape, masked):
    """Generate unrelated faces, including asymmetric Newton slopes in all axes."""
    ids = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    rng = np.random.default_rng(539)
    active = np.ones(shape, bool)
    if masked:
        active = rng.random(shape) > .28
        active[:, :, shape[2]//2] = False
        active[1:-1, 0, :] = False
        active[0, 0, :] = active[-1, 0, :] = True
    fixed = active & (ids % 97 == 3)
    left = np.full((ids.size, 3), -1, np.int32)
    right = left.copy()
    for axis in range(3):
        lines = np.moveaxis(ids, 2-axis, 0)
        i, j = lines[:-1], lines[1:]
        both = active.ravel()[i] & active.ravel()[j]
        right[i[both], axis] = j[both]
        left[j[both], axis] = i[both]
    if masked:
        right[ids[0, 0], 2] = ids[-1, 0]
        left[ids[-1, 0], 2] = ids[0, 0]
    return SimpleNamespace(
        shape=shape, device="cpu", active_snapshot=active, fixed_snapshot=fixed,
        left=array(left), right=array(right), mode=1,
        controls=NPF662KCycleControls(coefficient_state="current", cycle_kind="v"),
        dl=array(rng.normal(size=left.shape)), dr=array(rng.normal(size=left.shape)),
        c=array(rng.random(left.shape)), c0=array(rng.random(left.shape)),
        scale=array(rng.uniform(.001, 3., ids.size)),
        previous_operator_tangent=array(rng.random(ids.size)),
        linear_operator_tangent=array(rng.random(ids.size)),
    )


def prepare(module, w, x):
    mg = module.PackedHierarchy(w, w.controls)
    count = wp.zeros(1, dtype=wp.float64, device="cpu")
    out, ref = wp.empty_like(x), wp.empty_like(x)
    before = mg.allocated_bytes()
    mg.prepare_arnoldi(w, impossible=count)
    require(mg.allocated_bytes() - before == 136*x.size, "Cache size")
    mg.arnoldi_action(w, x, out)
    NPF662Workspace.compact_matvec(w, vector=x, out=ref, rows=mg.rows, slots=mg.slots)
    require(np.isfinite(out.numpy()).all() and not count.numpy()[0], "Invalid operator")
    require(out.numpy().tobytes() == ref.numpy().tobytes(), "Uncached operator mismatch")
    digest = hashlib.sha256(out.numpy().tobytes()).hexdigest()

    def refresh():
        mg.prepare_arnoldi(w, impossible=count)

    with wp.ScopedCapture(device="cpu") as capture:
        for _ in range(4):
            mg.arnoldi_action(w, x, out)

    def apply():
        wp.capture_launch(capture.graph)

    out.fill_(float("nan"))
    apply()
    require(out.numpy().tobytes() == ref.numpy().tobytes(), "Replay mismatch")
    return {"refresh": refresh, "action": apply, "sha256": digest, "buffers": (out, mg)}


def run(work, inputs):
    (cpu,) = os.sched_getaffinity(0)
    require(Path(current.__file__).resolve().is_relative_to((work / "after").resolve()),
            "Set PYTHONPATH to the after tree")
    modules = {"baseline": load_baseline(work / "baseline"), "after": current}
    result = {
        "model": pinned.cpu_model(), "vcpu": cpu, "warp": wp.__version__,
        "source_sha256": {k: sources(work/k) for k in modules},
        "operators": {}, "samples": [],
    }
    for case, shape in (("flat", (1, 67, 97)), ("two", (2, 121, 131)),
                        ("gaps", (5, 101, 97)), ("deep", (11, 111, 135)), ("hawea", None)):
        w = first_transient(inputs) if shape is None else grid(shape, case in {"gaps", "deep"})
        free = w.active_snapshot.astype(bool) & ~w.fixed_snapshot.astype(bool)
        n = int(np.count_nonzero(free))
        w.free = array(free.ravel().astype(np.int32))
        w.mode = array(np.array([w.mode], np.int32))
        w.rhs = array(np.ones(free.size))
        w.jv_counter = array(np.zeros(1, np.int64))
        x = array(np.random.default_rng(391).normal(size=n))
        solvers = {k: prepare(v, w, x) for k, v in modules.items()}
        hashes = {k: v["sha256"] for k, v in solvers.items()}
        require(len(set(hashes.values())) == 1, (case, "mismatch"))
        result["operators"][case] = dict(shape=list(map(int, w.shape)), rows=n, sha256=hashes)
        for stage, batch in (("refresh", 1), ("action", 4)):
            for repeat in range(8):
                for name in list(modules)[::1 if repeat % 2 == 0 else -1]:
                    timing = sample(cpu, solvers[name][stage], max(8, 2400000//n), batch)
                    result["samples"].append(dict(case=case, stage=stage, name=name,
                                                  repeat=repeat, **timing))
        for solver in solvers.values():
            solver["buffers"][1].close()
        print(case, n, hashes["after"], flush=True)
    write(work / "results/jacobian.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("inputs", type=Path)
    args = parser.parse_args()
    run(args.work.resolve(), args.inputs.resolve())
