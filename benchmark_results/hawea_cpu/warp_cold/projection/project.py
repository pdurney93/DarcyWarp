# SPDX-License-Identifier: AGPL-3.0-or-later
"""Alternate captured projections on deterministic Hāwea-sized FP64 vectors."""
import argparse
import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE.solvers import npf662_fgmres as current

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vertical_lines"))
from micro import pinned, require, sample, sources, write

N, WIDTH = 32436, 16


def load_baseline(work):
    spec = importlib.util.spec_from_file_location(
        "DARCY_WARP_PACKAGE.solvers.projection_baseline",
        work / "baseline/DARCY_WARP_PACKAGE/solvers/npf662_fgmres.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def prepare(module, vectors, inputs, selective):
    owner = SimpleNamespace(
        device="cpu", shape=(1, 1, N), n=N, active_snapshot=np.ones(N, bool),
        fixed_snapshot=np.zeros(N, bool), free=wp.ones(N, dtype=wp.int32, device="cpu"),
        delta=wp.zeros(N, device="cpu", dtype=wp.float64),
    )
    solver = module.RestartedFGMRES3D(workspace=owner, restart=WIDTH, packed_forward=True)
    solver._set_layout(compact=True)
    solver._prepare_state(max_iterations=WIDTH)
    solver.state.report.zero_()
    require(solver.grouped, "Expected compact Warp CPU")
    striped = module is current
    order = np.arange(N)
    if striped:
        require(solver.w8 is not None, "Expected eight-lane view")
        count = N // 2048 * 2048
        order[:count] = order[:count].reshape(-1, 8, 256).transpose(0, 2, 1).ravel()
    for j, basis in enumerate(vectors):
        solver.V[j].assign(np.ascontiguousarray(basis[order]))

    def capture(trace):
        with wp.ScopedCapture(device="cpu") as graph:
            for j in range(WIDTH):
                # Both versions pay for a single copy of the compact input.
                wp.copy(solver.r if striped else solver.w, inputs[j])
                solver._enqueue_orthogonalize(
                    column=j, selective=selective, **({"striped": True} if striped else {})
                )
                if trace:
                    wp.copy(work[j], solver.w)
                    wp.copy(coeff[j], solver.column_state)
        return graph.graph

    work = wp.empty_like(inputs)
    coeff = wp.empty((WIDTH, WIDTH+2), dtype=wp.float64, device="cpu")
    wp.capture_launch(capture(True))
    skipped = int(solver.state.report.numpy()[-1])
    require(skipped == (9 if selective else 0), ("second pass count", skipped))
    digest = hashlib.sha256(work.numpy()[:, np.argsort(order)].tobytes())
    for j, row in enumerate(coeff.numpy()):
        digest.update(row[:j+2].tobytes())
    graph = capture(False)
    wp.capture_launch(graph)

    def replay():
        # Keep the workspace alive for all replays.
        wp.capture_launch(graph)
        return solver

    return replay, digest.hexdigest()


def run(work):
    (cpu,) = os.sched_getaffinity(0)
    require(Path(current.__file__).resolve().is_relative_to((work / "after").resolve()),
            "Set PYTHONPATH to the after tree")
    modules = {"baseline": load_baseline(work), "after": current}
    rng = np.random.default_rng(17311)
    basis = np.linalg.qr(rng.normal(size=(N, WIDTH)))[0].T.copy()
    raw = rng.normal(size=(WIDTH, N))
    result = {
        "model": pinned.cpu_model(), "vcpu": cpu, "warp": wp.__version__,
        "source_sha256": {k: sources(work/k) for k in modules},
        "rows": N, "columns": WIDTH, "sha256": {}, "samples": [],
    }
    for stage in ("two_pass", "selective"):
        if stage == "selective":
            for j in (3, 5, 8, 11, 13):
                raw[j] += 7*np.sqrt(N)*basis[0]
        inputs = wp.array(raw, device="cpu")
        cases = {k: prepare(v, basis, inputs, stage == "selective") for k, v in modules.items()}
        digests = {k: v[1] for k, v in cases.items()}
        require(len(set(digests.values())) == 1, (stage, "projection mismatch"))
        result["sha256"][stage] = digests
        for repeat in range(8):
            for name in (list(modules) if repeat % 2 == 0 else list(reversed(modules))):
                timing = sample(cpu, cases[name][0], 64, 1)
                result["samples"].append({"name": name, "stage": stage, "repeat": repeat, **timing})
    write(work / "results/projection.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    run(parser.parse_args().work.resolve())
