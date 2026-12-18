# SPDX-License-Identifier: AGPL-3.0-only
"""Refit the 32 fresh Freyberg draws using the public rank-160 start.

Run in a fresh directory containing model/ and frey.dw. Timing includes
worker startup and eight L-BFGS-B updates, excluding the archived MAP/sketch.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np


def batch(args):
    from freyberg.adjoint import Inverse
    from freyberg.rml import fit, inputs

    indices, backend, threads = args
    inv = Inverse(backend=backend, threads=threads)
    posterior = inputs(10)
    for i in indices:
        fit(inv, 10, i, limit=8, posterior=posterior)


def run(workers, threads, backend):
    from freyberg.sketch import ROOT

    indices = list(range(12, 44))
    outputs = [Path(f"fit_10_{i}.npz") for i in indices]
    if any(p.exists() for p in outputs):
        raise FileExistsError(
            "Use a clean working directory to avoid counting cached fits"
        )
    if min(threads, workers) < 1 or workers > 32:
        raise ValueError("invalid thread or worker count")
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        list(
            pool.map(
                batch, [(indices[i::workers], backend, threads) for i in range(workers)]
            )
        )
    elapsed = perf_counter() - start
    draws = []
    counters = []
    for path in outputs:
        with np.load(path) as result:
            assert len(result["cost"]) == 9 and result["cost"][-1] < result["cost"][0]
            draws.append(result["z"][-1])
            counters.append(
                {
                    "evaluations": int(result["evals"][-1]),
                    "cpu_seconds": float(result["cpu"][-1]),
                    "initial": float(result["cost"][0]),
                    "final": float(result["cost"][-1]),
                }
            )
    with np.load(ROOT / "workflow" / "fits.npz") as f:
        ref = f["RML_10"]
    errors = np.linalg.norm(np.asarray(draws) - ref, axis=1) / np.linalg.norm(
        ref, axis=1
    )
    print(
        json.dumps(
            {
                "backend": backend,
                "workers": workers,
                "threads": threads,
                "seconds": elapsed,
                "fit_details": counters,
                "completed_fits_per_hour": len(draws) * 3600 / elapsed,
                "relative_parameter_errors": errors.tolist(),
            },
            indent=2,
        )
    )
    assert np.max(errors) < 1.0e-3


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--backend", choices=("warp", "rust"), default="rust")
    run(**vars(p.parse_args()))
