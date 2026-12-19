# SPDX-License-Identifier: AGPL-3.0-only
"""Paired, fixed-target Freyberg MAP fit including the line search and reverse.

Run in a public Freyberg working directory prepared for validate_rust_freyberg.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, process_time

import numpy as np
from freyberg.adjoint import Inverse
from freyberg.design import MONTHS, Design
from scipy.optimize import minimize


def run(backend, threads, threshold):
    inv = Inverse(backend=backend, threads=threads)
    d = inv.d
    prior = d.prior[0]
    idx = d.select(10)
    target = (idx, (inv.ref[MONTHS] + d.noise[0])[:, idx])
    # Use the same warmed objective at both starts. Freeze the stop criterion
    # from the reference before evaluating Rust. Include every trial in timing.
    initial = inv.solve(prior, target)[0]
    if threshold is None:
        threshold = 0.20 * initial
    losses = []
    accepted = []

    def objective(z):
        f, g = inv.solve(z, target)
        delta = z - prior
        losses.append(float(f + 0.5 * (delta @ delta)))
        return losses[-1] / target[1].size, (g + delta) / target[1].size

    def callback(intermediate_result):
        value = intermediate_result.fun * target[1].size
        accepted.append(float(value))
        if value <= threshold:
            raise StopIteration

    start = perf_counter()
    cpu = process_time()
    optimum = minimize(
        objective,
        prior,
        method="L-BFGS-B",
        jac=True,
        bounds=[(-6.0, 6.0)] * prior.size,
        options={"maxiter": 30, "gtol": 1.0e-7, "ftol": 1.0e-10},
        callback=callback,
    )
    seconds = perf_counter() - start
    stats = {
        "backend": backend,
        "threads": threads,
        "seconds": seconds,
        "cpu_seconds": process_time() - cpu,
        "target": threshold,
        "initial": initial,
        "objective": optimum.fun * target[1].size,
        "gradient_inf": float(np.max(abs(optimum.jac))),
        "iterations": optimum.nit,
        "calls": optimum.nfev,
        "losses": losses,
        "accepted": accepted,
    }
    print(
        backend,
        seconds,
        optimum.nit,
        optimum.nfev,
        stats["objective"],
        threshold,
        flush=True,
    )
    assert stats["objective"] <= threshold and len(losses) == optimum.nfev
    return stats, optimum.x


def compare(output, threads=1):
    warp, a = run("warp", 1, None)
    rust, b = run("rust", threads, warp["target"])
    relative = float(np.linalg.norm(a - b) / np.linalg.norm(a))
    assert relative < 1.0e-5
    d = Design("model")
    with TemporaryDirectory(dir=".") as folder:
        import shutil

        d.folder = Path(folder)
        shutil.copytree("model", d.folder, dirs_exist_ok=True)
        x = d.forward(a)
        y = d.forward(b)
    result = {
        "warp": warp,
        "rust": rust,
        "speedup": warp["seconds"] / rust["seconds"],
        "relative_parameters": relative,
        "forecast_rms_difference_m": float(np.sqrt(np.mean((x[7:] - y[7:]) ** 2))),
        "forecast_max_difference_m": float(abs(x[7:] - y[7:]).max()),
    }
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--threads", type=int, default=1)
    compare(**vars(parser.parse_args()))
