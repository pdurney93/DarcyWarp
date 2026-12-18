# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare identical FP64 dev solves using the stored unconfined MF6 cases."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from DARCY_WARP_PACKAGE import create_solver, rust_cpu
from DARCY_WARP_PACKAGE.unconfined_truth_io import (
    build_solve_kwargs,
    load_truth_artifact,
)


def fixture(size):
    folder = Path(__file__).resolve().parents[1] / "tests/fixtures/unconfined_2d"
    return load_truth_artifact(folder / f"truth_{size}x{size}.npz.lzma")


def solve(case, threads):
    settings = case["constructor_settings"]
    with create_solver(
        dim=2,
        nx=int(settings["nx"]),
        ny=int(settings["ny"]),
        dx=float(settings["dx"]),
        device="cpu",
        backend="rust-dev",
        threads=threads,
        solver=str(settings.get("solver_type", "kcycle")),
        diag_preconditioner_backend=str(
            settings.get("diag_preconditioner_backend", "auto")
        ),
    ) as model:
        model.build_from_fields(
            T_field=case["initial_transmissivity"],
            R_field=case["rhs_recharge"],
            active=case["active"],
            bc_mask=case["bc_mask"],
            bc_values=case["bc_values"],
        )
        options = build_solve_kwargs(case)
        with rust_cpu(threads=threads) as work:
            start = perf_counter()
            head, info = model.solve(**options)
            seconds = perf_counter() - start
        if not info["converged"] or head.dtype != np.float64:
            raise RuntimeError(
                "Expected a converged FP64 solve. Set DARCY_FLOAT=float64."
            )
        active = case["active"] != 0
        error = np.max(np.abs(head[active] - case["heads"][active]))
        if not error <= 1e-3:
            raise AssertionError(f"Maximum active head error {error} m exceeds 0.001 m")
        return head.tobytes(), info["outer_iterations"], seconds, error, work.parallel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--threads", nargs="+", type=int, default=[4])
    args = parser.parse_args()
    case = fixture(args.size)
    warmup = fixture(100)
    for n in [1, *args.threads]:
        solve(warmup, n)
    baseline, iterations, elapsed, error, _ = solve(case, 1)
    print(
        f"{args.size} x {args.size}, 1 worker, {elapsed:.3f} s, {iterations} iterations, "
        f"maximum MF6 error {error:.8g} m",
        flush=True,
    )
    for n in args.threads:
        actual, count, seconds, error, counters = solve(case, n)
        if actual != baseline or count != iterations:
            raise AssertionError(f"{n} workers changed heads or iteration count")
        if n > 1 and not counters["lanes"]:
            raise AssertionError("Grid too small to exercise multiple workers")
        print(
            f"{n} workers, {seconds:.3f} s, {elapsed / seconds:.2f}x, "
            f"bitwise identical heads, {count} iterations, {counters}",
            flush=True,
        )


if __name__ == "__main__":
    main()
