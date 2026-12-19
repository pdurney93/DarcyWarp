# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare identical FP64 dev solves using the stored unconfined MF6 cases."""

import argparse
import hashlib
import os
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
        counters = {**work.parallel, "native_cycles": work.native_cycles}
        return head.tobytes(), info["outer_iterations"], seconds, error, counters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--threads", nargs="+", type=int, default=[4])
    parser.add_argument(
        "--compare-kernels",
        action="store_true",
        help="Also run the original generated Rust kernels using the last thread count.",
    )
    args = parser.parse_args()
    case = fixture(args.size)
    warmup = fixture(100)
    for n in [1, *args.threads]:
        solve(warmup, n)
    baseline, iterations, elapsed, error, counts = solve(case, 1)
    print("Head SHA-256", hashlib.sha256(baseline).hexdigest(), flush=True)
    print(
        f"{args.size} x {args.size}, 1 worker, {elapsed:.3f} s, {iterations} iterations, "
        f"maximum MF6 error {error:.8g} m, {counts}",
        flush=True,
    )
    for n in args.threads:
        actual, count, seconds, error, counters = solve(case, n)
        if actual != baseline or count != iterations:
            raise AssertionError(f"{n} workers changed heads or iteration count")
        native_parallel = counters["native_cycles"] > 0 and args.size**2 >= 32768
        if n > 1 and not counters["lanes"] and not native_parallel:
            raise AssertionError("Grid too small to exercise multiple workers")
        print(
            f"{n} workers, {seconds:.3f} s, {elapsed / seconds:.2f}x, "
            f"bitwise identical heads, {count} iterations, {counters}",
            flush=True,
        )

    if args.compare_kernels:
        if not counters["native_cycles"]:
            raise RuntimeError(
                "Install the current Rust extension to compare native cycles."
            )
        previous = os.environ.get("DARCYWARP_RUST_KCYCLE")
        try:
            os.environ["DARCYWARP_RUST_KCYCLE"] = "kernels"
            solve(warmup, n)
            old, old_count, old_seconds, _, _ = solve(case, n)
        finally:
            if previous is None:
                os.environ.pop("DARCYWARP_RUST_KCYCLE", None)
            else:
                os.environ["DARCYWARP_RUST_KCYCLE"] = previous
        if old != baseline or old_count != iterations:
            raise AssertionError("Native K-cycles changed heads or iteration count")
        print(
            f"Generated kernels, {n} workers, {old_seconds:.3f} s, "
            f"native speedup {old_seconds / seconds:.2f}x, bitwise identical heads"
        )


if __name__ == "__main__":
    main()
