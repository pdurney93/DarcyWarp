# SPDX-License-Identifier: AGPL-3.0-only
"""Paired, warm conductivity updates through independent audit and reverse."""

import argparse
import json
import platform
import resource
import time
from functools import partial
from importlib.metadata import version

import numpy as np

from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
from DARCY_WARP_PACKAGE.solvers.rust_cpu import RustDarcySolver3D
from working_tests.benchmark_npf_packed import build


def benchmark(shape=(1, 352, 512), fraction=0.35, mixed=False, repeats=10, threads=1):
    if repeats < 1 or threads < 1:
        raise ValueError("positive counts required")
    start = time.perf_counter()
    warp, _, free, h, _, k, z = build(shape, fraction, "cpu")
    first = time.perf_counter()
    rust, *_ = build(
        shape, fraction, "cpu", solver_class=partial(RustDarcySolver3D, threads=threads)
    )
    construction = [time.perf_counter() - first, first - start]
    options = {
        "npf_layout": "packed",
        "acceptance_mode": "independent",
        "npf_final_relative_tolerance": 1e-10,
        "unconfined": mixed,
        "npf_cell_type": (z == 0) * int(mixed),
        "krylov_restart": 10,
    }
    rng = np.random.default_rng(732)
    w = rng.normal(size=shape) * free
    v = rng.normal(size=shape) * free * 0.002
    runs = []
    try:
        for i in range(repeats + 1):
            data = {}
            changed = k * (1 + 0.01 * np.sin(i))
            ky = changed * 0.7
            kz = changed * 0.15
            for m in (warp, rust) if i % 2 else (rust, warp):
                native = m is rust
                controls = (
                    {}
                    if native
                    else {
                        "npf_preconditioner": "kcycle",
                        "npf_newton_controls": NPF662NewtonControls(
                            inner_forcing=0.01 if mixed else 1e-7
                        ),
                    }
                )
                start = time.perf_counter()
                m.update_K_fields(kx_field=changed, ky_field=ky, kz_field=kz)
                t = time.perf_counter()
                head, info = m.solve(**options, **controls)
                assert (
                    info["converged"]
                    and info["independent_acceptance"]["independent_accepted"]
                )
                f = time.perf_counter()
                op = m.linearize() if native else NPFLinearization(m, restart=10)
                residual = np.where(free, head - h, 0.0)
                cost, g = op.objective_gradient(
                    residual, w, fields=("conductivity", "source", "ghb_conductance")
                )
                end = time.perf_counter()
                stats = {
                    "update": t - start,
                    "forward": f - t,
                    "audit": info.get("independent_acceptance_seconds"),
                    "adjoint_iterations": op.diagnostics.get("iterations")
                    if native
                    else None,
                    "reverse": end - f,
                    "total": end - start,
                    "krylov": info["krylov_iterations"],
                    "loss": float(cost),
                    "relative": info["physical_acceptance"]["relative_cell_imbalance"],
                }
                if i == 0:
                    dv = op.jvp({"source": v})
                    lhs, rhs = np.sum(dv * w**2 * residual), np.sum(g["source"] * v)
                    stats["dot"] = float(
                        abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
                    )
                    assert stats["dot"] < 1e-8, stats
                op.close()
                data["rust" if native else "warp"] = (stats, head, g)
            a, ha, ga = data["rust"]
            b, hb, gb = data["warp"]
            dh = np.max(abs(ha[free] - hb[free]))
            dg = max(
                np.linalg.norm(ga[key] - gb[key]) / max(np.linalg.norm(gb[key]), 1e-20)
                for key in ga
            )
            assert dh < 1.0e-7 and dg < 1e-5, (dh, dg)
            record = {"rust": a, "warp": b, "head": float(dh), "gradient": float(dg)}
            if i:
                runs.append(record)
            else:
                cold = record
            print(i, a["total"], b["total"], dh, dg, flush=True)
        times = np.array([[r[key]["total"] for r in runs] for key in ("rust", "warp")])
        ratios = times[1] / times[0]
        boot = np.median(rng.choice(ratios, (10000, len(ratios))), axis=1)
        return {
            "shape": shape,
            "fraction": fraction,
            "mixed": mixed,
            "threads": threads,
            "cold": cold,
            "runs": runs,
            "system": platform.platform(),
            "construction_rust_warp": construction,
            "peak_process_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "versions": {
                key: version(key)
                for key in ("numpy", "scipy", "warp-lang", "darcywarp-rust")
            },
            "python": platform.python_version(),
            "seed": 732,
            "successful_pairs": repeats,
            "failures": 0,
            "median_rust_warp": np.median(times, axis=1).tolist(),
            "p90_rust_warp": np.percentile(times, 90, axis=1).tolist(),
            "speedup": float(np.median(ratios)),
            "ci_95": np.percentile(boot, [2.5, 97.5]).tolist(),
        }
    finally:
        rust.close()
        warp.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--regional", action="store_true")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    result = benchmark(
        shape=(1, 1424, 1458) if args.regional else (1, 352, 512),
        repeats=args.repeats,
        threads=args.threads,
    )
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print("Paired median speedup", result["speedup"])
