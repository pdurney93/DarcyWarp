# SPDX-License-Identifier: AGPL-3.0-only
"""Paired, warm conductivity updates through independent audit and reverse."""

import argparse
import json
import platform
import resource
import time
from functools import partial
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from DARCY_WARP_PACKAGE._rust import dispatch
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
from DARCY_WARP_PACKAGE.solvers.rust_cpu import RustDarcySolver3D
from working_tests.benchmark_npf_packed import build


def benchmark(
    shape=(1, 352, 512),
    fraction=0.35,
    mixed=False,
    repeats=10,
    threads=1,
    warp_cycle=None,
    warp_adjoint_rtol=1e-11,
    transient=False,
    automatic=False,
    warp_device="cpu",
):
    """Use packed V by default, or choose dense Warp with warp_cycle='k' or 'v'."""
    if dispatch._default != "warp" or dispatch._scope.get() is not None:
        raise RuntimeError(
            "Run the Warp comparison outside rust_cpu with DARCYWARP_CPU_BACKEND=warp"
        )
    if warp_cycle not in (None, "v", "k"):
        raise ValueError("Expected a dense k or v cycle, or None for packed")
    if repeats < 1 or threads < 1:
        raise ValueError("positive counts required")
    start = time.perf_counter()
    if automatic and warp_device != "cpu":
        raise ValueError("Automatic packed selection belongs to the CPU comparison")
    warp, _, free, h, _, k, z = build(shape, fraction, warp_device)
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
    if automatic:
        if warp_cycle is not None:
            raise ValueError("Automatic layout cannot specify a dense cycle")
        options.pop("npf_layout")
    durations = (1.0, 7.0, 30.0) if transient else (None,)
    forcing = [np.where(free & (z == 0), q, 0.0) for q in (0.0002, -0.001, 0.0006)]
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
                if not native and warp_cycle is not None:
                    controls.update(
                        npf_layout="dense",
                        npf_kcycle_controls=NPF662KCycleControls(
                            cycle_kind=warp_cycle, use_cuda_graph=warp_device != "cpu"
                        ),
                    )
                start = time.perf_counter()
                m.update_K_fields(kx_field=changed, ky_field=ky, kz_field=kz)
                t = time.perf_counter()
                previous = h
                heads, iterations, relative = [], [], []
                solve_seconds, graph_solves = [], 0
                for step, dt in enumerate(durations):
                    solve_options = options | controls
                    if transient:
                        m.update_initial_head(initial_head=previous)
                        m.update_rhs(rhs=forcing[step])
                        solve_options.update(
                            transient=True,
                            dt=dt,
                            head_prev=previous,
                            ss=1e-5,
                            sy=0.15 if mixed else 0.0,
                        )
                    head, info = m.solve(**solve_options)
                    if not (
                        info["converged"]
                        and info["independent_acceptance"]["independent_accepted"]
                    ):
                        raise ArithmeticError("Independent acceptance failed")
                    heads.append(head)
                    previous = head
                    iterations.append(info["krylov_iterations"])
                    solve_seconds.append(
                        info["seconds"] + info["numerical_setup_seconds"]
                        if native else info["numerical_solution_seconds"]
                    )
                    graph_solves += info.get("fgmres_graph_solves", 0)
                    relative.append(
                        info["physical_acceptance"]["relative_cell_imbalance"]
                    )
                    if not native:
                        mg = info["multigrid"]
                        actual = mg.get("cycle_kind", mg["controls"].get("cycle_kind"))
                        expected = "packed" if warp_cycle is None else "dense"
                        if (
                            info["npf_layout"] != expected
                            or actual != (warp_cycle or "v")
                            or info["sparse_recovery_solves"]
                            or not mg["applications"]
                        ):
                            raise RuntimeError(f"Unexpected Warp solver path: {mg}")
                    elif info["backend"] != "rust" or info["npf_layout"] != "packed":
                        raise RuntimeError("Expected packed Rust NPF")
                f = time.perf_counter()
                op = (
                    m.linearize()
                    if native
                    else NPFLinearization(m, restart=10, rtol=warp_adjoint_rtol)
                )
                residual = np.where(free, head - h, 0.0)
                cost, g = op.objective_gradient(
                    residual, w, fields=("conductivity", "source", "ghb_conductance")
                )
                end = time.perf_counter()
                stats = {
                    "update": t - start,
                    "forward": f - t,
                    "audit": info.get("independent_acceptance_seconds"),
                    "adjoint_iterations": op.diagnostics.get("iterations"),
                    "reverse": end - f,
                    "total": end - start,
                    "krylov": sum(iterations),
                    "step_iterations": iterations,
                    "numerical_solution_seconds": solve_seconds,
                    "fgmres_graph_solves": graph_solves,
                    "loss": float(cost),
                    "relative": max(relative),
                }
                if not native:
                    stats.update(
                        layout=expected,
                        cycle=actual,
                        smoother=mg["smoother"],
                        rtol=op.rtol,
                        levels=mg["actual_levels"],
                        applications=mg["applications"],
                    )
                if i == 0:
                    dv = op.jvp({"source": v})
                    lhs, rhs = np.sum(dv * w**2 * residual), np.sum(g["source"] * v)
                    stats["dot"] = float(
                        abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
                    )
                    assert stats["dot"] < 1e-8, stats
                op.close()
                data["rust" if native else "warp"] = (stats, heads, g)
            a, ha, ga = data["rust"]
            b, hb, gb = data["warp"]
            dh = max(np.max(abs(x[free] - y[free])) for x, y in zip(ha, hb))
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
        versions = {key: version(key) for key in ("numpy", "scipy", "warp-lang")}
        try:
            versions["darcywarp-rust"] = version("darcywarp-rust")
        except PackageNotFoundError:
            # A locally built extension need not have wheel metadata.
            versions["darcywarp-rust"] = None
        return {
            "shape": shape,
            "warp_device": warp_device,
            "fraction": fraction,
            "mixed": mixed,
            "transient": transient,
            "step_days": durations,
            "automatic": automatic,
            "warp_profile": "packed-v" if warp_cycle is None else "dense-" + warp_cycle,
            "free": int(free.sum()),
            "threads": threads,
            "cold": cold,
            "runs": runs,
            "system": platform.platform(),
            "construction_rust_warp": construction,
            "peak_process_rss": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "versions": versions,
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
    cases = p.add_mutually_exclusive_group()
    cases.add_argument("--regional", action="store_true")
    cases.add_argument(
        "--layered", action="store_true", help="Four layers with a convertible top"
    )
    p.add_argument(
        "--warp-cycle",
        choices=["k", "v"],
        help="Use dense Warp K or V instead of packed V",
    )
    p.add_argument(
        "--transient",
        action="store_true",
        help="Three storage steps and a final-step gradient with fixed previous heads",
    )
    p.add_argument("--confined", action="store_true", help="Keep every layer confined")
    p.add_argument(
        "--automatic", action="store_true", help="Check implicit packed V selection"
    )
    p.add_argument("--warp-adjoint-rtol", type=float, default=1e-11)
    p.add_argument("--warp-device", default="cpu", help="Compare the Rust CPU against cpu or cuda:0")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    shape = (1, 1424, 1458) if args.regional else (1, 352, 512)
    result = benchmark(
        shape=(4, 192, 320) if args.layered else shape,
        fraction=0.65 if args.layered else 0.35,
        mixed=args.layered and not args.confined,
        transient=args.transient,
        automatic=args.automatic,
        warp_cycle=args.warp_cycle,
        warp_device=args.warp_device,
        warp_adjoint_rtol=args.warp_adjoint_rtol,
        repeats=args.repeats,
        threads=args.threads,
    )
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print("Paired median speedup", result["speedup"])
