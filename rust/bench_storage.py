# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare steady confined and transient CPU paths with an independent ledger."""

import argparse
import hashlib
import json
import subprocess
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from DARCY_WARP_PACKAGE import create_solver, rust_cpu
from DARCY_WARP_PACKAGE._rust import dispatch
from DARCY_WARP_PACKAGE.solvers.warp_v_fcg import v_fcg_options
from rust.bench_cpu import DW, build_simple_unconfined_case

CASES = ("confined", "confined-sto", "convertible-sto")
PROFILES = (
    "warp-v",
    "rust-1",
    "rust-4",
    "dw-1",
    "dw-4",
    "warp-k",
    "rust-k",
    "warp-fast",
    "warp-pcg",
    "rust-pcg",
)
SS, SY, DX = 1.0e-5, 0.15, 100.0


def case(n, name):
    with TemporaryDirectory() as scratch:
        base = build_simple_unconfined_case(
            nx=n,
            ny=n,
            workspace=Path(scratch),
            t_field_kind="ugly_t",
            t_field_seed=42,
            use_ghb=False,
        )
    k = base.hydraulic_conductivity
    x = np.linspace(0.0, 1.0, n)
    h = 26.0 - 6.0 * x + np.sin(np.pi * x) * np.cos(2 * np.pi * x[:, None])
    fixed = np.zeros_like(h, dtype=np.int32)
    fixed[:, [0, -1]] = 1
    convertible = name == "convertible-sto"
    top = np.full_like(h, 45.0 if convertible else 10.0)
    schedule = (
        [(1.0, 1.0e-4), (7.0, -5.0e-5), (30.0, 1.5e-4)]
        if name.endswith("-sto")
        else [(None, 1.0e-4)]
    )
    return {
        "k": k,
        "initial": h,
        "fixed": fixed,
        "top": top,
        "bottom": top - 100.0,
        "convertible": convertible,
        "schedule": schedule,
    }


def conductivity(d, head):
    return d["k"] * (
        np.clip(head - d["bottom"], 0.0, 100.0) if d["convertible"] else 100.0
    )


def audit(d, old, head, dt, rate):
    """Rebuild signed face flows and exact storage outside the timed solve."""
    free = d["fixed"] == 0
    if not (
        np.isfinite(head).all() and np.array_equal(head[~free], d["initial"][~free])
    ):
        raise ArithmeticError("Nonfinite or changed prescribed head")
    t = conductivity(d, head)
    storage = np.zeros_like(head)
    if dt is not None:
        # The benchmark stays strictly inside the saturated thickness interval.
        if d["convertible"]:
            if np.any((head >= d["top"]) | (head <= d["bottom"])):
                raise ArithmeticError("Unexpected saturation contact")
            coeff = SY + SS * (0.5 * (head + old) - d["bottom"])
        else:
            coeff = SS * 100.0
        storage = coeff * (head - old) * DX**2 / dt
    source = rate * DX**2
    residual = source - storage
    gross = abs(source) * free.sum() + np.abs(storage[free]).sum()
    diagonal = np.zeros_like(head)
    for axis in (0, 1):
        a, b = np.s_[:-1, :], np.s_[1:, :]
        if axis:
            a, b = np.s_[:, :-1], np.s_[:, 1:]
        c = 2 * t[a] * t[b] / (t[a] + t[b])
        flux = c * (head[a] - head[b])
        residual[a] -= flux
        residual[b] += flux
        diagonal[a] += c
        diagonal[b] += c
        gross += np.abs(flux[free[a] != free[b]]).sum()
    imbalance = float(200 * abs(residual[free].sum()) / gross)
    worst = float(np.max(np.abs(residual[free]) / diagonal[free]))
    if not (imbalance < 1.0e-4 and worst < 1.0e-6):
        raise ArithmeticError(f"Water check failed: {imbalance}%, {worst} m")
    return {
        "budget_pct": imbalance,
        "max_head_residual_m": worst,
        "storage_m3_day": float(storage[free].sum()),
        "head_sha256": hashlib.sha256(head.tobytes()).hexdigest(),
    }


def standalone(d, workers):
    n = len(d["k"])
    schedule = d["schedule"]
    fields = {
        "formulation": "unconfined" if d["convertible"] else "confined",
        "k_field": d["k"],
        "top": d["top"],
        "bottom": d["bottom"],
        "initial_head": d["initial"],
        "active": np.ones_like(d["fixed"]),
        "bc_mask": d["fixed"],
        "bc_values": d["initial"],
    }
    if schedule[0][0] is None:
        fields.update(
            constructor_settings=json.dumps({"nx": n, "ny": n, "dx": DX}),
            rhs_recharge=np.full_like(d["initial"], schedule[0][1]),
        )
    else:
        dt, rates = zip(*schedule)
        fields.update(
            nx=np.int32(n),
            ny=np.int32(n),
            dx=DX,
            n_periods=np.int32(len(schedule)),
            dt_days=np.array(dt),
            recharge_rates=np.array(rates),
            ss=SS,
            sy=SY if d["convertible"] else 0.0,
        )
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        np.savez(path / "input.npz", **fields)
        proc = subprocess.run(
            [
                DW,
                path / "input.npz",
                "--threads",
                str(workers),
                "--output",
                path / "heads.npy",
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        stats = json.loads(proc.stdout)
        heads = np.load(path / "heads.npy", allow_pickle=False).reshape(
            len(schedule), n, n
        )
    if (
        stats["profile"] != "v-fcg"
        or stats["formulation"] != fields["formulation"]
        or stats["threads"] != workers
        or stats["cycles"] <= 0
    ):
        raise ArithmeticError("Unexpected native path")
    steps = []
    previous = d["initial"]
    for h, (dt, rate) in zip(heads, schedule):
        steps.append(audit(d, previous, h, dt, rate))
        previous = h
    return heads, {
        "seconds": stats["solve_s"],
        "load_s": stats["load_s"],
        "cycles": stats["cycles"],
        "outer": stats["outer_iterations"],
        "steps": steps,
    }


def solve(d, profile, *, automatic=False):
    if profile.startswith("dw-"):
        return standalone(d, int(profile[-1]))
    if profile.startswith("warp-") and (
        dispatch._default != "warp" or dispatch._scope.get() is not None
    ):
        raise RuntimeError(
            "Run the Warp comparison outside rust_cpu with DARCYWARP_CPU_BACKEND=warp"
        )
    n = len(d["k"])
    convertible = d["convertible"]
    rust = profile.startswith("rust")
    workers = 1 if profile == "rust-1" else 4
    v = profile in ("warp-v", "rust-1", "rust-4")
    fast = profile == "warp-fast"
    scope = rust_cpu(threads=workers) if rust else nullcontext()
    controls = v_fcg_options(confined=not convertible, transient=len(d["schedule"]) > 1)
    pcg = profile.endswith("-pcg")
    if pcg:
        controls = {
            "solver": "confined_pcg",
            "max_iter": 5000,
            "rel_tol": controls["rel_tol"],
            "abs_tol_min": controls["abs_tol_min"],
        }
    elif not v:
        # Retain the existing K hierarchy. Share the convergence gates and
        # allow enough iterations for the slowest control to qualify.
        controls.update(min_coarse_cells=500, check_every_no=5)
        if convertible:
            controls.update(max_levels=5, nu_coarse=30)
            controls["inner_implementation"] = "classic"
        else:
            controls.update(
                implementation="fast" if fast else "classic",
                max_cycles=200,
                nu_coarse=2,
            )
    elif automatic:
        controls = {}
    h = d["initial"]
    with (
        create_solver(
            dim=2,
            nx=n,
            ny=n,
            dx=DX,
            device="cpu",
            use_ghb=False,
            backend="rust-dev" if rust else "warp",
            **({"threads": workers} if rust else {}),
        ) as m,
        scope as report,
    ):
        m.build_from_fields(
            T_field=conductivity(d, h),
            R_field=np.full_like(h, d["schedule"][0][1]),
            active=np.ones_like(d["fixed"]),
            bc_mask=d["fixed"],
            bc_values=h,
        )
        steps, heads = [], []
        for dt, rate in d["schedule"]:
            opts = dict(controls, initial_head=h)
            if dt is not None:
                opts.update(transient=True, dt=dt, head_prev=h)
                if convertible:
                    opts.update(
                        formulation="unconfined",
                        K_field=d["k"],
                        zbot_field=d["bottom"],
                        ztop_field=d["top"],
                        storage_reference="current_picard",
                        unconfined_storage_mode_2d="mf6_convertible_secant_sy",
                        sy=SY,
                        ss=SS,
                    )
                else:
                    opts.update(storage_coeff=SS * 100.0)
            m.update_uniform_recharge_in_place(rate)
            start = perf_counter()
            head, info = m.solve(**opts)
            seconds = perf_counter() - start
            solver = info.get("linear_solver_type", info["solver_type"])
            if not info["converged"] or (
                convertible and not info["physical_period_balance"]["accepted"]
            ):
                raise ArithmeticError(
                    f"Rejected {profile} step at dt={dt}, residual {info.get('r_rms_end')}"
                )
            if v and solver != ("rust_v_fcg" if rust else "warp_v_fcg"):
                raise RuntimeError(f"Unexpected {profile} path {solver}")
            if not v and ("v_fcg_cycles" in info or "fallback_reason" in info):
                raise RuntimeError("Unexpected K-cycle fallback")
            if pcg and solver != "pcg":
                raise RuntimeError("Expected PCG")
            if rust and not pcg and not report.native_cycles:
                raise RuntimeError("Native Rust inner iteration was bypassed")
            steps.append(
                dict(
                    seconds=seconds,
                    solver=solver,
                    cycles=info.get(
                        "v_fcg_cycles",
                        info.get("n_cycles_used", info.get("n_iter_used")),
                    ),
                    outer=info.get("outer_iterations"),
                    **audit(d, h, head, dt, rate),
                )
            )
            h = head
            heads.append(head)
    return np.stack(heads), {
        "seconds": sum(s["seconds"] for s in steps),
        "steps": steps,
    }


def benchmark(n, problem, profiles, repeats, automatic, reference):
    d = case(n, problem)
    selected = [p for p in profiles if not (d["convertible"] and p == "warp-fast")]
    if problem != "confined":
        selected = [p for p in selected if not p.endswith("-pcg")]
    if not selected:
        raise ValueError("No supported profiles for the requested case")
    samples = {p: [] for p in selected}
    baseline = None
    for i in range(repeats + 1):
        for p in selected if i == 0 or i % 2 else reversed(selected):
            h, record = solve(d, p, automatic=automatic)
            if baseline is None:
                baseline = h
            delta = float(np.max(np.abs(h - baseline)))
            if delta > 5.0e-5:
                raise ArithmeticError(f"Head disagreement {p}: {delta} m")
            if i:
                samples[p].append(dict(record, max_difference_m=delta))
            print(n, problem, i, p, round(record["seconds"], 4), delta, flush=True)
    result = {
        "n": n,
        "problem": problem,
        "automatic": automatic,
        "samples": samples,
        "median_s": {
            k: median(rec["seconds"] for rec in runs) for k, runs in samples.items()
        },
    }
    if reference:
        from rust.check_storage import compare

        result["mf6"] = {
            closure: compare(d, baseline, closure) for closure in ("native", "strict")
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=250)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--automatic", action="store_true")
    parser.add_argument("--mf6", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or args.size < 7:
        parser.error("Need positive repeats and at least seven rows")
    report = benchmark(
        args.size, args.case, args.profiles, args.repeat, args.automatic, args.mf6
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["median_s"])
