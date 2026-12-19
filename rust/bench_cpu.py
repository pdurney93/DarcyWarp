# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time fresh steady FP64 CPU solves of a seeded high-contrast DIS problem."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from contextlib import nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np

from DARCY_WARP_PACKAGE import create_solver, rust_cpu
from DARCY_WARP_PACKAGE._rust import prepare
from DARCY_WARP_PACKAGE.config import NP_FLOAT
from working_tests.run_2d_unconfined_warp_vs_mf6 import build_simple_unconfined_case

DW = Path(__file__).resolve().parent / "target" / "release" / "dw"
OPTIONS = {
    "formulation": "unconfined",
    "max_cycles": 80,
    "max_levels": 5,
    "min_coarse_cells": 500,
    "rel_tol": 5.0e-7,
    "abs_tol_min": 5.0e-7,
    "dh_rms_tol": 1.0e-4,
    "residual_floor_tol": 1.0e-4,
    "inner_forcing_eta": 0.1,
    "inner_head_residual_tol_min": 1.0e-4,
    "inner_head_residual_tol_max": 0.01,
    "chebyshev_reset_factor": 1.2,
    "transmissivity_relaxation_enabled": False,
    "unconfined_startup_mode": "confined_pre_solve",
    "smoother": "chebyshev",
    "cheby_lambda_min": 0.1,
    "cheby_lambda_max": 2.0,
    "max_outer_iterations": 60,
    "omega": 0.7,
    "omega_min": 0.1,
    "omega_max": 0.9,
    "hclose": 1.0e-4,
    "min_saturated_thickness": 0.1,
    "initial_saturated_thickness": 100.0,
    "max_head_change_per_outer_iteration": 10.0,
    "chebyshev_enabled": True,
    "chebyshev_order": 3,
    "chebyshev_rejection_factor": 1.2,
}


def make_case(directory, n):
    path = directory / f"{n}-42.npz"
    case = build_simple_unconfined_case(
        nx=n,
        ny=n,
        workspace=directory,
        t_field_kind="ugly_t",
        t_field_seed=42,
        use_ghb=False,
    )
    np.savez(
        path,
        constructor_settings=json.dumps({"ny": n, "nx": n, "dx": case.dx}),
        k_field=case.hydraulic_conductivity,
        active=case.active,
        bc_mask=case.bc_mask,
        bc_values=case.bc_values,
        top=case.top,
        bottom=case.bottom,
        initial_head=case.initial_head,
        rhs_recharge=case.recharge,
    )
    return path


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    data.update(json.loads(str(data.pop("constructor_settings"))))
    return data


def api_run(path, backend, implementation, threads):
    cfg = {} if backend == "warp" else {"threads": threads}
    scope = nullcontext() if backend == "warp" else rust_cpu(threads=threads)
    start = perf_counter()
    d = load(path)
    loaded = perf_counter()
    thickness = d["top"] - d["bottom"]
    t = d["k_field"] * np.maximum(d["initial_head"] - d["bottom"], 0.1)
    t[d["active"] == 0] = 0.0
    with create_solver(
        dim=2,
        nx=d["nx"],
        ny=d["ny"],
        dx=d["dx"],
        device="cpu",
        solver="kcycle",
        backend=backend,
        diag_preconditioner_backend="auto",
        use_ghb=False,
        aq_thickness=thickness,
        **cfg,
    ) as model:
        model.build_from_fields(
            T_field=t,
            R_field=d["rhs_recharge"],
            active=d["active"],
            bc_mask=d["bc_mask"],
            bc_values=d["bc_values"],
            aq_thickness=thickness,
        )
        options = dict(
            OPTIONS,
            check_every_no=10 if implementation == "fast" else 5,
            inner_implementation=implementation,
            K_field=d["k_field"],
            zbot_field=d["bottom"],
            ztop_field=d["top"],
            initial_head=d["initial_head"].copy(),
        )
        if implementation == "v-fcg":
            # Exercise actual CPU defaults. The audit below rejects an
            # unexpected fallback to K or to generated Rust kernels.
            options = {
                k: options[k]
                for k in (
                    "formulation",
                    "initial_head",
                    "K_field",
                    "zbot_field",
                    "ztop_field",
                )
            }
        with scope as counts:
            before = process_time()
            built = perf_counter()
            h, info = model.solve(**options)
            end = perf_counter()
            cpu = process_time() - before
        budget = info["physical_period_balance"]
        if not info["converged"] or not budget["accepted"]:
            raise RuntimeError(f"Rejected {backend} {implementation} solve: {budget}")
        stats = {
            "read_s": loaded - start,
            "build_s": built - loaded,
            "solve_s": end - built,
            "to_head_s": end - start,
            "solve_cpu_s": cpu,
            "outer": info["outer_iterations"],
            "budget_pct": budget["percent_discrepancy"],
            "max_change": info["final_max_abs_head_change"],
            "residual_rms": budget["flow_residual_rms"],
            "check_every": info["check_every"],
        }
        if implementation == "v-fcg":
            expected = "warp_v_fcg" if backend == "warp" else "rust_v_fcg"
            if info["linear_solver_type"] != expected or not info["v_fcg_cycles"]:
                raise RuntimeError(f"Expected a {expected} solve")
            stats.update(cycles=info["v_fcg_cycles"], levels=info["levels_used"])
        if counts is not None:
            if (not counts and not counts.native_cycles) or (
                implementation in {"classic", "v-fcg"} and not counts.native_cycles
            ):
                raise RuntimeError("The requested Rust solver path did not execute")
            stats.update(
                native_cycles=counts.native_cycles,
                kernels=sum(counts.values()),
                lanes=counts.parallel["lanes"],
            )
        return h.copy(), stats


def native_run(path, threads):
    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "heads.npy"
        cmd = [
            DW,
            path,
            "--threads",
            str(threads),
            "--hclose",
            str(OPTIONS["hclose"]),
            "--output",
            output,
        ]
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        out = json.loads(result.stdout)
        h = np.load(output, allow_pickle=False)
    if out["profile"] != "v-fcg" or out["threads"] != threads:
        raise RuntimeError("Inconsistent native solver profile")
    if not all(
        0 <= out[k] <= 1.0
        for k in ("max_cell_ratio", "max_component_ratio", "max_budget_ratio")
    ):
        raise RuntimeError(f"Rejected native solve: {out}")
    return h, {
        "load_s": out["load_s"],
        "solve_s": out["solve_s"],
        "to_head_s": out["load_s"] + out["solve_s"],
        "outer": out["outer_iterations"],
        "budget_pct": out["budget_discrepancy_pct"],
        "max_change": out["max_change"],
        "residual_rms": out["max_residual_rms"],
        "native_cycles": out["cycles"],
    }


def audit(d, h, stats):
    """Reconstruct face fluxes and free-cell closure without calling either solver."""
    fixed = d["bc_mask"] != 0
    free = ~fixed
    if (
        h.shape != fixed.shape
        or h.dtype != np.float64
        or not np.isfinite(h).all()
        or not np.all(d["active"])
        or not np.array_equal(h[fixed], d["bc_values"][fixed])
    ):
        raise ValueError("Invalid grid, head or fixed boundary")
    t = d["k_field"] * np.clip(h - d["bottom"], 0.1, d["top"] - d["bottom"])
    q = d["rhs_recharge"] * d["dx"] ** 2
    r = q.copy()
    external = [q[free]]
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        flux = 2 * t[a] * t[b] / (t[a] + t[b]) * (h[a] - h[b])
        external.extend([flux[fixed[a] & free[b]], -flux[free[a] & fixed[b]]])
        r[a] -= flux
        r[b] += flux
    gross = np.concatenate(external)
    discrepancy = 200 * gross.sum() / np.abs(gross).sum()
    rms = float(np.mean(r[free] ** 2) ** 0.5)
    if not (
        abs(discrepancy) <= 1.0e-4
        and abs(discrepancy - stats["budget_pct"]) < 1.0e-8
        and abs(rms - stats["residual_rms"]) < 1.0e-8
        and stats["max_change"] <= OPTIONS["hclose"]
    ):
        raise ValueError(f"Failed independent audit: {discrepancy=}, {rms=}, {stats=}")
    return hashlib.sha256(h.tobytes()).hexdigest()


def measure(path, profile):
    if profile.startswith("v-fcg-"):
        return native_run(path, int(profile[-1]))
    if profile.startswith("warp-"):
        return api_run(path, "warp", profile[5:], 1)
    implementation, workers = profile.removeprefix("api-").rsplit("-", 1)
    return api_run(path, "rust-dev", implementation, int(workers))


def benchmark(
    directory,
    n,
    repeat,
    controls,
    references,
    numpy_only=False,
    matched_v_fcg=False,
    with_rust_api=False,
):
    path = make_case(directory, n)
    d = load(path)
    refs = {}
    if references is not None:
        source = load(references / path.name)
        if not all(np.array_equal(d[k], source[k]) for k in d):
            raise ValueError("Reference inputs do not match this case")
        for tag in ("strict", "native"):
            ref = references / f"{path.stem}-{tag}.npy"
            if ref.is_file():
                refs[tag] = np.load(ref, allow_pickle=False)
        if "strict" not in refs:
            raise ValueError("Expected strict MF6 reference heads")
        if any(
            ref.shape != d["active"].shape
            or not np.isfinite(ref).all()
            or np.any(np.abs(ref) >= 1.0e20)
            for ref in refs.values()
        ):
            raise ValueError("Malformed reference head field")
    profiles = ["warp-fast", "api-classic-1", "api-classic-4", "v-fcg-1", "v-fcg-4"]
    extra = ["warp-classic"]
    if n == 250:
        extra.extend(["api-fast-1", "api-fast-4"])
    if matched_v_fcg:
        profiles, extra = ["warp-v-fcg", "v-fcg-1", "v-fcg-4"], []
    if with_rust_api:
        profiles[1:1] = ["api-v-fcg-1", "api-v-fcg-4"]
    if numpy_only:
        profiles, extra = profiles[:1], []
    warm = make_case(directory, 100)
    for name in profiles + (extra if controls else []):
        print("Warming", name, flush=True)
        measure(warm, name)
    baseline = None
    times = {}
    hashes = {}
    counts = set()
    for trial in range(repeat):
        # Reverse the primary order on alternating repetitions.
        order = profiles if trial % 2 == 0 else profiles[::-1]
        if trial < controls:
            order = order + extra
        for name in order:
            print("Starting", n, trial + 1, name, flush=True)
            h, stats = measure(path, name)
            digest = audit(d, h, stats)
            kind = "v-fcg" if "v-fcg" in name else name.split("-")[1]
            if kind == "v-fcg":
                counts.add(
                    (stats["outer"], stats.get("cycles", stats.get("native_cycles")))
                )
                if len(counts) != 1:
                    raise ValueError(f"Different V-FCG iteration counts: {counts}")
            if digest != hashes.setdefault(kind, digest):
                raise ValueError(f"{name} changed the {kind} heads")
            if baseline is None:
                baseline = h
            if name not in times:
                np.save(directory / f"{n}-{name}.npy", h)
            times.setdefault(name, []).append(stats["solve_s"])
            delta = float(np.max(np.abs(h - baseline)))
            errors = {key: float(np.max(abs(h - ref))) for key, ref in refs.items()}
            if delta > 1.0e-3 or errors.get("strict", 0.0) > 1.0e-3:
                raise ValueError(f"Head mismatch: {delta}, {errors}")
            row = dict(
                size=n,
                repetition=trial + 1,
                profile=name,
                **stats,
                head_sha256=digest,
                max_vs_warp_m=delta,
                max_vs_mf6_m=errors,
            )
            with (directory / f"{n}.jsonl").open("a") as out:
                print(json.dumps(row, allow_nan=False), file=out)
            print(
                name,
                "solve",
                stats["solve_s"],
                "outer",
                stats["outer"],
                "max delta",
                delta,
                flush=True,
            )
    for name, samples in times.items():
        speedup = median(times[profiles[0]]) / median(samples)
        print(
            f"{n}x{n} {name} n={len(samples)} median {median(samples):.4f} s, {speedup:.2f}x vs Warp"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[250, 500, 1000])
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument(
        "--controls",
        type=int,
        default=1,
        help="Repetitions for additional matched kernels",
    )
    p.add_argument(
        "--references",
        type=Path,
        help="Saved MF6 archives and corresponding input arrays",
    )
    p.add_argument(
        "--numpy-only", action="store_true", help="Run only Warp with NumPy preparation"
    )
    p.add_argument(
        "--matched-v-fcg",
        action="store_true",
        help="Compare Warp and standalone Rust with identical V-FCG settings",
    )
    p.add_argument(
        "--with-rust-api",
        action="store_true",
        help="Include Rust V-FCG in the Python API",
    )
    args = p.parse_args()
    if args.repeat < 1 or not 0 <= args.controls <= args.repeat:
        p.error("Choose positive repeat and 0 <= controls <= repeat")
    if os.environ.get("DARCYWARP_CPU_BACKEND", "warp") != "warp":
        p.error("Unset DARCYWARP_CPU_BACKEND so the baseline uses Warp")
    if NP_FLOAT != np.float64:
        p.error("Requires DARCY_FLOAT=float64")
    if args.numpy_only:
        os.environ["DARCYWARP_PREP"] = "numpy"
    elif prepare.backend() is None or not DW.is_file():
        p.error(
            "Build the release dw executable and install the current Rust extension"
        )
    args.directory.mkdir(parents=True, exist_ok=True)
    for size in args.sizes:
        if (args.directory / f"{size}.jsonl").exists():
            p.error(f"Results already exist for {size}. Choose a fresh directory.")
        benchmark(
            args.directory,
            size,
            args.repeat,
            args.controls,
            args.references,
            args.numpy_only,
            args.matched_v_fcg,
            args.with_rust_api,
        )


if __name__ == "__main__":
    main()
