# SPDX-License-Identifier: AGPL-3.0-or-later
"""Audit the public layered CPU API on the unmodified Hāwea schedule."""

import argparse
import csv
import hashlib
import inspect
import json
import os
import subprocess
import time
import traceback
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import darcywarp_rust.darcywarp_rust as native
import numpy as np

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.mf6_import import _update_forcing
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.solvers.rust_cpu import RustDarcySolver3D

PUBLISHED = {
    "npf_krylov_method": "fgmres",
    "linear_tolerance": 1e-5,
    "krylov_restart": 40,
    "max_cycles": 1500,
    "npf_final_relative_tolerance": 2e-6,
    "npf_final_head_tolerance_m": 1e-6,
}
PROFILES = {
    "published": PUBLISHED,
    "defaults": {},
    "one-ppm": PUBLISHED | {"npf_final_relative_tolerance": 1e-6},
    "import-limit": PUBLISHED | {"npf_final_relative_tolerance": 1e-7},
    "strict-balance": PUBLISHED | {"npf_final_relative_tolerance": 1e-10},
    "strict-head": PUBLISHED | {"npf_final_head_tolerance_m": 1e-8},
    "strict-linear": PUBLISHED | {"linear_tolerance": 1e-10},
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def identify(tree, wheel):
    so = Path(native.__file__).resolve()
    require(so.is_relative_to(wheel.resolve()), "Wrong binary directory")
    require(str(so) in Path("/proc/self/maps").read_text(), "Unmapped extension")
    digest = hashlib.sha256(so.read_bytes()).hexdigest()
    (path,) = wheel.glob("*.whl")
    with ZipFile(path) as archive:
        member = so.relative_to(wheel.resolve()).as_posix()
        require(digest == hashlib.sha256(archive.read(member)).hexdigest(), "Stale .so")
    for obj in (create_solver, RustDarcySolver3D, PreparedSetup):
        require(
            Path(inspect.getfile(obj)).resolve().is_relative_to(tree.resolve()),
            "Wrong source tree",
        )
    return {
        "revision": subprocess.check_output(
            ["git", "-C", tree, "rev-parse", "HEAD"], text=True
        ).strip(),
        "module": member,
        "binary_sha256": digest,
        "wheel_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "mapped_from_wheel": True,
        "env": {
            key: os.environ.get(key)
            for key in (
                "DARCY_FLOAT",
                "DARCYWARP_CPU_BACKEND",
                "DARCYWARP_CPU_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "WARP_DEVICE",
            )
        },
    }


class ForbiddenSolve(BaseException):
    """Bypass handlers for recoverable numerical exceptions."""


@contextmanager
def guard(log):
    import scipy.sparse.linalg as sla
    from scipy.sparse.linalg._dsolve import _superlu, linsolve

    from DARCY_WARP_PACKAGE.solvers import npf662_newton
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    original = native.Engine.solve
    log.update(engine_calls=0, forbidden_calls=0, guarded=[])

    def counted(engine, *args, **kwargs):
        log["engine_calls"] += 1
        return original(engine, *args, **kwargs)

    def reject(*args, **kwargs):
        log["forbidden_calls"] += 1
        raise ForbiddenSolve("Direct solve or Python groundwater fallback attempted")

    with ExitStack() as stack:
        stack.enter_context(patch.object(native.Engine, "solve", counted))
        for module, names in (
            (sla, ("spsolve", "splu", "spilu", "factorized", "spsolve_triangular")),
            (linsolve, ("spsolve", "splu", "spilu", "factorized")),
            (_superlu, ("gstrf", "gssv", "gstrs", "gssvx")),
            (npf662_newton, ("assign_sparse_correction", "solve_newton_device")),
            (WarpDarcySolver3D, ("solve", "solve_transient_npf")),
        ):
            for name in names:
                if hasattr(module, name):
                    stack.enter_context(patch.object(module, name, reject))
                    log["guarded"].append(f"{module.__name__}.{name}")
        yield


def independent_check(info, package, head, model, fixed):
    audit = info["independent_acceptance"]
    require(audit["independent_accepted"], "Reference rejected this step")
    start = time.perf_counter()
    route = package.evaluate(head=head, active=model.active, fixed=fixed)
    expected = np.column_stack(
        (route.depth, route.outflow, route.exchange, route.upstream)
    )
    actual = info["streams"][:, :4]
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-7, equal_nan=False)
    return {
        "audit_imbalance": audit["relative_cell_imbalance"],
        "audit_head_rms": audit["acceptance_head_residual_rms"],
        "exchange_error": float(np.max(np.abs(actual[:, 2] - route.exchange))),
        "routing_error": float(np.max(np.abs(actual - expected))),
        "audit_s": info["independent_acceptance_seconds"]
        + (time.perf_counter() - start),
    }


def simulate(args, log):
    setup = PreparedSetup(path=(args.inputs / "model.dw").resolve())
    m = setup.model
    require(m.shape == (3, 235, 170) and m.active.sum() == 32436, "Grid")
    require(
        len(m.periods) == 259 and sum(len(ts) for _, ts in m.periods) == 1807,
        "Schedule",
    )
    head = m.initial.copy()
    if args.start == "seed":
        with np.load(args.inputs / "steady_seed.npz") as seed:
            head[m.active] = seed["head"][m.active]
    np.save(args.out / "active.npy", m.active)
    nz, ny, nx = m.shape
    options = PROFILES[args.profile].copy()
    if args.independent:
        options["acceptance_mode"] = "independent"
    extra = {} if args.workers == 0 else {"threads": args.workers}
    if args.profile != "defaults":
        extra.update(
            solver="kcycle", formulation="mf6_6_6_2_npf", implementation="fast"
        )
    log.update(
        start=args.start,
        profile=args.profile,
        overrides=options,
        workers_requested=args.workers or None,
        completed_steps=0,
        steady_only=args.steady_only,
        accepted=False,
    )
    previous = None
    head_hash = hashlib.sha256()
    stream_hash = hashlib.sha256()
    with (
        guard(log),
        setup.for_run(routing_backend="device") as reader,
        (args.out / "steps.csv").open("w", newline="") as file,
    ):
        started, cpu = time.perf_counter(), time.process_time()
        with create_solver(
            dim=3,
            backend="rust",
            device="cpu",
            nx=nx,
            ny=ny,
            nz=nz,
            dx=m.dx,
            dy=m.dy,
            **extra,
        ) as solver:
            require(
                type(solver) is RustDarcySolver3D, "Factory did not select native Rust"
            )
            log["workers"] = solver.threads
            log["class"] = type(solver).__qualname__
            defaults = inspect.signature(solver.solve).parameters
            controls = {
                k: options.get(k, defaults[k].default)
                for k in (
                    *PUBLISHED,
                    "max_outer",
                    "npf_final_physical_tolerance",
                    "polish_fraction",
                    "npf_layout",
                    "acceptance_mode",
                )
            }
            log["controls"] = controls
            print(
                "Loaded",
                log["revision"],
                log["binary_sha256"],
                log["workers"],
                controls,
                flush=True,
            )
            for p, (transient, lengths) in enumerate(m.periods):
                if args.steady_only and p:
                    break
                for step, days in enumerate(lengths):
                    tick = time.perf_counter()
                    log["at"] = [p, step]
                    forcing, _ = reader.read(kper=p, kstp=step)
                    (pkg,) = forcing["sfr_packages"]
                    require(
                        len(pkg.network.reaches) == 419
                        and np.all(pkg.reach_status == -1),
                        "Unexpected SFR",
                    )
                    if previous is None:
                        solver.build_from_layers(
                            z_interfaces=m.interfaces,
                            kx_field=m.kx,
                            ky_field=m.ky,
                            kz_field=m.kz,
                            active=m.active,
                            pass_through=m.pass_through,
                            initial_head=head,
                            **forcing,
                        )
                        require(
                            type(solver._native) is native.Engine,
                            "Wrong solver binding",
                        )
                    else:
                        _update_forcing(
                            solver=solver,
                            forcing=forcing,
                            previous=previous,
                            previous_ghb=True,
                        )
                        solver.update_initial_head(initial_head=head)
                    previous = forcing
                    storage = (
                        {"head_prev": head, "dt": float(days), "ss": m.ss, "sy": m.sy}
                        if transient
                        else {}
                    )
                    head, info = solver.solve(
                        transient=transient,
                        unconfined=True,
                        npf_cell_type=m.cell_type,
                        **storage,
                        **options,
                    )
                    # Current solvers resolve omitted controls from the model.
                    resolved = info.get("effective_solver_settings", {})
                    if not log["completed_steps"]:
                        controls.update(resolved)
                    require(
                        all(controls[k] == v for k, v in resolved.items()),
                        "Numerical settings changed during the replay",
                    )
                    require(
                        log["engine_calls"] == log["completed_steps"] + 1,
                        "Expected one Engine call",
                    )
                    require(
                        info["backend"] == "rust"
                        and info["krylov_method"] == "FGMRES"
                        and info["npf_layout"] == "packed"
                        and info["converged"]
                        and info["acceptance_mode"] == controls["acceptance_mode"]
                        and info["independent_audit_performed"] == args.independent,
                        "Unexpected solver path",
                    )
                    require(
                        (
                            info["physical_rms"]
                            <= controls["npf_final_physical_tolerance"]
                            or info["relative_cell_imbalance"]
                            <= controls["npf_final_relative_tolerance"]
                        )
                        and info["head_rms"] <= controls["npf_final_head_tolerance_m"],
                        "Tolerance contract",
                    )
                    values = head[m.active]
                    require(
                        values.dtype == np.float64 and np.max(np.abs(values)) < 1e5,
                        "Active heads",
                    )
                    require(
                        info["streams"].shape[0] == 419
                        and np.isfinite(info["streams"]).all(),
                        "SFR results",
                    )
                    head_hash.update(values.tobytes())
                    stream_hash.update(info["streams"].tobytes())
                    row = {
                        "period": p,
                        "step": step,
                        "dt_days": float(days),
                        "newton": info["outer_iterations"],
                        "fgmres": info["krylov_iterations"],
                        "trials": info["trials"],
                        "linear_relative": info["true_linear_relative"],
                        "relative_imbalance": info["relative_cell_imbalance"],
                        "sfr_gain": float(info["streams"][:, 2].clip(min=0).sum()),
                        "sfr_loss": float(-info["streams"][:, 2].clip(max=0).sum()),
                        **{
                            k: info[k]
                            for k in (
                                "physical_rms",
                                "head_rms",
                                "max_cell_residual",
                                "signed_imbalance",
                                "free_rows",
                                "dry_source_cells",
                                "seeded_cells",
                                "stalled_seeds",
                            )
                            if k in info
                        },
                    }
                    if args.independent:
                        row.update(
                            independent_check(info, pkg, head, m, forcing["bc_mask"])
                        )
                    else:
                        require(
                            info["independent_acceptance"] is None,
                            "Unexpected reference solve",
                        )
                    row.update(
                        native_s=info["seconds"], seconds=time.perf_counter() - tick
                    )
                    if p == step == 0:
                        writer = csv.DictWriter(
                            file, fieldnames=row, lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    if step == (4 if p else 0):
                        np.save(args.out / f"p{p:03}.npy", values)
                        np.save(args.out / f"reach{p:03}.npy", info["streams"][:, 2])
                    elif (
                        args.independent
                        and args.workers == 1
                        and step < len(lengths) - 1
                    ):
                        np.save(args.out / f"t{p:03}_{step}.npy", values)
                    log["completed_steps"] += 1
                np.save(args.out / f"end{p:03}.npy", values)
                if p % 25 == 0 or p == 258:
                    print(
                        "Period",
                        p,
                        "steps",
                        log["completed_steps"],
                        "elapsed",
                        round(time.perf_counter() - started, 3),
                        flush=True,
                    )
        log.update(
            workflow_s=time.perf_counter() - started,
            process_cpu_s=time.process_time() - cpu,
            all_heads=head_hash.hexdigest(),
            all_reaches=stream_hash.hexdigest(),
            accepted=True,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("tree", "wheel", "inputs", "out"):
        cli.add_argument("--" + field, type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=(0, 1, 4), default=0)
    cli.add_argument("--profile", choices=PROFILES, required=True)
    cli.add_argument("--start", choices=("seed", "cold"), required=True)
    cli.add_argument("--independent", action="store_true")
    cli.add_argument("--steady-only", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    log = identify(args.tree, args.wheel)
    try:
        simulate(args, log)
    except (Exception, ForbiddenSolve) as exc:  # noqa: BLE001 - preserve every rejected run
        log.update(error=repr(exc))
        traceback.print_exc()
        return 1
    finally:
        (args.out / "run.json").write_text(
            json.dumps(log, indent=2, allow_nan=False) + "\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
