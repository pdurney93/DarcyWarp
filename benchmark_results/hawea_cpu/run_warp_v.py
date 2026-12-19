# SPDX-License-Identifier: AGPL-3.0-or-later
"""Time continuous Warp CPU flow with the original Hāwea SIMPLE stream network."""

import argparse
import csv
import json
import os
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from DARCY_WARP_PACKAGE.mf6_import import _update_forcing
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D


class DirectRejected(BaseException):
    """Unwind a whole trial even when a solver catches RuntimeError."""


def _reject_direct(*args, **kwargs):
    raise DirectRejected("Sparse direct solver is disabled")


@contextmanager
def iterative_only():
    """Guard the standalone benchmark process and restore functions on exit."""
    import scipy.sparse.linalg as sla
    from scipy.sparse.linalg._dsolve import _superlu

    from DARCY_WARP_PACKAGE.solvers import npf662_newton

    with ExitStack() as stack:
        for module, names in (
            (sla, ("splu", "spsolve", "spilu", "factorized")),
            (_superlu, ("gstrf", "gssv", "gstrs", "gssvx")),
            (npf662_newton, ("assign_sparse_correction",)),
        ):
            for name in names:
                if hasattr(module, name):
                    stack.enter_context(patch.object(module, name, _reject_direct))
        yield


def run(inputs, out, profile, stop, independent):
    if os.environ.get("DARCYWARP_CPU_BACKEND", "warp") != "warp":
        raise ValueError("Set DARCYWARP_CPU_BACKEND=warp for this timing")
    setup = PreparedSetup(path=(inputs / "model.dw").resolve())
    m = setup.model
    assert (
        m.shape == (3, 235, 170)
        and m.active.sum() == 32436
        and sum(len(x[1]) for x in m.periods) == 1807
    )
    with np.load(inputs / "steady_seed.npz") as seed:
        head = np.where(m.active, seed["head"], m.initial)
    out.mkdir(exist_ok=False, parents=True)
    np.save(out / "active.npy", m.active)
    prev = None
    nz, ny, nx = m.shape
    start = time.perf_counter()
    cpu = time.process_time()
    with (
        iterative_only(),
        setup.for_run(routing_backend="device") as reader,
        WarpDarcySolver3D(
            nx=nx,
            ny=ny,
            nz=nz,
            dx=m.dx,
            dy=m.dy,
            device="cpu",
            solver="kcycle",
            formulation="mf6_6_6_2_npf",
            implementation="fast",
        ) as solver,
        (out / "steps.csv").open("w", newline="") as log,
    ):
        solver._mf6_newton_under_relaxation = m.newton_under_relaxation
        for p, (transient, lengths) in enumerate(m.periods):
            for s, dt in enumerate(lengths):
                t = time.perf_counter()
                f, _ = reader.read(kper=p, kstp=s)
                (pkg,) = f["sfr_packages"]
                assert (
                    len(pkg.network.reaches) == 419
                    and np.all(pkg.reach_status == -1)
                    and pkg.storage_weight is None
                )
                if prev is None:
                    solver.build_from_layers(
                        z_interfaces=m.interfaces,
                        kx_field=m.kx,
                        ky_field=m.ky,
                        kz_field=m.kz,
                        active=m.active,
                        initial_head=head,
                        pass_through=m.pass_through,
                        **f,
                    )
                else:
                    _update_forcing(
                        solver=solver, forcing=f, previous=prev, previous_ghb=True
                    )
                    solver.update_initial_head(initial_head=head)
                kw = (
                    {"dt": float(dt), "head_prev": head, "ss": m.ss, "sy": m.sy}
                    if transient
                    else {}
                )
                try:
                    result, info = solver.solve(
                        unconfined=True,
                        npf_cell_type=m.cell_type,
                        transient=transient,
                        npf_final_relative_tolerance=2e-6,
                        **({"acceptance_mode": "independent"} if independent else {}),
                        return_info=True,
                        **({"npf_layout": "packed"} if profile == "packed" else {}),
                        **kw,
                    )
                except DirectRejected:
                    print(
                        "Blocked direct recovery",
                        p,
                        s,
                        time.perf_counter() - start,
                        flush=True,
                    )
                    raise
                grid = info["multigrid"]
                cycle = grid.get("cycle_kind", grid["controls"].get("cycle_kind"))
                if p == s == 0 or not info["converged"]:
                    print(
                        "step",
                        p,
                        s,
                        info["npf_layout"],
                        info["layout_reason"],
                        cycle,
                        info["controls"]["inner_forcing"],
                        info["stop_reason"],
                        info["krylov_iterations"],
                        grid["coefficient_state"],
                        flush=True,
                    )
                if not info["converged"]:
                    raise RuntimeError(
                        (p, s, info["stop_reason"], info["device_final_metrics"])
                    )
                audit = info.get("independent_acceptance") if independent else None
                if independent:
                    assert (
                        info["independent_audit_performed"]
                        and audit["independent_accepted"]
                    )
                    assert len(audit["sfr_independent_verification"]) == 1
                    assert audit["sfr_independent_verification"][0]["accepted"]
                else:
                    assert (
                        info["acceptance_mode"] == "device"
                        and not info["independent_audit_performed"]
                    )
                assert info["krylov_method"].lower() == "fgmres" and cycle == "v"
                assert (
                    info["sparse_recovery_solves"] == 0
                    and not info["sparse_recovery_backends"]
                )
                assert grid["applications"] > 0 and info["krylov_iterations"] > 0
                assert info["npf_layout"] == "packed"
                assert (
                    np.isfinite(result[m.active]).all()
                    and abs(result[m.active]).max() < 1e5
                )
                d = info["device_final_metrics"]
                row = {
                    "period": p,
                    "step": s,
                    "dt_days": float(dt),
                    "layout": info["npf_layout"],
                    "cycle": cycle,
                    "coefficients": grid["coefficient_state"],
                    "inner_forcing": info["controls"]["inner_forcing"],
                    "newton": info["outer_iterations"],
                    "fgmres": info["krylov_iterations"],
                    "mg_applications": grid["applications"],
                    "backtracks": info["nonlinear_backtracks"],
                    "sparse_solves": info["sparse_recovery_solves"],
                    "independent_accepted": audit["independent_accepted"]
                    if independent
                    else None,
                    "relative_imbalance": d["relative_cell_imbalance"],
                    "audit_imbalance": audit["relative_cell_imbalance"]
                    if independent
                    else None,
                    "head_residual_m": d["acceptance_head_residual_rms"],
                    "audit_s": info["independent_acceptance_seconds"],
                    "seconds": time.perf_counter() - t,
                }
                if p == s == 0:
                    writer = csv.DictWriter(log, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                log.flush()
                head, prev = result, f
                if s == (4 if p else 0):
                    np.save(out / f"p{p:03}.npy", head[m.active])
            np.save(out / f"end{p:03}.npy", head[m.active])
            print(p, round(time.perf_counter() - start, 3), row, flush=True)
            if p == stop:
                break
    summary = {
        "elapsed_s": time.perf_counter() - start,
        "process_cpu_s": time.process_time() - cpu,
        "backend": "warp",
        "profile": profile,
        "acceptance_mode": "independent" if independent else "device",
        "periods": p + 1,
        "method": "FGMRES",
        "cycle": "v",
    }
    (out / "warp.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("dw_output/warp_v"))
    parser.add_argument("--profile", choices=["auto", "packed"], default="auto")
    parser.add_argument("--stop", type=int, default=258)
    parser.add_argument(
        "--independent",
        action="store_true",
        help="Also check groundwater and streams on the host every step",
    )
    args = parser.parse_args()
    run(args.inputs, args.out, args.profile, args.stop, args.independent)
