# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the ORC Hāwea baseline in the native Rust 3-D solver.

Use a DarcyWarp checkout and matching extension with prescribed-stage support.
Adapted from the Hāwea runner at Lincoln-Environmental/DarcyWarp 639612f.
Use --independent to check groundwater and reaches at each step.
The default uses the original heads and checks the audited cold replay.
Use --seeded to repeat the historical pilot experiment. Use --reference
DIR to compare against a new independent run on the same machine.
"""

import argparse
import csv
import gzip
import hashlib
import json
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.mf6_import import _update_forcing
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup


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


def check_step(info, pkg, head, active, fixed):
    """Check native diagnostics and independently route the original reaches."""
    audit = info["independent_acceptance"]
    if not (
        info["backend"] == "rust"
        and info["converged"]
        and info["krylov_method"] == "FGMRES"
        and audit["independent_accepted"]
    ):
        raise RuntimeError("A step failed native or independent acceptance")
    if not np.isfinite(head[active]).all() or abs(head[active]).max() >= 1e5:
        raise ValueError("Invalid active head")
    route = pkg.evaluate(head=head, active=active, fixed=fixed)
    expected = np.column_stack(
        (route.depth, route.outflow, route.exchange, route.upstream)
    )
    actual = info["streams"][:, :4]
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-7, equal_nan=False)
    return float(np.max(abs(actual[:, 2] - route.exchange)))


def legacy_seeds(model, forcing, initial):
    """Reconstruct the old guess adjustment without changing the solver input."""
    if forcing.get("R_field") is not None:
        raise ValueError("Expected Hāwea recharge in the cell RHS")
    source = forcing["rhs"].copy()
    for cell, rate in forcing["wel_entries"]:
        source[cell] += rate
    bottom = model.interfaces[1:]
    thickness = model.interfaces[:-1] - bottom
    dry = (
        model.active
        & ~forcing["bc_mask"].astype(bool)
        & (model.cell_type != 0)
        & (source > 0)
        & (initial <= bottom + 1e-6 * thickness)
    )
    lift = bottom[dry] + 0.01 * thickness[dry] - initial[dry]
    return {
        "dry_source_cells": lift.size,
        "seeded_cells": lift.size,
        "stalled_seeds": 0,
        "mean_lift_m": float(lift.mean()) if lift.size else 0.0,
        "max_lift_m": float(lift.max(initial=0.0)),
        "recharge_m3_day": float(forcing["rhs"].sum()),
    }


def head_digest(run):
    """Fingerprint the active mask and 518 ordered, little-endian head vectors."""
    mask = np.load(run / "active.npy")
    if mask.shape != (3, 235, 170) or mask.sum() != 32436:
        raise ValueError("Unexpected active grid")
    digest = hashlib.sha256(mask.astype(bool).tobytes())
    for p in range(259):
        for stem in ("p", "end"):
            head = np.load(run / f"{stem}{p:03}.npy")
            if head.shape != (32436,) or not np.isfinite(head).all():
                raise ValueError(f"Invalid head vector at {stem}{p:03}")
            digest.update(head.astype("<f8", copy=False).tobytes())
    return digest.hexdigest()


def verify_replay(out, reference=None, *, legacy=False, seeded=False):
    """Compare only after the final step. No archive value enters the solve."""
    cold_archive = reference is None and not seeded
    if cold_archive:
        archive = (
            Path(__file__).with_name("audit")
            / "results"
            / "dev_published_cold_1_checked"
        )
        audit = json.loads((archive / "result.json").read_text())
        if audit["diagnostics"]["independently_accepted"] != 1807:
            raise ValueError("Incomplete independent cold-start reference")
        expected_heads = audit["head_sha256"]
        records = archive / "steps.csv.gz"
    elif reference is None:
        archive = Path(__file__).with_name("warm_start")
        records = archive / "after_steps.csv"
        expected_heads = json.loads((archive / "comparison.json").read_text())["after"][
            "head_sha256"
        ]
    else:
        records = reference / "steps.csv"
        expected_heads = head_digest(reference)
    with (
        gzip.open(records, "rt") if cold_archive else records.open() as ref,
        (out / "steps.csv").open() as test,
    ):
        expected, actual = list(csv.DictReader(ref)), list(csv.DictReader(test))
    if len(expected) != 1807 or len(actual) != 1807:
        raise ValueError("Incomplete Hāwea replay")
    fields = (
        "period",
        "step",
        "dt_days",
        "newton",
        "fgmres",
        "trials",
        "linear_relative",
        "relative_imbalance",
    )
    if not legacy:  # The archived baseline wheel predates seed diagnostics.
        fields += ("dry_source_cells", "seeded_cells", "stalled_seeds")
    for a, b in zip(expected, actual, strict=True):
        checked = cold_archive or a["independent_accepted"] == "True"
        if not checked or b["native_accepted"] != "True":
            raise ValueError("Unaccepted step in reference or replay")
        for field in fields:
            if float(a[field]) != float(b[field]):
                raise ValueError(
                    f"Replay differs at period {a['period']} step {a['step']} in {field}"
                )
    if head_digest(out) != expected_heads:
        raise ValueError("Replay differs from independently verified heads")
    return {"matching_steps": len(actual), "matching_head_vectors": 2 * 259}


def run(
    inputs,
    out,
    threads=None,
    independent=False,
    *,
    reference=None,
    seeded=False,
    legacy=False,
    all_heads=False,
):
    if legacy and not independent:
        raise ValueError("Measure legacy lifts in independent mode only")
    setup = PreparedSetup(path=(inputs / "model.dw").resolve())
    m = setup.model
    assert m.shape == (3, 235, 170) and m.active.sum() == 32436
    assert len(m.periods) == 259 and sum(len(x[1]) for x in m.periods) == 1807
    head = m.initial.copy()
    seeded = seeded or legacy
    if seeded:
        with np.load(inputs / "steady_seed.npz") as seed:
            head[m.active] = seed["head"][m.active]
    # Old wheels predate automatic selection. Keep the original comparison
    # reproducible without supplying benchmark overrides to current solves.
    constructor = {} if threads is None else {"threads": threads}
    options = {}
    if legacy:
        constructor["device"] = "cpu"
        options.update(
            npf_krylov_method="fgmres",
            linear_tolerance=1e-5,
            krylov_restart=40,
            max_cycles=1500,
            npf_final_relative_tolerance=2e-6,
            npf_final_head_tolerance_m=1e-6,
        )
    if independent:
        options["acceptance_mode"] = "independent"
    out.mkdir(exist_ok=False, parents=True)
    np.save(out / "active.npy", m.active)
    nz, ny, nx = m.shape
    previous = None
    start = time.perf_counter()
    cpu = time.process_time()
    with (
        iterative_only(),
        setup.for_run(routing_backend="device") as reader,
        create_solver(
            dim=3,
            backend="rust",
            nz=nz,
            ny=ny,
            nx=nx,
            dx=m.dx,
            dy=m.dy,
            **constructor,
        ) as solver,
        (out / "steps.csv").open("w", newline="") as log,
    ):
        for p, (transient, lengths) in enumerate(m.periods):
            for s, dt in enumerate(lengths):
                t = time.perf_counter()
                forcing, _ = reader.read(kper=p, kstp=s)
                (pkg,) = forcing["sfr_packages"]
                assert len(pkg.network.reaches) == 419 and np.all(
                    pkg.reach_status == -1
                )
                if previous is None:
                    solver.build_from_layers(
                        z_interfaces=m.interfaces,
                        kx_field=m.kx,
                        ky_field=m.ky,
                        kz_field=m.kz,
                        active=m.active,
                        initial_head=head,
                        pass_through=m.pass_through,
                        **forcing,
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
                    {"dt": float(dt), "head_prev": head, "ss": m.ss, "sy": m.sy}
                    if transient
                    else {}
                )
                if legacy:
                    seeds = legacy_seeds(m, forcing, head)
                head, info = solver.solve(
                    unconfined=True,
                    npf_cell_type=m.cell_type,
                    transient=transient,
                    **options,
                    **storage,
                )
                if legacy:
                    if "seeded_cells" in info:
                        raise ValueError("Use --legacy only with the original release")
                else:
                    seeds = {
                        k: info[k]
                        for k in ("dry_source_cells", "seeded_cells", "stalled_seeds")
                    }
                row = {
                    "period": p,
                    "step": s,
                    "dt_days": float(dt),
                    "newton": info["outer_iterations"],
                    "fgmres": info["krylov_iterations"],
                    "trials": info["trials"],
                    **seeds,
                    "linear_relative": info["true_linear_relative"],
                    "relative_imbalance": info["relative_cell_imbalance"],
                }
                if not independent:
                    if not (
                        info["backend"] == "rust"
                        and info["converged"]
                        and info["krylov_method"] == "FGMRES"
                        and info["acceptance_mode"] == "native"
                        and not info["independent_audit_performed"]
                        and info["independent_acceptance"] is None
                        and np.isfinite(head[m.active]).all()
                        and abs(head[m.active]).max() < 1e5
                    ):
                        raise RuntimeError("Invalid native replay step")
                    row["native_accepted"] = True
                else:
                    check_start = time.perf_counter()
                    error = check_step(info, pkg, head, m.active, forcing["bc_mask"])
                    audit = info["independent_acceptance"]
                    row.update(
                        verification_s=info["independent_acceptance_seconds"]
                        + (time.perf_counter() - check_start),
                        audit_imbalance=audit["relative_cell_imbalance"],
                        head_residual_m=audit["acceptance_head_residual_rms"],
                        independent_accepted=audit["independent_accepted"],
                        max_exchange_error_m3_day=error,
                    )
                row.update(native_s=info["seconds"], seconds=time.perf_counter() - t)
                if p == s == 0:
                    writer = csv.DictWriter(log, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                log.flush()
                if s == (4 if p else 0):
                    np.save(out / f"p{p:03}.npy", head[m.active])
                elif all_heads and s != len(lengths) - 1:
                    np.save(out / f"t{p:03}_{s}.npy", head[m.active])
            np.save(out / f"end{p:03}.npy", head[m.active])
            print(p, round(time.perf_counter() - start, 3), row, flush=True)
    settings = info.get("effective_solver_settings", options)
    summary = {
        "elapsed_s": time.perf_counter() - start,
        "process_cpu_s": time.process_time() - cpu,
        "backend": "rust",
        "threads": solver.threads,
        "start": "seed" if seeded else "cold",
        "method": "FGMRES",
        "linear_tolerance": settings["linear_tolerance"],
        "controls": settings,
        "acceptance_mode": "independent" if independent else "native",
    }
    if not independent:
        started = time.perf_counter()
        summary.update(verify_replay(out, reference, seeded=seeded))
        summary["post_run_check_s"] = time.perf_counter() - started
    (out / "rust.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("dw_output/rust"))
    parser.add_argument("--threads", type=int, help="Override the Rust worker count")
    parser.add_argument(
        "--seeded", action="store_true", help="Start from steady_seed.npz"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--reference", type=Path, help="Independent output for exact replay"
    )
    mode.add_argument(
        "--independent",
        action="store_true",
        help="Independently validate groundwater and reaches after every solve",
    )
    parser.add_argument(
        "--legacy", action="store_true", help="Measure lifts with the pre-change wheel"
    )
    parser.add_argument(
        "--all-heads",
        action="store_true",
        help="Also save the intermediate steps for comparison",
    )
    args = parser.parse_args()
    run(
        args.inputs,
        args.out,
        args.threads,
        args.independent,
        reference=args.reference,
        seeded=args.seeded,
        legacy=args.legacy,
        all_heads=args.all_heads,
    )
