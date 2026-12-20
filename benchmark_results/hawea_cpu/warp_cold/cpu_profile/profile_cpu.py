# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU-only Hāwea profile. A new measurement requires a fresh output directory."""

import argparse
import csv
import gzip
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from native_samples import Profile

from benchmark_results.hawea_cpu.run_warp_v import WarpDarcySolver3D, iterative_only
from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.mf6_import import _update_forcing
from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.solvers import npf662_fgmres as fg
from DARCY_WARP_PACKAGE.solvers import npf662_newton as newton
from DARCY_WARP_PACKAGE.solvers import npf662_packed as packed

ROOT = Path(newton.__file__).resolve().parents[2] / "benchmark_results"
RUST = ROOT / "rust_cpu/hawea/defaults/dev_defaults_cold_0"
WARP = ROOT / "hawea_cpu/warp_cold/results"
SOURCE = json.loads((WARP / "result.json").read_text())["model_sha256"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def configure(stack, profile, engine, params, record):
    if engine == "rust":
        from benchmark_results.rust_cpu.hawea.audit import native as audit

        sha = digest(Path(audit.native.__file__))
        record["binary_sha256"] = sha
        ref = json.loads((RUST / "result.json").read_text())
        record["same_binary"] = sha == ref["solver"]["binary_sha256"]
        stack.enter_context(audit.guard(record))
        profile.time_method(stack, audit.native.Engine, "solve", "engine")
        solver = stack.enter_context(create_solver(dim=3, backend="rust", **params))
        assert solver.threads == 1 and type(solver) is audit.RustDarcySolver3D
    else:
        import warp as wp

        stack.enter_context(iterative_only())
        solver = stack.enter_context(
            WarpDarcySolver3D(
                **params,
                solver="kcycle",
                formulation="mf6_6_6_2_npf",
                implementation="fast",
            )
        )
        # Coefficient graphs are setup work. Keep their time separate from
        # the conditional Krylov restarts on versions supporting both.
        profile.time_method(stack, fg, "_replay_graph", "graph")
        if hasattr(packed, "_replay_graph"):
            profile.time_method(stack, packed, "_replay_graph", "factor_graph")
        profile.time_method(stack, fg.RestartedFGMRES3D, "solve", "linear")
        for name in ("refresh", "refresh_current_operator", "prepare_arnoldi"):
            profile.time_method(stack, packed.PackedHierarchy, name, "hierarchy")
        for name, phase in [
            ("evaluate", "physics"),
            ("_route_sfr", "streams"),
            ("load", "load"),
            ("accept_trial", "commit"),
            ("final_certificate", "certificate"),
            ("boundary_budget", "budget"),
            ("check_sfr_endpoint", "streams"),
        ]:
            profile.time_method(stack, newton.NPF662Workspace, name, phase)
        record["warp_version"] = wp.__version__
        record["preparation"] = os.environ["DARCYWARP_PREP"]
    return solver


def run(args):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for measurement")
    engine = args.engine
    if engine == "warp":
        # Keep the same host preparation as the full Warp runs, even when
        # the native comparison wheel is importable in this environment.
        os.environ["DARCYWARP_PREP"] = "numpy"
    if os.environ.get("DARCYWARP_CPU_BACKEND", "warp") != "warp":
        raise ValueError("Unset DARCYWARP_CPU_BACKEND")
    path = (args.inputs / "model.dw").resolve()
    assert digest(path) == SOURCE and 1 <= args.periods <= 258
    args.out.mkdir(parents=True, exist_ok=False)
    setup = PreparedSetup(path=path)
    m = setup.model
    assert m.active.sum() == 32436
    source = WARP / "after.csv.gz" if engine == "warp" else RUST / "steps.csv.gz"
    if args.reference_steps is not None:
        source = args.reference_steps
    with gzip.open(source, "rt") as f:
        expected = list(csv.DictReader(f))
    profile = Profile(args.library)
    record = {
        "backend": engine,
        "model_sha256": SOURCE,
        "profiled_periods": args.periods,
    }
    nz, ny, nx = m.shape
    params = {"nx": nx, "ny": ny, "nz": nz, "dx": m.dx, "dy": m.dy, "device": "cpu"}
    heads, flow = hashlib.sha256(), hashlib.sha256()
    rows = []
    with ExitStack() as stack:
        reader = stack.enter_context(setup.for_run(routing_backend="device"))
        solver = configure(stack, profile, engine, params, record)
        if engine == "warp":
            solver._mf6_newton_under_relaxation = m.newton_under_relaxation
        head = m.initial.copy()
        previous = None
        for p, (transient, sequence) in enumerate(m.periods[: args.periods + 1]):
            if p == 1:
                if args.grouped:
                    assert engine == "warp"
                    from grouped import install

                    install(stack, fg)
                    record["grouped_projection"] = True
                profile.start()
            for s, dt in enumerate(sequence):
                with profile.measure("input"):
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
                            pass_through=m.pass_through,
                            initial_head=head,
                            **forcing,
                        )
                        if engine == "rust":
                            from darcywarp_rust.darcywarp_rust import Engine

                            assert type(solver._native) is Engine
                    else:
                        _update_forcing(
                            solver=solver,
                            forcing=forcing,
                            previous=previous,
                            previous_ghb=True,
                        )
                        solver.update_initial_head(initial_head=head)
                    previous = forcing
                options = (
                    {"head_prev": head, "dt": float(dt), "ss": m.ss, "sy": m.sy}
                    if transient
                    else {}
                )
                if engine == "warp":
                    options["npf_final_relative_tolerance"] = 2.0e-6
                with profile.measure("solve"):
                    head, info = solver.solve(
                        unconfined=True,
                        npf_cell_type=m.cell_type,
                        transient=transient,
                        return_info=True,
                        **options,
                    )
                assert (
                    info["converged"]
                    and info["npf_layout"] == "packed"
                    and info["krylov_method"] == "FGMRES"
                )
                if engine == "warp":
                    d = info["device_final_metrics"]
                    q = info["sfr_results"][0].exchange
                    assert (
                        info["sparse_recovery_solves"] == 0
                        and info["multigrid"]["packed_jacobian"]
                    )
                    assert info["controls"]["inner_forcing"] == (
                        1.0e-8 if transient else 1.0e-5
                    )
                    linear = info["linear_history"]
                    assert all(t["converged"] for t in linear)
                    assert info["fgmres_graph_solves"] == (
                        len(linear) if transient else 0
                    )
                else:
                    d = info
                    q = info["streams"][:, 2]
                    assert (
                        info["backend"] == "rust"
                        and info["acceptance_mode"] == "native"
                    )
                    assert (
                        info["effective_solver_settings"]["linear_tolerance"] == 1.0e-5
                    )
                ref = expected[len(rows)]
                assert (int(ref["period"]), int(ref["step"])) == (p, s)
                for key, field in [
                    ("newton", "outer_iterations"),
                    ("fgmres", "krylov_iterations"),
                ]:
                    assert int(ref[key]) == info[field], (
                        p,
                        s,
                        key,
                        info[field],
                        ref[key],
                    )
                assert d["relative_cell_imbalance"] == float(ref["relative_imbalance"]), (
                    p, s, d["relative_cell_imbalance"], ref["relative_imbalance"]
                )
                assert d["relative_cell_imbalance"] <= 2.0e-6
                heads.update(head[m.active].tobytes())
                flow.update(np.ascontiguousarray(q).tobytes())
                row = {
                    "period": p,
                    "step": s,
                    "newton": info["outer_iterations"],
                    "fgmres": info["krylov_iterations"],
                    "graph_solves": info.get("fgmres_graph_solves", 0),
                }
                rows.append(row)
            print(p, rows[-1], flush=True)
        stats, samples = profile.stop(engine)
    if engine == "rust":
        assert record["engine_calls"] == len(rows) and record["forbidden_calls"] == 0
    record.update(stats)
    record.update(
        {
            "initial_head": "model.initial",
            "steady_excluded": rows[0],
            "profiled_steps": len(rows) - 1,
            "heads_sha256_including_steady": heads.hexdigest(),
            "flow_sha256_including_steady": flow.hexdigest(),
            "matched_saved_iterations_and_imbalance": len(rows),
            "newton": sum(r["newton"] for r in rows[1:]),
            "fgmres": sum(r["fgmres"] for r in rows[1:]),
        }
    )
    with (args.out / "samples.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(("phase", "thread", "module", "symbol", "samples"))
        for key, n in samples.most_common():
            w.writerow((*key, n))
    (args.out / "profile.json").write_text(
        json.dumps(record, indent=2, default=str) + "\n"
    )
    print(record, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("engine", choices=["rust", "warp"])
    cli.add_argument("--grouped", action="store_true")
    cli.add_argument("--reference-steps", type=Path,
                     help="Compare to this revision's own complete steps.csv.gz")
    cli.add_argument("--periods", type=int, default=20)
    for field in ("inputs", "out", "library"):
        cli.add_argument("--" + field, type=Path, required=True)
    run(cli.parse_args())
