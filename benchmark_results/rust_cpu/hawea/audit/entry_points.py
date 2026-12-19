# SPDX-License-Identifier: AGPL-3.0-or-later
"""Observe actual engine and development-kernel dispatch, including both import formats."""

import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp
from darcywarp_rust import Engine
from test_mf6_import import make_simulation

import DARCY_WARP_PACKAGE as dw
from DARCY_WARP_PACKAGE import factory
from DARCY_WARP_PACKAGE._rust.dispatch import _cpu_class
from DARCY_WARP_PACKAGE._rust.runtime import Command
from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup
from DARCY_WARP_PACKAGE.solvers.rust_cpu import RustDarcySolver3D
from examples.integrated_hydrology import experiment


def identity(solver):
    cls = type(solver)
    return {
        "type": f"{cls.__module__}.{cls.__qualname__}",
        "engine_class": cls is RustDarcySolver3D,
        "kernel_backend": getattr(solver, "kernel_backend", None),
        "workers": getattr(solver, "threads", None),
    }


def probe(label, fn):
    # Dynamic subclasses capture the methods that were installed at their
    # creation. Rebuild so each counter observes only the current example.
    _cpu_class.cache_clear()
    record = {
        "case": label,
        "engine": 0,
        "warp_driver": 0,
        "rust_kernel_commands": 0,
        "warp_kernels": 0,
    }

    def count(owner, name, field):
        method = getattr(owner, name)

        def invoke(*args, **kwargs):
            record[field] += 1
            return method(*args, **kwargs)

        return patch.object(owner, name, invoke)

    try:
        with (
            count(Engine, "solve", "engine"),
            count(dw.WarpDarcySolver3D, "solve", "warp_driver"),
            count(Command, "launch", "rust_kernel_commands"),
            count(wp, "launch", "warp_kernels"),
        ):
            record.update(fn())
    except (
        TypeError,
        ValueError,
        RuntimeError,
        ImportError,
        NotImplementedError,
    ) as exc:
        record["error"] = str(exc)
    print(record, flush=True)
    return record


def main():
    records = []

    def test(label, fn):
        records.append(probe(label, fn))

    dims = {"nx": 3, "ny": 1, "nz": 1, "dx": 1.0}
    cpu = {"dim": 3, "device": "cpu", **dims}
    layered = {"formulation": "mf6_6_6_2_npf", "implementation": "fast"}
    shape = (1, 1, 3)
    ones = np.ones(shape)
    z = np.stack([ones[0], np.zeros_like(ones[0])])
    data = {
        "active": ones,
        "bc_mask": np.array([1, 0, 1]).reshape(shape),
        "bc_values": np.array([1.0, 0.0, 0.0]).reshape(shape),
        "initial_head": 0.4 * ones,
        "z_interfaces": z,
    }
    model = dw.Model3DInputs(kx=ones, ky=ones, kz=ones, dx=1.0, dy=1.0, **data)

    def flow(solver, how="steady", built=False):
        out = identity(solver)
        with solver:
            if not built:
                solver.build_from_layers(
                    kx_field=ones, ky_field=ones, kz_field=ones, **data
                )
            if how in ("batch", "checked"):
                h, info = solver.solve_transient_npf(
                    dt=[1.0, 2.0],
                    head_prev=0.4 * ones,
                    ss=0.1,
                    sy=0.0,
                    **({"acceptance_mode": "independent"} if how == "checked" else {}),
                )
                out["accepted_steps"] = info["accepted_steps"]
                detail = info["periods"][-1]
            else:
                transient = (
                    {"transient": True, "dt": 1.0, "ss": 0.1, "head_prev": 0.4 * ones}
                    if how == "transient"
                    else {}
                )
                h, detail = solver.solve(return_info=True, **transient)
            out.update(
                head=float(h.reshape(-1, 3)[-1, 1]),
                acceptance=detail.get("acceptance_mode"),
                reported_backend=detail.get("backend"),
                converged=bool(detail["converged"]),
            )
        return out

    def factory_call(backend, how="steady", **opts):
        return flow(dw.create_solver(**cpu, backend=backend, **opts), how)

    def construct(**opts):
        with dw.create_solver(**opts) as s:
            return identity(s)

    for mode in ("steady", "transient", "batch", "checked"):
        test("rust_" + mode, lambda mode=mode: factory_call("rust", mode))
    test("explicit_layered_rust", lambda: factory_call("rust", dz=1.0, **layered))
    test("rust_without_cpu", lambda: construct(dim=3, backend="rust", **dims))
    test("explicit_native_class", lambda: flow(RustDarcySolver3D(**dims)))
    with patch.dict(sys.modules, {"darcywarp_rust": None}):
        test(
            "rust_without_extension",
            lambda: construct(**cpu, backend="rust", threads=1),
        )
    test("cpu_unspecified_backend", lambda: construct(**cpu, dz=1.0))
    test("default_layered", lambda: flow(dw.create_solver(**cpu, dz=1.0, **layered)))
    test("explicit_warp", lambda: factory_call("warp", dz=1.0, **layered))
    test("development", lambda: factory_call("rust-dev", dz=1.0, **layered))
    test("development_implicit", lambda: construct(**cpu, backend="rust-dev", dz=1.0))
    test(
        "legacy", lambda: construct(**cpu, backend="rust", dz=1.0, formulation="legacy")
    )
    test(
        "classic",
        lambda: construct(**cpu, backend="rust", dz=1.0, implementation="classic"),
    )
    test(
        "chebyshev",
        lambda: construct(**cpu, backend="rust", dz=1.0, solver="chebyshev"),
    )
    test(
        "uppercase_kcycle",
        lambda: factory_call("rust", solver="KCYCLE", dz=1.0, **layered),
    )
    test(
        "warp_class",
        lambda: flow(dw.WarpDarcySolver3D(**dims, device="cpu", **layered)),
    )
    test("inputs", lambda: flow(model.build_solver(device="cpu"), built=True))
    test(
        "inputs_backend_rust",
        lambda: flow(model.build_solver(device="cpu", backend="rust"), built=True),
    )
    with dw.rust_cpu(threads=1):
        test("scoped_default", lambda: flow(dw.create_solver(**cpu, dz=1.0, **layered)))
        test("scoped_rust", lambda: factory_call("rust"))
        test("scoped_explicit_warp", lambda: factory_call("warp", dz=1.0, **layered))
    test(
        "2d_rust",
        lambda: construct(dim=2, nx=5, ny=5, dx=1.0, device="cpu", backend="rust"),
    )
    test(
        "2d_rust_dev",
        lambda: construct(dim=2, nx=5, ny=5, dx=1.0, device="cpu", backend="rust-dev"),
    )
    test(
        "unforced_width",
        lambda: construct(
            dim=3, nx=170, ny=235, nz=3, dx=1.0, device="cpu", backend="rust"
        ),
    )

    def integrated():
        session = experiment(backend="rust")
        details = identity(session._native_flow.model)
        details["integrated_steps"] = sum(1 for _ in session.run())
        return details

    test("integrated", integrated)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw = tmp / "raw"
        make_simulation(raw)
        setup = tmp / "prepared.dw"
        prepare_mf6_setup(model_directory=raw, setup_file=setup)

        def imported(source, folder, **options):
            report = run_mf6_model(
                source, tmp / folder, device="cpu", verbose=False, **options
            )
            return {"accepted_steps": report["accepted_steps"]}

        test("mf6_raw", lambda: imported(raw, "raw_out"))
        test("mf6_prepared", lambda: imported(setup, "prepared_out"))
        test("mf6_rust_keyword", lambda: imported(setup, "backend", backend="rust"))
        test(
            "mf6_rust_option",
            lambda: imported(setup, "opt", solver_options={"backend": "rust"}),
        )
    result = {
        "env": os.environ.get("DARCYWARP_CPU_BACKEND"),
        "global_float": os.environ.get("DARCY_FLOAT"),
        "same_factory": dw.create_solver is factory.create_solver,
        "cases": records,
    }
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
