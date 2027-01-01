# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise implicit solver choices and explicit overrides on CPU."""

from types import SimpleNamespace

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver, rust_cpu
from DARCY_WARP_PACKAGE.mf6_import import _import_solver_options
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
from working_tests.benchmark_npf_packed import build


def test_thread_precedence(monkeypatch):
    native = pytest.importorskip("darcywarp_rust")
    monkeypatch.delenv("DARCYWARP_CPU_THREADS", raising=False)
    assert native.DEFAULT_WORKERS == 1
    for size in (10, 250, 1000):
        with create_solver(dim=2, backend="rust", nx=size, ny=size, dx=1.0) as m:
            assert m.threads == 1
    args = {"dim": 3, "backend": "rust", "nx": 170, "ny": 235, "nz": 3, "dx": 1.0}
    with create_solver(**args) as m:
        assert m.threads == 1 and m.device == "cpu"
    with pytest.raises(ValueError, match="device"):
        create_solver(**args, device="cuda:0")
    monkeypatch.setenv("DARCYWARP_CPU_THREADS", "2")
    with create_solver(**args) as m:
        assert m.threads == 2
    with rust_cpu(threads=3):
        with create_solver(**args) as m:
            assert m.threads == 3
        with create_solver(**args, threads=4) as m:
            assert m.threads == 4
    monkeypatch.setenv("DARCYWARP_CPU_THREADS", "0")
    with pytest.raises(ValueError, match="DARCYWARP_CPU_THREADS"):
        create_solver(**args)


def test_mixed_layers_default_packed_and_explicit_dense():
    model, _, free, _, _, _, z = build((4, 48, 64), 0.65, "cpu")
    controls = {
        "unconfined": True,
        "npf_cell_type": (z == 0).astype(int),
        "acceptance_mode": "independent",
        "npf_profile": "strict",
        "npf_final_relative_tolerance": 1.0e-10,
        "npf_newton_controls": NPF662NewtonControls(inner_forcing=0.01),
    }
    with model:
        h, info = model.solve(**controls)
        assert info["npf_layout"] == "packed" and info["multigrid"]["cycle_kind"] == "v"
        assert info["independent_acceptance"]["independent_accepted"]
        for cycle in ("k", "v"):
            x, dense = model.solve(
                **controls, npf_kcycle_controls=NPF662KCycleControls(cycle_kind=cycle)
            )
            assert dense["npf_layout"] == "dense"
            assert dense["multigrid"]["controls"]["cycle_kind"] == cycle
            assert f"{cycle.upper()}-cycle" in dense["preconditioner"]
            assert dense["independent_acceptance"]["independent_accepted"]
            np.testing.assert_allclose(h[free], x[free], rtol=0, atol=1e-7)


def test_import_defaults_are_limited_to_eligible_cpu_models():
    shape = (4, 48, 64)
    m = SimpleNamespace(
        shape=shape,
        active=np.ones(shape, bool),
        cell_type=np.ones(shape, np.int32),
        periods=((False, 1.0),),
        packages=(),
        pass_through=None,
    )

    def options(device="cpu", precision="float64", **overrides):
        return _import_solver_options(
            model=m,
            device=device,
            precision=precision,
            solver_options={"npf_newton_controls": NPF662NewtonControls(), **overrides},
        )[1]

    assert options()["npf_layout"] == "auto"
    assert options(npf_layout="dense")["npf_layout"] == "dense"
    assert options(npf_cycle_kind="k")["npf_kcycle_controls"].cycle_kind == "k"
    assert options(device="cuda:0").get("npf_layout", "dense") == "dense"
    assert options(precision="mixed_fast").get("npf_layout", "dense") == "dense"
    m.periods = ((True, 1.0),)
    assert options()["npf_layout"] == "auto"
    m.cell_type.fill(0)
    assert options()["npf_layout"] == "auto"
    m.periods = ((False, 1.0),)
    assert options()["npf_layout"] == "auto"
    m.pass_through = np.ones(shape, bool)
    assert options()["npf_layout"] == "auto"


@pytest.mark.parametrize("convertible", [False, True])
def test_packed_history_keeps_layout_when_storage_changes(convertible):
    model, _, free, old, _, _, z = build((4, 48, 64), 0.65, "cpu")
    steps = [1.0, 7.0, 30.0]
    factors = [1.0, -5.0, 3.0]
    options = {
        "unconfined": convertible,
        "npf_cell_type": (z == 0) * int(convertible),
        "acceptance_mode": "independent",
        "npf_profile": "strict",
        "npf_final_relative_tolerance": 1.0e-10,
        "npf_newton_controls": NPF662NewtonControls(
            inner_forcing=0.01 if convertible else 1.0e-7
        ),
        "ss": 1.0e-5,
        "sy": 0.15 if convertible else 0.0,
    }
    with model:
        heads, history = model.solve_transient_npf(
            dt=steps, head_prev=old, source_factors=factors, **options
        )
        assert len(history["periods"]) == len(steps)
        for step in history["periods"]:
            assert step["converged"] and step["npf_layout"] == "packed"
            assert step["independent_acceptance"]["independent_accepted"]
        previous = old
        for i, (dt, factor) in enumerate(zip(steps, factors)):
            model.update_initial_head(initial_head=previous)
            model.update_rhs(rhs=np.where(free & (z == 0), 0.0002 * factor, 0.0))
            previous, info = model.solve(
                transient=True, head_prev=previous, dt=dt, npf_layout="dense", **options
            )
            assert info["converged"] and info["npf_layout"] == "dense"
            np.testing.assert_allclose(
                previous[free], heads[i][free], atol=1e-7, rtol=0.0
            )


def test_multilayer_confined_default_and_overrides():
    model, _, free, _, _, _, _ = build((4, 48, 64), 0.65, "cpu")
    options = {
        "acceptance_mode": "independent",
        "npf_profile": "strict",
        "npf_final_relative_tolerance": 1.0e-10,
        "npf_newton_controls": NPF662NewtonControls(inner_forcing=1.0e-7),
    }
    with model:
        head, info = model.solve(**options)
        assert info["converged"] and info["npf_layout"] == "packed"
        assert info["multigrid"]["cycle_kind"] == "v"
        dense, other = model.solve(npf_layout="dense", **options)
        assert other["converged"] and other["npf_layout"] == "dense"
        np.testing.assert_allclose(head[free], dense[free], atol=1.0e-7, rtol=0.0)


@pytest.mark.parametrize("backend", ["warp", "rust"])
def test_multilayer_history_storage_derivative(backend):
    """Differentiate the final heads through all three previous-state terms."""
    from functools import partial

    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
    from DARCY_WARP_PACKAGE.solvers.rust_cpu import RustDarcySolver3D

    shape = (4, 48, 64)
    options = (
        {"solver_class": partial(RustDarcySolver3D, threads=4)}
        if backend == "rust"
        else {}
    )
    model, _, free, h0, _, _, z = build(shape, 0.65, "cpu", **options)
    rng = np.random.default_rng(880)
    seed = rng.normal(size=shape) * free
    dss = rng.normal(size=shape) * free * 1.0e-6
    dsy = rng.normal(size=shape) * free * (z == 0) * 0.01
    dh0 = rng.normal(size=shape) * free * 0.02
    schedule = [(1.0, 0.0002), (7.0, -0.001), (30.0, 0.0006)]
    controls = (
        {}
        if backend == "rust"
        else {"npf_newton_controls": NPF662NewtonControls(inner_forcing=0.01)}
    )

    def integrate(scale):
        previous = h0 + scale * dh0
        saved = []
        for dt, rate in schedule:
            model.update_initial_head(initial_head=previous)
            model.update_rhs(rhs=np.where(free & (z == 0), rate, 0.0))
            head, info = model.solve(
                transient=True,
                dt=dt,
                head_prev=previous,
                ss=1.0e-5 + scale * dss,
                sy=0.15 + scale * dsy,
                unconfined=True,
                npf_cell_type=(z == 0).astype(int),
                acceptance_mode="independent",
                npf_final_relative_tolerance=1.0e-10,
                **controls,
            )
            assert info["converged"] and info["npf_layout"] == "packed"
            saved.append(previous)
            previous = head
        return np.vdot(seed[free], head[free]), saved

    with model:
        eps = 0.001
        fd = (integrate(eps)[0] - integrate(-eps)[0]) / (2 * eps)
        _, saved = integrate(0.0)
        adjoint = seed
        derivative = 0.0
        for previous, (dt, rate) in reversed(list(zip(saved, schedule))):
            model.update_initial_head(initial_head=previous)
            model.update_rhs(rhs=np.where(free & (z == 0), rate, 0.0))
            _, info = model.solve(
                transient=True,
                dt=dt,
                head_prev=previous,
                ss=1.0e-5,
                sy=0.15,
                unconfined=True,
                npf_cell_type=(z == 0).astype(int),
                acceptance_mode="independent",
                npf_final_relative_tolerance=1.0e-10,
                **controls,
            )
            assert info["converged"] and info["npf_layout"] == "packed"
            op = model.linearize() if backend == "rust" else NPFLinearization(model)
            try:
                g = op.vjp(adjoint, fields=("ss", "sy", "previous"))
                derivative += np.vdot(g["ss"], dss) + np.vdot(g["sy"], dsy)
                adjoint = g["previous"].copy()
            finally:
                op.close()
        derivative += np.vdot(adjoint, dh0)
        np.testing.assert_allclose(derivative, fd, rtol=1.0e-5, atol=1.0e-8)


def test_packed_memory_estimate_counts_vertical_rows():
    from DARCY_WARP_PACKAGE.solvers.npf662_packed import layout_reason

    grid = SimpleNamespace(
        shape=(4096, 1, 1),
        n=4096,
        free_count=4096,
        cpu=True,
        confined=True,
        has_vertical_links=False,
        has_head_dependent_boundary=False,
        restart=24,
    )
    assert layout_reason(grid, "auto", "kcycle", None) == "no estimated memory saving"
    grid.shape = (4, 32, 32)
    assert layout_reason(grid, "auto", "kcycle", None) is None
