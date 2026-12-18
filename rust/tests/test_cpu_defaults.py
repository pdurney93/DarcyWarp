# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise implicit solver choices and explicit overrides on CPU."""

from types import SimpleNamespace

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver, rust_cpu
from DARCY_WARP_PACKAGE._rust.executor import model_width
from DARCY_WARP_PACKAGE.mf6_import import _import_solver_options
from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
from working_tests.benchmark_npf_packed import build


def test_thread_precedence(monkeypatch):
    native = pytest.importorskip("darcywarp_rust")
    monkeypatch.delenv("DARCYWARP_CPU_THREADS", raising=False)
    default = getattr(native, "DEFAULT_WORKERS", 1)
    assert 1 <= default <= 4
    assert model_width(None, 100) == 1
    assert model_width(None, 62500) == default
    with create_solver(
        dim=2, backend="rust", device="cpu", nx=250, ny=250, dx=1.0
    ) as m:
        assert m.threads == default
    with create_solver(
        dim=3, backend="rust", device="cpu", nx=160, ny=160, nz=4, dx=1.0
    ) as m:
        assert m.threads == default
    monkeypatch.setenv("DARCYWARP_CPU_THREADS", "2")
    assert model_width(None, 1000000) == 2
    with rust_cpu(threads=1):
        assert model_width(None, 1000000) == 1
        assert model_width(3, 1000000) == 3


def test_mixed_layers_default_packed_and_explicit_dense():
    model, _, free, _, _, _, z = build((4, 48, 64), 0.65, "cpu")
    controls = {
        "unconfined": True,
        "npf_cell_type": (z == 0).astype(int),
        "acceptance_mode": "independent",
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
    assert options().get("npf_layout", "dense") == "dense"
