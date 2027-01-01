# SPDX-License-Identifier: AGPL-3.0-or-later
"""Public entry points should select the installed native CPU engine."""

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import Model3DInputs, RustDarcySolver3D, create_solver
from DARCY_WARP_PACKAGE.factory import resolve_backend
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization


@pytest.mark.parametrize("layered", [False, True])
@pytest.mark.parametrize("convertible", [False, True])
def test_packed_default_and_adjoint(monkeypatch, layered, convertible):
    monkeypatch.delenv("DARCYWARP_CPU_BACKEND", raising=False)
    k = np.ones((3, 1, 1))
    fixed = np.array([True, False, True])[:, None, None]
    values = np.array([3.0, 0.0, 1.0])[:, None, None]
    geometry = (
        {"z_interfaces": -np.arange(4.0)[:, None, None]} if layered else {"dz": 1.0}
    )
    inputs = Model3DInputs(
        kx=k,
        ky=k,
        kz=k,
        active=k,
        bc_mask=fixed,
        bc_values=values,
        dx=1.0,
        dy=1.0,
        R_field=0.5,
        initial_head=k,
        **geometry,
    )
    with inputs.build_solver(threads=2) as model:
        assert isinstance(model, RustDarcySolver3D)
        default_head, default = model.solve(unconfined=convertible)
        assert default["effective_solver_settings"]["npf_profile"] == "jrel"
        assert default["krylov_method"] == "FGMRES"
        np.testing.assert_allclose(default_head.ravel(), [3.0, 2.0, 1.0])
        head, info = model.solve(unconfined=convertible, acceptance_mode="independent",
                                 npf_profile="strict", npf_krylov_method="auto")
        assert info["backend"] == "rust" and info["threads"] == 2
        assert info["preconditioner"] == "packed vertical-line V-cycle"
        assert info["multigrid"]["cycle_kind"] == "v"
        assert info["krylov_method"] == ("FGMRES" if convertible else "PCG")
        np.testing.assert_allclose(head.ravel(), [3.0, 2.0, 1.0])
        assert info["source_budgets"]["recharge"]["net"] == 0.0
        op = NPFLinearization(model)
        seed = (~fixed).astype(float)
        np.testing.assert_array_equal(op.jvp({"recharge": np.ones((1, 1))}), 0.0)
        np.testing.assert_array_equal(
            op.vjp(seed, fields=("recharge",))["recharge"], 0.0
        )
        np.testing.assert_allclose(op.jvp({"source": seed}), seed / 2.0)
        np.testing.assert_allclose(
            op.vjp(seed, fields=("source",))["source"], seed / 2.0
        )


def test_default_selection_and_overrides(monkeypatch):
    from examples.integrated_hydrology import experiment

    monkeypatch.delenv("DARCYWARP_CPU_BACKEND", raising=False)
    args = {"dim": 3, "nx": 3, "ny": 1, "nz": 2, "dx": 1.0, "dz": 1.0}
    with create_solver(**args) as model:
        assert isinstance(model, RustDarcySolver3D)
    with create_solver(dim=2, nx=4, ny=4, dx=1.0) as model:
        assert model.kernel_backend == "rust"
    assert experiment().backend == "rust"
    assert resolve_backend(device="cuda:0") == ("warp", "cuda:0")
    with pytest.raises(ValueError, match="threads"):
        resolve_backend("warp", "cpu", threads=2)
    with pytest.raises(ValueError, match="device"):
        resolve_backend("rust", "cuda:0")
    monkeypatch.setenv("DARCYWARP_CPU_BACKEND", "warp")
    assert experiment().backend == "warp"
    with create_solver(**args, device="cpu") as model:
        assert not isinstance(model, RustDarcySolver3D)
        assert getattr(model, "kernel_backend", "warp") == "warp"
    with create_solver(**args, backend="rust") as model:
        assert isinstance(model, RustDarcySolver3D)
    with create_solver(**args, backend="rust-dev") as model:
        assert model.kernel_backend == "rust"


def test_native_discharge_readers_use_the_latest_accepted_equation():
    cell = (0, 0, 0)
    with create_solver(dim=3, nx=1, ny=1, nz=1, dx=1.0, dz=1.0) as model:
        model.build_from_K_fields(
            1.0,
            1.0,
            1.0,
            True,
            False,
            0.0,
            ghb_conductance=1.0,
            ghb_head=8.0,
            drn_entries=[(cell, 2.0, 1.0), (cell, 1.0, 2.0)],
            wel_entries=[(cell, -0.5), (cell, 0.5)],
        )
        h, info = model.solve()
        assert h.item() == pytest.approx(3.0)
        rates = model.accepted_boundary_entry_rates(package="DRN", head=h, info=info)
        np.testing.assert_allclose(rates, [4.0, 1.0])
        rates[:] = 0.0
        assert model.accepted_drn_discharge(head=h, info=info).item() == pytest.approx(
            5.0
        )
        np.testing.assert_allclose(
            model.accepted_wel_rates(head=h, info=info), [-0.5, 0.5]
        )
        with pytest.raises(ValueError, match="Head"):
            model.accepted_drn_discharge(head=h + 1.0, info=info)
        again, latest = model.solve()
        with pytest.raises(RuntimeError, match="latest"):
            model.accepted_drn_discharge(head=again, info=info)
        model.update_rhs(1.0)
        with pytest.raises(RuntimeError, match="latest"):
            model.accepted_drn_discharge(head=again, info=latest)


def test_outdated_module_is_not_used_as_the_default(monkeypatch):
    import darcywarp_rust

    monkeypatch.delenv("DARCYWARP_CPU_BACKEND", raising=False)
    monkeypatch.delattr(darcywarp_rust, "PACKED_VERTICAL_LINES")
    with pytest.raises(ImportError, match="pip install"):
        create_solver(dim=3, nx=1, ny=1, nz=1, dx=1.0)
