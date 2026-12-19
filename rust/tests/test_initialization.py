# SPDX-License-Identifier: AGPL-3.0-only
"""Qualify raw inputs, intermediate fields and failed updates at the Rust boundary."""

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.integrated.mapping import Grid, RechargeMap
from DARCY_WARP_PACKAGE.integrated.routing import Surface
from DARCY_WARP_PACKAGE.integrated.rust_backend import NativeRechargeMap, terrain
from DARCY_WARP_PACKAGE.physics.drn_riv_3d import (
    validate_drn_fields,
    validate_riv_fields,
)
from DARCY_WARP_PACKAGE.physics.ghb_3d import validate_ghb_fields
from DARCY_WARP_PACKAGE.solvers.rust_cpu import RustDarcySolver3D
from examples.integrated_hydrology import experiment

pytest.importorskip("darcywarp_rust")


def reference_lanes(surface, axis):
    """Use the independent NumPy fields at each native face segment."""
    p = surface.prepared
    s, t = p["s" + axis], p["t" + axis]
    m = np.hypot(s, t)
    d = np.divide(s, np.sqrt(m), out=np.zeros_like(s), where=m > 0)
    allowed = np.where(
        s >= 0, p["positive_" + axis][..., None], p["negative_" + axis][..., None]
    )
    c = np.where(allowed, d / p["rough_" + axis], 0.0)
    a = surface.reconstruction
    left, right = (a.left_x, a.right_x) if axis == "x" else (a.lower_y, a.upper_y)
    z = getattr(surface.geometry, "face_z_" + axis)
    return np.stack((c, z, np.where(s >= 0, left, right)), axis=-1).ravel()


@pytest.mark.parametrize("factor", [1, 2, 3, 5])
@pytest.mark.parametrize("shape", [(1, 1), (1, 4), (3, 1), (3, 5)])
def test_inclined_surface_geometry(factor, shape):
    rng = np.random.default_rng(155)
    ny, nx = shape
    active = np.ones(shape, bool)
    if nx > 1 and ny > 1:
        active[1, 1] = False
    bx = np.full((ny, nx + 1), 2)
    by = np.full((ny + 1, nx), 2)
    bx[:, 1:-1] = ~(active[:, :-1] & active[:, 1:])
    by[1:-1] = ~(active[:-1] & active[1:])
    z = rng.normal(50.0, 0.5, (ny * factor, nx * factor))
    s = Surface(
        native=z,
        spacing=1.75,
        factor=factor,
        active=active,
        roughness=rng.uniform(0.02, 0.06, shape),
        bx=bx,
        by=by,
        maximum_dt=45.0,
        cfl=0.3,
        reconstruction="inclined",
    )
    originals = z.copy()
    result = terrain(s).geometry()
    assert "geometry" not in vars(s)
    expected = [
        s.relief.transpose(0, 2, 1, 3).ravel(),
        s.storage_geometry.cell_z.ravel(),
        s.storage_geometry.cell_storage_breakpoints.ravel(),
        np.concatenate([reference_lanes(s, axis) for axis in "xy"]),
    ]
    for a, b in zip(result, expected, strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-12, atol=2e-12)
    np.testing.assert_array_equal(originals, z)


def test_native_session_does_not_prepare_duplicate_geometry():
    session = experiment(backend="rust", factor=2)
    session.advance()
    assert "geometry" not in vars(session.land.surface)
    assert "weights" not in vars(session.mapping)


def test_partial_overlap_and_transpose():
    s = Grid([0.0, 1.0, 3.0, 6.0], [-1.0, 2.0, 4.0])
    t = Grid([0.5, 1.4, 3.0, 4.0, 7.0], [-2.0, 0.0, 2.5, 8.0])
    active = np.ones(s.shape, bool)
    active[:, 0] = False
    receivers = np.ones(t.shape, bool)
    ref = RechargeMap(s, t, active, receivers)
    native = NativeRechargeMap(s, t, active, receivers)
    v = np.array([[0.0, 1.0, 4.0], [0.0, 2.0, 3.0]])
    w = np.linspace(-1.0, 1.0, receivers.size)
    projected = native.volumes(v)
    np.testing.assert_allclose(projected, ref.volumes(v), rtol=1e-15)
    pullback = native.native.transpose(w)
    np.testing.assert_allclose(pullback, ref.weights.T @ w, atol=1e-15)
    np.testing.assert_allclose(projected.ravel() @ w, v.ravel() @ pullback, atol=1e-14)
    receivers[1, 1] = False
    with pytest.raises(ValueError, match="receiver"):
        NativeRechargeMap(s, t, active, receivers).volumes(v)
    with pytest.raises(ValueError, match="footprint"):
        NativeRechargeMap(s, t, ~active, receivers)
    with pytest.raises(ValueError, match="recharge"):
        native.volumes(v + 1.0)


def make():
    m = RustDarcySolver3D(nx=4, ny=1, nz=2, dx=[1.0, 2.0, 3.0, 4.0], dy=2.0)
    z = np.broadcast_to(np.array([10.0, 5.0, 0.0])[:, None, None], (3, 1, 4)).copy()
    active = np.array([[[1, 0, 1, 0]], [[1, 1, 1, 0]]], bool)
    fixed = np.zeros_like(active)
    fixed[:, :, 0] = True
    kwargs = {
        "active": active,
        "bc_mask": fixed,
        "z_interfaces": z,
        "bc_values": 8.0,
        "kx_field": 1.0,
        "ky_field": 0.9,
        "kz_field": 0.5,
    }
    return m, kwargs


def test_dense_fields_and_ownership():
    m, p = make()
    mask = p["active"] & ~p["bc_mask"]
    ghb = np.where(mask, 0.5, 0.0)
    m.build_from_layers(
        **p,
        ghb_conductance=ghb,
        ghb_head=8.1,
        drn_conductance=0.2,
        drn_elevation=7.9,
        drn_mask=mask,
        riv_conductance=0.05,
        riv_stage=7.8,
        riv_bottom=7.0,
        riv_mask=mask,
    )
    args = {"active": p["active"], "fixed": p["bc_mask"]}
    reference = (
        *validate_ghb_fields(**args, conductance=ghb, head=8.1),
        *validate_drn_fields(**args, conductance=0.2, elevation=7.9, mask=mask),
        *validate_riv_fields(
            **args, conductance=0.05, stage=7.8, bottom=7.0, mask=mask
        ),
    )
    fields = (
        "ghb_conductance",
        "ghb_head",
        "drn_conductance",
        "drn_elevation",
        "riv_conductance",
        "riv_stage",
        "riv_bottom",
    )
    ghb.fill(-1.0)
    p["active"].fill(False)
    p["z_interfaces"].fill(0.0)
    for name, x in zip(fields, reference, strict=True):
        np.testing.assert_array_equal(getattr(m._case, name), x)
    h, _ = m.solve()
    b = m.budget()
    np.testing.assert_allclose(b["ghb"], reference[0] * (h - reference[1]))
    np.testing.assert_allclose(b["drn"], 0.2 * (h[mask] - 7.9))
    np.testing.assert_allclose(b["riv"], 0.05 * (h[mask] - 7.8))
    np.testing.assert_allclose(b["residual"], 0.0, atol=1e-10)


def test_invalid_changes_do_not_mutate_receipt():
    m, p = make()
    m.build_from_layers(
        **p,
        R_field=[[0.0, 0.125, -0.125, 0.0]],
        wel_entries=[((1, 0, 1), 2.0), ((1, 0, 1), -2.5)],
    )
    h, _ = m.solve()
    op = m.linearize()
    expect = m.budget()
    assert expect["source"][1, 0, 1] == 0.0
    assert expect["source"][0, 0, 2] == -0.75
    for change in (
        lambda: m.update_recharge(R_field=0.01),
        lambda: m.update_initial_head(initial_head=1e30),
        lambda: m.update_boundary_values(bc_values=-1e20),
        lambda: m.update_rhs(rhs=1.0),
        lambda: m.update_ghb(ghb_head=1.0, ghb_conductance=0.1),
        lambda: m.update_riv_entries(entries=[((1, 0, 1), 1.0, 0.0, 1.0)]),
        lambda: m.log_k_objective(800.0, []),
        lambda: m.log_k_objective(0.1, [], prior_weight=-1.0),
    ):
        with pytest.raises(ValueError):
            change()
        np.testing.assert_array_equal(m.budget()["source"], expect["source"])
    op.jvp({"source": np.zeros_like(h)})
    a, b = m.solve(acceptance_mode="native")
    assert b["independent_acceptance"] is None
    np.testing.assert_array_equal(a, h)


def test_reject_narrowing_wrong_masks_and_bad_geometry():
    m, p = make()
    bad = p["active"].astype(float)
    bad[0, 0, 1] = 1.0e-30
    z = p["z_interfaces"].copy()
    z[0, 0, 1] = z[1, 0, 1]
    for patch in (
        {"active": bad},
        {"bc_mask": True},
        {"pass_through": p["active"]},
        {"z_interfaces": z},
        {"ghb_conductance": 1.0},
        {
            "riv_conductance": 1.0,
            "riv_mask": p["active"] & ~p["bc_mask"],
            "riv_stage": 2.0,
            "riv_bottom": 3.0,
        },
        {
            "drn_mask": p["active"] & ~p["bc_mask"],
            "drn_conductance": np.ones(m.shape),
            "drn_elevation": 5.0,
        },
        {
            "ghb_conductance": np.where(p["active"] & ~p["bc_mask"], 1.0e308, 0.0),
            "ghb_head": 10.0,
        },
    ):
        with pytest.raises(ValueError):
            m.build_from_layers(**(p | patch))
    m.build_from_layers(**(p | {"pass_through": ~p["active"], "z_interfaces": z}))
    m.solve()


def test_independent_source_mismatch_rolls_back(monkeypatch):
    m, p = make()
    m.build_from_layers(**p, R_field=[[0.0, 0.125, -0.125, 0.0]])
    m.solve()
    saved = m.budget()["flux"]
    original = m._audit_forcing

    def corrupt(*args):
        q, g, r = original(*args)
        q[1, 0, 1] += 0.125
        return q, g, r

    monkeypatch.setattr(m, "_audit_forcing", corrupt)
    with pytest.raises(RuntimeError, match="independent assembly"):
        m.solve(transient=True, head_prev=7.0, dt=1.0, ss=0.1, acceptance_mode="independent")
    np.testing.assert_array_equal(saved, m.budget()["flux"])


@pytest.mark.parametrize("stored", [False, True])
@pytest.mark.parametrize("vary", [False, True])
def test_native_sequence_and_final_derivative(stored, vary):
    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage

    packages = ()
    if stored:
        net = SFRNetwork(
            [Reach(10.0, 3.0, 8.0, 0.5, 0.001, 0.001, 0.03, (1, 0, j)) for j in [1, 2]],
            [(1, 0, 1.0)],
        )
        packages = (
            SFRPackage(
                network=net,
                inflow=[1.0, 1.0],
                lateral=[0.2, 0.1],
                storage_weight=1.0,
                initial_stage=[8.001, 8.0006],
                unit_conversion=86400.0,
                depth_tolerance=1e-11,
                use_graph=False,
            ),
        )
    well = (1, 0, 1)

    def run(mode):
        m, p = make()
        rhs = np.zeros(m.shape)
        rhs[1, 0, 2] = 0.1
        depth = np.array([[0.0, 0.002, 0.003, 0.0]])
        m.build_from_layers(
            **p,
            rhs=rhs,
            R_field=depth,
            wel_entries=[(well, -0.05)],
            sfr_packages=packages,
        )
        a, info = m.solve_transient_npf(
            dt=[0.125, 0.25, 0.18],
            source_factors=[1.0, 0.5, 1.8],
            recharge_rates=np.stack([depth, depth * 2, depth * 3]) if vary else None,
            wel_rates=[[(well, -0.1)], None, [(well, -0.05), (well, 0.02)]]
            if vary
            else None,
            ss=0.01,
            head_prev=8.1,
            acceptance_mode=mode,
        )
        gradients = m.linearize().vjp(
            np.ones(m.shape), fields=("wel", "recharge", "previous")
        )
        return a, info, m.budget(), gradients

    a, info, b, g = run("native")
    x, ref, q, grad = run("independent")
    np.testing.assert_array_equal(a, x)
    assert info["accepted_steps"] == 3
    for ours, theirs in zip(info["periods"], ref["periods"], strict=True):
        assert ours["independent_acceptance"] is None
        assert theirs["independent_acceptance"]["independent_accepted"]
        assert ours["revision"] == theirs["revision"]
        np.testing.assert_array_equal(ours["streams"], theirs["streams"])
        assert ours["physical_acceptance"] == theirs["physical_acceptance"]
    for k in b:
        np.testing.assert_array_equal(b[k], q[k])
    for k in g:
        np.testing.assert_array_equal(g[k], grad[k])


def test_native_sequence_rollback_on_second_step():
    m, p = make()
    m.build_from_layers(**p)
    m.solve()
    op = m.linearize()
    old = op.jvp({"source": np.where(p["active"], 1.0, 0.0)})
    before = m.budget()
    with pytest.raises(RuntimeError, match="receiver"):
        m.solve_transient_npf(
            dt=[0.1, 0.2],
            head_prev=8.1,
            ss=0.01,
            recharge_rates=[[[0.0, 0.1, 0.0, 0.0]], [[0.0, 0.1, 0.0, 0.2]]],
            acceptance_mode="native",
        )
    for k, v in before.items():
        np.testing.assert_array_equal(m.budget()[k], v)
    np.testing.assert_array_equal(
        old, op.jvp({"source": np.where(p["active"], 1.0, 0.0)})
    )


def test_sparse_order_and_singleton_mask():
    m, p = make()
    a, b = (1, 0, 1), (0, 0, 2)
    inputs = [(a, 0.3, 7.3), (b, 0.2, 7.5), (a, 0.4, 7.4)]
    m.build_from_layers(**p, drn_entries=inputs)
    inputs.clear()
    head, _ = m.solve()
    np.testing.assert_allclose(
        m.budget()["drn"],
        [0.2 * (head[b] - 7.5), 0.3 * (head[a] - 7.3), 0.4 * (head[a] - 7.4)],
    )
    previous = m.budget()["drn"]
    with pytest.raises(ValueError):
        m.update_drn_entries(entries=[(a, 1.0, 1.0e30)])
    np.testing.assert_array_equal(previous, m.budget()["drn"])
    m.update_drn_entries(entries={b: (0.2, 7.5)})
    m.solve(acceptance_mode="native")
    assert m.budget()["drn"].shape == (1,)

    only = RustDarcySolver3D(nx=1, ny=1, nz=1, dx=1.0)
    one = {
        "z_interfaces": [[[1.0]], [[0.0]]],
        "active": True,
        "bc_mask": False,
        "bc_values": 1.0,
        "kx_field": 1.0,
        "ky_field": 1.0,
        "kz_field": 1.0,
        "ghb_mask": [[[False]]],
        "ghb_head": 2.0,
    }
    with pytest.raises(ValueError, match="outside mask"):
        only.build_from_layers(**one, ghb_conductance=np.ones((1, 1, 1)))
    only.build_from_layers(**one, ghb_conductance=1.0)
    assert only._case.ghb_conductance.item() == 0.0
