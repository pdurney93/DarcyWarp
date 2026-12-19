# SPDX-License-Identifier: AGPL-3.0-only
"""Compare the Rust and NumPy builders while keeping the numerical backend Warp."""
import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE._rust import prepare
from DARCY_WARP_PACKAGE.physics.npf662_layers import build_layered_dis_faces
from DARCY_WARP_PACKAGE.warped_darcy import build_coarse_level_from_fine, build_diag_preconditioner


def paired(monkeypatch, operation):
    monkeypatch.setenv("DARCYWARP_PREP", "numpy")
    expected = operation()
    monkeypatch.setenv("DARCYWARP_PREP", "rust")
    assert prepare.backend() is not None
    return expected, operation()


@pytest.mark.parametrize("shape", [(1, 17), (2, 2), (13, 18), (29, 33)])
@pytest.mark.parametrize("stresses", [False, True])
def test_planar(monkeypatch, shape, stresses):
    rng = np.random.default_rng(1549)
    t = np.exp(rng.normal(size=shape))[:, ::-1]
    active = rng.random(shape) > .23
    fixed = (rng.random(shape) > .8) & active
    recharge = rng.normal(size=shape)
    mask = rng.random(shape) > .6 if stresses else None
    width = rng.random(shape) if stresses else None
    factor = rng.random(shape) if stresses else None
    storage = rng.random(shape) if stresses else None
    if stresses:
        factor[:, ::3] = 0.
    def build():
        level = build_coarse_level_from_fine(t, recharge, active, fixed, t, mask, t, width, factor, storage)
        inv = build_diag_preconditioner(t, active, fixed, gh_mask=mask, ghb_factor=factor,
                                        dx=10., storage_diag=storage)
        return (*level, inv)
    expected, actual = paired(monkeypatch, build)
    for a, b in zip(expected, actual, strict=True):
        if a is None:
            assert b is None
        else:
            assert a.dtype == b.dtype
            np.testing.assert_allclose(a, b, rtol=1.e-15, atol=1.e-15)


@pytest.mark.parametrize("count", [1, 2, 9])
def test_cancelling_signed_sources(monkeypatch, count):
    recharge = np.tile([[1.e16, 1.], [-1.e16, 1.]], (2, count))
    a = np.ones(recharge.shape, np.int32)
    def coarsen():
        return build_coarse_level_from_fine(a, recharge, a, a * 0, a, None, None, None)[1]
    expected, actual = paired(monkeypatch, coarsen)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [bool, np.int32])
def test_first_active_recharge_receivers(monkeypatch, dtype):
    from DARCY_WARP_PACKAGE.physics.recharge_3d import surface_recharge_cells
    # In reverse column order, the top cells are free, fixed, absent, and
    # inactive above a deeper free cell. A fixed top blocks lower cells.
    active = np.array([[[0, 0, 1, 1]], [[1, 0, 1, 1]]], dtype=dtype)[:, :, ::-1]
    fixed = np.zeros_like(active)
    fixed[0, 0, 1] = 1
    expected, actual = paired(monkeypatch, lambda: surface_recharge_cells(active, fixed))
    np.testing.assert_array_equal(expected, [0, 7])
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype


def test_layered_and_pass_through(monkeypatch):
    rng = np.random.default_rng(184)
    shape = (5, 9, 11)
    z = -np.cumsum(rng.uniform(.1, 10., (6, 9, 11)), axis=0)
    active = rng.random(shape) > .1
    active[:, 0, 0] = [1, 0, 0, 1, 1]
    passes = ~active
    kx, ky, kz = [10. ** rng.uniform(-3., 3., shape) for _ in range(3)]
    def build():
        return build_layered_dis_faces(z_interfaces=z, kx=kx, ky=ky, kz=kz, active=active,
            pass_through=passes, dx=np.arange(1., 12.), dy=np.arange(2., 11.))
    (reference, geom), (actual, native_geom) = paired(monkeypatch, build)
    for a, b in zip(reference, actual, strict=True):
        np.testing.assert_allclose(a, b, rtol=1.e-15)
    np.testing.assert_array_equal(geom["vertical_links"], native_geom["vertical_links"])
    assert actual[4][0, 0, 0] == actual[5][3, 0, 0] > 0.
    kx[0, 0, 0] = -1.
    with pytest.raises(ValueError, match="conductivity"):
        build()


def test_extended_exponent_fallback(monkeypatch):
    mask = np.ones((1, 1, 2), np.int32)
    k = np.full(mask.shape, 1.e-220)
    def build():
        return build_layered_dis_faces(z_interfaces=np.array([[[1.e200]*2], [[0.]*2]]),
            kx=k, ky=k, kz=k, active=mask, dx=1., dy=1.)[0]
    ref, native = paired(monkeypatch, build)
    np.testing.assert_array_equal(ref, native)
    assert native[0][0, 0, 0] > 0.


@pytest.mark.parametrize("nz", [1, 3])
def test_dense_and_packed_graph(monkeypatch, nz):
    shape = (nz, 19, 29)
    ids = np.arange(np.prod(shape)).reshape(shape)
    active = ids % 13 != 2
    fixed = ids % 11 == 0
    monkeypatch.setenv("DARCYWARP_PREP", "rust")
    ext = prepare.backend()
    left, right = (a.reshape(-1, 3) for a in ext.warp_links(shape, active.ravel().astype(np.int32)))
    rows = np.flatnonzero(active & ~fixed).astype(np.int32)
    slots = np.full(ids.size, -1, np.int32)
    slots[rows] = np.arange(len(rows))
    adj, red, black, coarse, parent = ext.warp_packed(shape, rows, slots, True)
    axes = 2 if nz == 1 else 3
    expected = np.broadcast_to(np.arange(len(rows))[:, None], (len(rows), 2 * axes)).copy()
    for axis in range(3):
        a, b = (np.moveaxis(ids, 2-axis, 0)[sl].ravel() for sl in (slice(None, -1), slice(1, None)))
        connected = active.ravel()[a] & active.ravel()[b]
        a, b = a[connected], b[connected]
        assert (right[:, axis] >= 0).sum() == (left[:, axis] >= 0).sum() == a.size
        np.testing.assert_array_equal(right[a, axis], b)
        np.testing.assert_array_equal(left[b, axis], a)
        if axis < axes:
            i, j = slots[a], slots[b]
            valid = (i >= 0) & (j >= 0)
            expected[i[valid], axis] = j[valid]
            expected[j[valid], axis + axes] = i[valid]
    np.testing.assert_array_equal(adj.reshape(expected.shape), expected)
    coords = np.unravel_index(rows, shape)
    np.testing.assert_array_equal(red, np.flatnonzero(sum(coords) % 2 == 0))
    np.testing.assert_array_equal(black, np.flatnonzero(sum(coords) % 2))
    labels = np.ravel_multi_index(tuple(v//2 for v in coords), tuple((v+1)//2 for v in shape))
    np.testing.assert_array_equal(coarse, np.unique(labels))
    np.testing.assert_array_equal(coarse[parent], labels)
    with pytest.raises(ValueError):
        ext.warp_packed(shape, np.array([-1], np.int32), slots, False)


def test_warp_heads_and_reuse(monkeypatch):
    shape = (3, 11, 25)
    z = np.broadcast_to(np.arange(3., -1., -1.)[:, None, None], (4, 11, 25))
    k = np.linspace(.5, 2., np.prod(shape)).reshape(shape)
    active = np.ones(shape, dtype=bool)
    active[1, 4, 8:11] = False
    fixed = np.zeros(shape, dtype=bool)
    fixed[:, :, [0, -1]] = True
    head = np.broadcast_to(np.linspace(8., 6., 25), shape)
    def simulation():
        with create_solver(dim=3, backend="warp", device="cpu", solver="kcycle", nx=25, ny=11,
                           nz=3, dx=2., dy=3., dz=1., formulation="mf6_6_6_2_npf",
                           implementation="fast") as s:
            s.build_from_layers(z_interfaces=z, kx_field=k, ky_field=k, kz_field=k, active=active,
                                bc_mask=fixed, bc_values=head, initial_head=head, R_field=1.e-4)
            answers = []
            for factor in (1., 1.5):
                s.update_K_fields(kx_field=k * factor, ky_field=k, kz_field=k)
                h, info = s.solve(npf_layout="packed", acceptance_mode="independent")
                assert info["converged"] and info["krylov_iterations"] > 0
                assert info["independent_acceptance"]["independent_accepted"]
                if answers:
                    assert info["multigrid"]["hierarchy_reused"]
                answers.append(h[active])
            return answers
    expected, actual = paired(monkeypatch, simulation)
    np.testing.assert_allclose(actual, expected, atol=1.e-10, rtol=0.)


def test_auto_handles_old_extension_and_strict_mode_fails(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "darcywarp_rust", object())
    prepare._load.cache_clear()
    try:
        assert prepare._load("auto") is None
        with pytest.raises(ImportError):
            prepare._load("rust")
    finally:
        prepare._load.cache_clear()
