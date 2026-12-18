# SPDX-License-Identifier: AGPL-3.0-only
"""Corrected Warp 2D V-FCG transfer, convergence and native equivalence."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver, rust_cpu
from DARCY_WARP_PACKAGE.config import NP_FLOAT
from DARCY_WARP_PACKAGE.solvers import warp_v_fcg as vf

pytestmark = pytest.mark.skipif(NP_FLOAT != np.float64, reason="FP64 V-FCG")


@pytest.mark.parametrize("h,w", [(8, 10), (9, 10), (8, 11), (9, 11)])
def test_integrated_residual_transfer_is_transpose(h, w):
    rng = np.random.default_rng(h * w)
    n = h * w
    nc = ((h + 1) // 2) * ((w + 1) // 2)
    free = rng.integers(0, 2, n).astype(float)
    free[-1] = 1
    r = rng.normal(size=n) * free
    c = rng.normal(size=nc)
    b = vf._zeros(nc)
    x = vf._zeros(n)
    vf._run(vf._restrict, nc, vf._view(r), b, w, h)
    vf._run(vf._correct, n, x, vf._view(free), vf._view(c), w)
    np.testing.assert_allclose(b.numpy() @ c, r @ x.numpy(), rtol=1e-13, atol=1e-13)
    assert not x.numpy()[free == 0].any()


def case():
    h, w = 37, 58
    active = np.ones((h, w), np.int32)
    active[7:12, 9:23] = 0
    fixed = np.zeros_like(active)
    fixed[:, [0, -1]] = 1
    prescribed = np.full(active.shape, 10.0)
    prescribed[:, -1] = 9.0
    k = np.random.default_rng(891).uniform(1.0, 30.0, active.shape)
    k[active == 0] = 0.0
    return {
        "active": active,
        "bc_mask": fixed,
        "bc_values": prescribed,
        "k_field": k,
        "bottom": np.zeros_like(k),
        "top": np.full_like(k, 12.0),
        "initial_head": prescribed * active,
        "rhs_recharge": 1e-4 * active,
    }


def run(d, *, tuned=True, **overrides):
    h, w = d["active"].shape
    controls = (vf.v_fcg_options() if tuned else {}) | overrides
    with create_solver(
        dim=2, nx=w, ny=h, device="cpu", dx=10.0, solver="kcycle"
    ) as model:
        model.build_from_fields(
            T_field=d["initial_head"] * d["k_field"],
            R_field=d["rhs_recharge"],
            active=d["active"],
            bc_mask=d["bc_mask"],
            bc_values=d["bc_values"],
        )
        return model.solve(
            formulation="unconfined",
            initial_head=d["initial_head"],
            K_field=d["k_field"],
            zbot_field=d["bottom"],
            ztop_field=d["top"],
            **controls,
        )


def test_masked_odd_grid_and_rejection():
    data = case()
    h, info = run(data)
    assert info["converged"] and info["physical_period_balance"]["accepted"]
    assert info["v_fcg_cycles"] > 0 and info["levels_used"] > 1
    assert info["linear_solver_type"] in {"warp_v_fcg", "rust_v_fcg"}
    fixed = data["bc_mask"] != 0
    np.testing.assert_array_equal(h[fixed], data["bc_values"][fixed])
    assert not h[data["active"] == 0].any()
    _, bad = run(
        data,
        unconfined_startup_mode="initial_head",
        max_outer_iterations=1,
        max_head_change_per_outer_iteration=1e-10,
        accept_on_head_change_only=True,
    )
    assert not bad["converged"] and not bad["physical_period_balance"]["accepted"]


def test_equilibrium_and_unsupported_physics():
    d = case()
    d["initial_head"][:] = 10.0 * d["active"]
    d["bc_values"].fill(10.0)
    d["rhs_recharge"].fill(0.0)
    head, info = run(d)
    assert info["converged"]
    np.testing.assert_allclose(head, d["initial_head"], rtol=0, atol=1e-12)
    stored, transient_info = run(
        d, transient=True, head_prev=d["initial_head"], dt=1.0, storage_coeff=0.2
    )
    assert transient_info["converged"]
    np.testing.assert_allclose(stored, head, rtol=0.0, atol=1.0e-12)
    with pytest.raises(ValueError, match="Ungrounded"):
        run(dict(d, bc_mask=np.zeros_like(d["bc_mask"])))


def test_native_v_fcg_parity(tmp_path):
    binary = Path(__file__).resolve().parents[1] / "target/release/dw"
    if not binary.exists():
        pytest.skip("Build the release dw executable to check native parity")
    d = case()
    h, w = d["active"].shape
    path = tmp_path / "masked.npz"
    output = tmp_path / "heads.npy"
    np.savez(path, constructor_settings=json.dumps({"ny": h, "nx": w, "dx": 10.0}), **d)
    result = subprocess.run(
        [binary, path, "--cycle", "v-fcg", "--threads", "1", "--output", output],
        check=True,
        capture_output=True,
        text=True,
    )
    raw = json.loads(result.stdout)
    head, info = run(d)
    assert info["outer_iterations"] == raw["outer_iterations"]
    assert info["v_fcg_cycles"] == raw["cycles"]
    np.testing.assert_allclose(head, np.load(output), rtol=0, atol=1e-11)


def test_default_preserves_explicit_classic():
    data = case()
    expected, _ = run(data)
    actual, info = run(data, tuned=False)
    np.testing.assert_array_equal(actual, expected)
    assert info["inner_implementation"] == "v-fcg"
    _, classic = run(
        data,
        tuned=False,
        inner_implementation="classic",
        max_outer_iterations=1,
        unconfined_inner_max_cycles_early=1,
    )
    assert classic["inner_implementation"] == "classic"
    assert "v_fcg_cycles" not in classic


def test_native_v_fcg_binding_and_generated_fallback(monkeypatch):
    native = pytest.importorskip("darcywarp_rust")
    if not hasattr(native, "VFCG2D"):
        pytest.skip("Build the current Rust extension")
    d = case()
    monkeypatch.delenv("DARCYWARP_RUST_KCYCLE", raising=False)
    with rust_cpu(threads=4) as report:
        h, info = run(d, tuned=False)
    assert info["linear_solver_type"] == "rust_v_fcg"
    assert report.native_cycles == info["v_fcg_cycles"] > 0
    monkeypatch.setenv("DARCYWARP_RUST_KCYCLE", "kernels")
    with rust_cpu(threads=1) as slow:
        alternate, other = run(d, tuned=False)
    assert slow.native_cycles == 0
    assert other["v_fcg_cycles"] == info["v_fcg_cycles"]
    np.testing.assert_allclose(h, alternate, rtol=0, atol=1e-11)


@pytest.mark.parametrize("backend", ["warp", "rust-dev"])
def test_confined_spatial_storage_and_changing_step(backend):
    """Manufacture a source from face fluxes, no matrix assembly code shared."""
    d = case()
    active = d["active"].astype(bool)
    fixed = d["bc_mask"].astype(bool)
    ny, nx = active.shape
    y, x = np.indices(active.shape)
    t = d["k_field"]
    dx = 3.0
    target = 10.0 - x / (nx - 1) + 0.08 * np.sin(y) * np.sin(np.pi * x / (nx - 1))
    target[~active] = 0.0
    source = np.zeros_like(t)
    for a, b in [(np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])]:
        c = 2 * t[a] * t[b] / np.maximum(t[a] + t[b], 1.0e-20)
        flux = c * (target[a] - target[b]) / dx**2
        source[a] += flux
        source[b] -= flux
    s = 0.01 + 0.005 * (x % 3)
    with create_solver(dim=2, backend=backend, nx=nx, ny=ny, dx=dx, device="cpu") as m:
        m.build_from_fields(
            T_field=t,
            R_field=source,
            active=d["active"],
            bc_mask=d["bc_mask"],
            bc_values=d["bc_values"],
        )
        for dt in [None, 0.5, 7.0, None]:
            previous = target + 0.3 * np.cos(y)
            previous[fixed | ~active] = -10.0
            backup = previous.copy()
            opts = {}
            if dt is not None:
                opts.update(transient=True, storage_coeff=s, head_prev=previous, dt=dt)
            r = source.copy()
            if dt is not None:
                r += s * (target - previous) / dt
            m.update_R_in_place(np.where(active & ~fixed, r, 0.0))
            actual, info = m.solve(initial_head=np.full_like(t, 10.0), **opts)
            assert info["converged"] and info["implementation"] == "v-fcg"
            assert info["storage_active"] == (dt is not None)
            np.testing.assert_array_equal(previous, backup)
            np.testing.assert_allclose(actual, target, rtol=0.0, atol=2.0e-8)
        # Explicit legacy controls still reach their selected implementation.
        _, info = m.solve(implementation="classic", initial_head=target)
        assert info["solver_type"] == "kcycle"


def test_positive_storage_anchors_only_its_own_component():
    a = np.ones((17, 23), np.int32)
    a[:, 8] = 0
    storage = a * 0.1
    with create_solver(dim=2, nx=23, ny=17, dx=10.0, device="cpu") as m:
        m.build_from_fields(
            T_field=a * 2.0,
            R_field=a * 0.001,
            active=a,
            bc_mask=a * 0,
            bc_values=a * 0.0,
        )
        m.enable_water_receipts()
        opts = {"transient": True, "head_prev": a * 10.0, "dt": 2.0}
        h, info = m.solve(storage_coeff=storage, **opts)
        assert info["converged"] and info["implementation"] == "v-fcg"
        np.testing.assert_allclose(h, a * 10.02, atol=1e-8, rtol=0.0)
        receipt = m.accepted_water_receipt(head=h, info=info)
        np.testing.assert_allclose(
            receipt.storage_uptake_rate, a * 0.1, atol=1e-8, rtol=0.0
        )
        np.testing.assert_allclose(receipt.cell_residual_rate, 0.0, atol=1e-8, rtol=0.0)
        storage[:, :8] = 0
        with pytest.raises(ValueError, match="Ungrounded transient"):
            m.solve(storage_coeff=storage, **opts)
        with pytest.raises(ValueError, match="Ungrounded steady"):
            m.solve()


@pytest.mark.parametrize("backend", ["warp", "rust-dev"])
def test_secant_history_preserves_previous_heads_and_storage(backend):
    a = np.ones((19, 33))
    rates = np.array([0.025, -0.01, 0.035])
    dt, sy, ss = 2.0, 0.15, 0.002
    with create_solver(
        dim=2, nx=33, ny=19, dx=10.0, device="cpu", backend=backend
    ) as model:
        h, history = model.solve_transient_2d_unconfined(
            initial_head=5.0 * a,
            recharge_rates=rates,
            k_field=2.0 * a,
            zbot_field=0.0 * a,
            ztop_field=10.0 * a,
            sy=sy,
            ss=ss,
            dt=dt,
            save_diagnostics=True,
        )
        assert history["accepted_periods"] == len(rates)
        old = 5.0 * a
        for i, step in enumerate(history["period_infos"]):
            assert step["inner_implementation"] == "v-fcg"
            assert step["physical_period_balance"]["accepted"]
            np.testing.assert_array_equal(history["heads_old_per_period"][i], old)
            new = history["heads_per_period"][i]
            exact = (new - old) * (sy + 0.5 * ss * (old + new)) / dt
            np.testing.assert_allclose(exact, rates[i], atol=1.0e-7, rtol=0.0)
            np.testing.assert_allclose(
                history["storage_terms_per_period"][i], exact, rtol=0.0, atol=1.0e-12
            )
            old = new
        np.testing.assert_array_equal(h, history["heads_per_period"])
        np.testing.assert_array_equal(history["heads_final"], old)


def test_native_storage_refresh_and_kernel_fallback(monkeypatch):
    native = pytest.importorskip("darcywarp_rust")
    if not getattr(native.VFCG2D, "SUPPORTS_STORAGE", False):
        pytest.skip("Rebuild Rust for the storage binding")
    d = case()
    opts = {
        "transient": True,
        "dt": 7.0,
        "head_prev": d["initial_head"] + 0.25,
        "storage_reference": "current_picard",
        "unconfined_storage_mode_2d": "mf6_convertible_secant_sy",
        "sy": 0.15,
        "ss": 0.003,
    }
    monkeypatch.delenv("DARCYWARP_RUST_KCYCLE", raising=False)
    with rust_cpu(threads=4) as counts:
        h, info = run(d, tuned=False, **opts)
        assert info["converged"] and info["linear_solver_type"] == "rust_v_fcg"
        assert counts.native_cycles == info["v_fcg_cycles"] > 0
    monkeypatch.setenv("DARCYWARP_RUST_KCYCLE", "kernels")
    with rust_cpu(threads=1) as counts:
        generated, diagnostics = run(d, tuned=False, **opts)
        assert diagnostics["converged"] and counts.native_cycles == 0
    np.testing.assert_allclose(h, generated, atol=1e-10, rtol=0.0)


@pytest.mark.parametrize("problem", ["confined", "confined-sto", "convertible-sto"])
def test_standalone_variable_steps_match_api(problem, monkeypatch):
    from DARCY_WARP_PACKAGE._rust import dispatch
    from rust.bench_storage import DW, solve
    from rust.bench_storage import case as storage_case

    if not DW.exists():
        pytest.skip("Build the release dw executable to check native parity")
    d = storage_case(50, problem)
    # A globally selected Rust backend would invalidate the Warp reference.
    monkeypatch.setattr(dispatch, "_default", "rust")
    with pytest.raises(RuntimeError, match="DARCYWARP_CPU_BACKEND=warp"):
        solve(d, "warp-v", automatic=True)
    monkeypatch.setattr(dispatch, "_default", "warp")
    reference, _ = solve(d, "warp-v", automatic=True)
    native, _ = solve(d, "dw-4")
    np.testing.assert_allclose(native, reference, rtol=0.0, atol=1e-6)


def test_native_workspace_drops_old_rhs_and_storage():
    native = pytest.importorskip("darcywarp_rust")
    if not getattr(native.VFCG2D, "SUPPORTS_STORAGE", False):
        pytest.skip("Rebuild Rust for the storage binding")
    d = case()
    shape = d["active"].shape
    masks = [d[key].ravel() for key in ("active", "bc_mask")]
    t = d["k_field"].ravel()
    h = d["initial_head"].ravel()
    q = d["rhs_recharge"].ravel()
    free = (masks[0] == 1) & (masks[1] == 0)

    def fresh():
        return native.VFCG2D(
            shape, masks, q, [6, 64, 2], [2, 2, 30], [0.1, 2.0], [1e-11, 1e-9, 1e-7]
        )

    engine = fresh()
    for index in (0, 7 * shape[1] + 9, 1):
        invalid = np.zeros_like(h)
        invalid[index] = 1.0 if not free[index] else -1.0
        with pytest.raises(ValueError, match="invalid frozen storage"):
            engine.solve(t, h, 100, None, (invalid, q))

    for factor in (None, 1.0, 0.1, None):
        storage = None
        if factor is not None:
            diagonal = free * factor
            storage = (diagonal, q + diagonal * (h - 2.5))
        actual = engine.solve(t, h, 100, None, storage)
        expected = fresh().solve(t, h, 100, None, storage)
        assert actual["converged"] and expected["converged"]
        np.testing.assert_array_equal(actual["head"], expected["head"])


def test_warp_workspace_drops_old_rhs_and_storage(monkeypatch):
    from DARCY_WARP_PACKAGE._rust import dispatch

    monkeypatch.setattr(dispatch, "_default", "warp")
    d = case()
    ny, nx = d["active"].shape
    controls = vf.v_fcg_options(confined=True)
    kwargs = dict(
        controls, initial_head=d["initial_head"], dh_max_tol=5e-7, return_info=True
    )
    with create_solver(dim=2, nx=nx, ny=ny, dx=10.0, device="cpu") as model:
        model.build_from_fields(
            T_field=d["k_field"],
            R_field=d["rhs_recharge"],
            active=d["active"],
            bc_mask=d["bc_mask"],
            bc_values=d["bc_values"],
        )
        engine = vf.WarpVFCG(
            model, before=[0.8, 0.8], after=[0.8, 0.8], settings=controls
        )
        first, steady = engine.solve(model, **kwargs)
        middle, stored = engine.solve(
            model,
            **kwargs,
            transient=True,
            dt=1.0,
            head_prev=d["initial_head"] - 2.5,
            storage_coeff=0.1,
        )
        last, restored = engine.solve(model, **kwargs)
        assert all(
            r["solver_type"] == "warp_v_fcg" and r["converged"]
            for r in [steady, stored, restored]
        )
        assert np.max(np.abs(first - middle)) > 1.0
        np.testing.assert_array_equal(first, last)


def test_confined_schedule_with_general_heads_and_no_specific_yield(tmp_path):
    from rust.bench_storage import DW

    if not DW.exists():
        pytest.skip("Build the release dw executable to check native parity")
    a = np.ones((11, 17))
    active = a.astype(np.int32)
    path = tmp_path / "confined-ghb.npz"
    out = tmp_path / "heads.npy"
    rates = np.array([0.01, -0.02, 0.005])
    dt = np.array([1.0, 7.0, 30.0])
    np.savez(
        path,
        nx=np.int32(17),
        ny=np.int32(11),
        dx=10.0,
        formulation="confined",
        top=10 * a,
        bottom=0 * a,
        initial_head=26 * a,
        active=active,
        bc_mask=0 * active,
        bc_values=0 * a,
        k_field=2 * a,
        ghb_mask=active,
        ghb_head=22 * a,
        ghb_width=a,
        ghb_conductance_mode="mf6_fixed_point",
        ghb_alpha=0.5,
        ghb_aq_thickness=10.0,
        recharge_rates=rates,
        dt_days=dt,
        n_periods=np.int32(len(dt)),
        ss=0.001,
    )
    proc = subprocess.run(
        [DW, path, "--threads", "4", "--output", out],
        check=True,
        text=True,
        capture_output=True,
    )
    info = json.loads(proc.stdout)
    assert info["ghb_cells"] == a.size and info["outer_iterations"] == 0
    # By symmetry the lateral flow is zero. C = K b alpha width dx / b.
    previous, conductance = 26.0, 10.0
    for head, duration, rate in zip(np.load(out), dt, rates, strict=True):
        storage = 0.001 * 10.0 * 100.0 / duration
        expected = (22.0 * conductance + storage * previous + rate * 100.0) / (
            conductance + storage
        )
        np.testing.assert_allclose(head, expected, rtol=0.0, atol=1e-9)
        previous = expected
