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
    with pytest.raises(ValueError, match="steady only"):
        run(d, transient=True, head_prev=d["initial_head"], dt=1.0, storage_coeff=0.2)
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
