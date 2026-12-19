# SPDX-License-Identifier: AGPL-3.0-or-later
"""The native 2D cycle must give the same iterates as the generated kernels."""

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver, rust_cpu
from DARCY_WARP_PACKAGE.config import NP_FLOAT

native = pytest.importorskip("darcywarp_rust")
pytestmark = pytest.mark.skipif(NP_FLOAT != np.float64, reason="FP64 hierarchy")


@pytest.mark.parametrize("smoother", ["chebyshev", "jacobi"])
def test_masked_odd_grid_repeated_solves(monkeypatch, smoother):
    # Odd extents exercise clamped interpolation, incomplete restriction
    # blocks, and both the regular and masked paths within one sweep.
    shape = (167, 205)
    rng = np.random.default_rng(130)
    t = rng.uniform(8.0, 15.0, size=shape)
    active = np.ones(shape, np.int32)
    active[55:67, 24:35] = 0
    fixed = np.zeros_like(active)
    fixed[:, 0] = 1
    fixed[24, 22] = 1
    ghb = np.zeros_like(active)
    ghb[:, -1] = 1
    recharge = rng.uniform(0.0, 0.0001, size=shape) * active
    initial = rng.uniform(8.0, 10.0, size=shape)

    def compare(threads, path):
        monkeypatch.setenv("DARCYWARP_RUST_KCYCLE", path)
        values = []
        with (
            rust_cpu(threads=threads) as work,
            create_solver(
                dim=2,
                ny=shape[0],
                nx=shape[1],
                dx=10.0,
                device="cpu",
                backend="rust-dev",
                use_ghb=True,
            ) as model,
        ):
            model.build_from_fields(
                T_field=t.copy(),
                R_field=recharge.copy(),
                active=active,
                bc_mask=fixed,
                bc_values=np.full(shape, 10.0),
                gh_mask=ghb,
                gh_head=np.full(shape, 8.0),
                gh_width=np.full(shape, 10.0),
                aq_thickness=10.0,
            )
            # Change the operator and back again on the same model.
            for dt in (None, 0.5, 3.0, None):
                transient = (
                    {}
                    if dt is None
                    else {
                        "transient": True,
                        "storage_coeff": 0.2,
                        "dt": dt,
                        "head_prev": initial.copy(),
                    }
                )
                head, info = model.solve(
                    solver="confined_kcycle",
                    initial_head=initial.copy(),
                    max_cycles=7,
                    check_every_no=3,
                    nu_pre=3,
                    nu_post=2,
                    nu_coarse=5,
                    max_levels=4,
                    min_coarse_cells=200,
                    smoother=smoother,
                    fallback_to_pcg=False,
                    **transient,
                )
                assert np.all(np.isfinite(head))
                assert info["n_levels"] == 4
                values.append(
                    (
                        head.tobytes(),
                        info["n_cycles_used"],
                        info["r_rms_end"],
                        info["h_rms_end"],
                        info["dh_max_end"],
                        info["converged"],
                    )
                )
        assert work.native_cycles == (
            0 if path == "kernels" else sum(v[1] for v in values)
        )
        return values

    baseline = compare(1, "kernels")
    assert compare(1, "auto") == baseline
    assert compare(4, "auto") == baseline


def test_empty_and_invalid_levels():
    cycle = native.KCycle2D([0.7], [0.7], 4)
    x = np.zeros(6)
    with pytest.raises(ValueError, match="needs levels"):
        cycle.advance(1, x, None)
    masks = [np.zeros(6, np.int32) for _ in range(3)]
    with pytest.raises(ValueError, match="fields"):
        cycle.push((3, 2), masks, [x] * 4, x[:-1], (x, x), None)
    cycle.push((3, 2), masks, [x] * 4, None, (x, x), None)
    with pytest.raises(ValueError, match="coarsening"):
        cycle.push((3, 2), masks, [x] * 4, None, None, None)
