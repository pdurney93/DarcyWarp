"""A sparse GHB contact can lose its only unknown during 2:1 coarsening."""
import numpy as np
import pytest

from DARCY_WARP_PACKAGE.warped_darcy import WarpDarcySolver


@pytest.mark.parametrize("column", [1, 0], ids=["empty", "all-prescribed"])
def test_kcycle_uses_last_level_with_free_cells(column, solver_device):
    # 23 by 23 clears the default 500-cell minimum for a coarse level.
    shape = (46, 46)
    active = np.zeros(shape, dtype=np.int32)
    active[1, column:column + 2] = 1
    fixed = np.zeros_like(active)
    fixed[1, column] = 1
    contact = active - fixed
    with WarpDarcySolver(nx=46, ny=46, dx=1., device=solver_device,
                         use_ghb=True, aq_thickness=1.) as model:
        with pytest.warns(RuntimeWarning, match="coarsening ratio"):
            model.build_from_fields(
                T_field=np.ones(shape), R_field=0., active=active,
                bc_mask=fixed, bc_values=10. * fixed, gh_mask=contact,
                gh_head=np.zeros(shape), gh_width=np.ones(shape), gh_alpha=1.,
            )
        diag = model._two_level_coarsening_diag
        assert diag["n_active_coarse"] == diag["n_bc_coarse"] == 1 - column
        with pytest.warns(RuntimeWarning, match="coarsening ratio"):
            head, info = model.solve(solver="confined_kcycle", rel_tol=1e-12, abs_tol_min=1e-12)
        assert len(model.mg_levels) == 1
        assert info["converged"]
        assert info["r_rms_end"] <= 1e-12
        assert head[1, column] == 10.
        free_head = head[1, column + 1]
        assert free_head == pytest.approx(5., abs=1e-12)
        # Unit conductances to a fixed head of 10 m and a stage of 0 m.
        assert 10. - free_head == pytest.approx(free_head, abs=1e-12)
        np.testing.assert_array_equal(model.active_host, active)
