"""A transient solve must leave reusable solver modules independent of the model."""
import numpy as np
import pytest

from DARCY_WARP_PACKAGE.solvers import multigrid_kcycle, picard_unconfined, transient_unconfined
from DARCY_WARP_PACKAGE.warped_darcy import WarpDarcySolver


@pytest.mark.parametrize("device_picard", [False, True])
def test_period_storage_and_repeated_solve_scope(solver_device, device_picard):
    modules = (multigrid_kcycle, picard_unconfined, transient_unconfined)
    namespaces = {module: vars(module).copy() for module in modules}
    shape = (4, 6)
    initial = np.full(shape, 4.0)
    active = np.ones(shape, dtype=np.int32)
    fixed = np.zeros_like(active)
    controls = dict(unconfined_head_tol=1e-10, strict_head_residual_tol=1e-10,
                    unconfined_relax=1., omega=1., omega_max=1.,
                    use_device_transient_fast_path=device_picard,
                    transient_face_operator_enabled=device_picard)
    with WarpDarcySolver(nx=6, ny=4, dx=5., device=solver_device, solver_type="kcycle") as model:
        model.build_from_fields(T_field=initial, R_field=0., active=active,
                                bc_mask=fixed, bc_values=initial)
        for dt, sign in ((2., 1), (1., -1), (2., 1)):
            rates = [-sign * .25, sign * .25]
            wells = [[(cell, rate) for cell in np.ndindex(shape)] for rate in rates]
            heads, info = model.solve_transient_2d_unconfined(
                solver="unconfined_picard_kcycle", initial_head=initial,
                recharge_rates=[sign * .02, -sign * .02], wel_rates=wells,
                k_field=np.ones(shape), zbot_field=np.zeros(shape), ztop_field=np.full(shape, 10.),
                sy=.2, ss=0., dt=dt, active=active, bc_mask=fixed, bc_values=initial,
                solve_controls=controls,
            )
            assert len(info["period_infos"]) == 2
            previous = initial
            for step, period in enumerate(info["period_infos"]):
                assert period["converged"]
                volume = sign * (-1)**step * .02 * dt * initial.size * 25.
                assert period["source_volume_budgets"]["recharge"]["net"] == pytest.approx(volume)
                well_volume = rates[step] * dt * initial.size
                assert period["source_volume_budgets"]["wel"]["net"] == pytest.approx(well_volume)
                change = np.sum(heads[step] - previous) * .2 * 25.
                assert change == pytest.approx(volume + well_volume, abs=1e-8)
                previous = heads[step]
            np.testing.assert_allclose(heads[0], initial + sign * .01 * dt / .2, atol=1e-8, rtol=0)
            np.testing.assert_allclose(heads[1], initial, atol=1e-8, rtol=0)
    for module, original in namespaces.items():
        assert vars(module).keys() == original.keys()
        assert all(vars(module)[name] is value for name, value in original.items())
