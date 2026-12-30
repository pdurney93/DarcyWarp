"""Check issued Canterbury control derivatives without distributing the model."""
import numpy as np

from working_tests.canterbury_issued_map import BASEMENT_T, CAP, RECHARGE_SCALE, Controls, terrain_check


def test_cellwise_controls_preserve_abstraction_and_transpose():
    t = np.array([[BASEMENT_T, BASEMENT_T, 100., 200., 300., 0.]])
    gross = np.array([[.001, .00001, .0007, .0004, .0002, 0.]])
    pumping = np.array([[0., .00002, .0003, .0005, 0., 0.]])
    net = RECHARGE_SCALE*gross - pumping
    net[0, 0] = CAP
    data = dict(active=t>0., bc_mask=np.array([[0, 0, 0, 0, 1, 0]]), transmissivity=t,
                recharge=net, recharge_base=gross-pumping)
    controls = Controls(data)
    assert controls.size == 5
    base = np.array([[[1., 2., 3., 4., 5., 6.]]])
    x = np.log10([1.4, 1.1, .8, 1.2, 1.5])*controls.scale
    k, source, derivative, _ = controls.bind(x, base)
    np.testing.assert_allclose(k.ravel(), [1.4, 2.8, 2.4, 4.8, 7.5, 6.])
    expected = 1.1 * RECHARGE_SCALE * gross - pumping
    expected[0, 0] = CAP
    expected[0, 4:] = 0.
    np.testing.assert_allclose(source[0], controls.area*expected)

    rng = np.random.default_rng(17)
    direction = rng.normal(size=controls.size) * controls.scale
    tangent = controls.tangent(k, derivative, direction)
    gradient = dict(conductivity=rng.normal(size=(*k.shape, 3)), source=rng.normal(size=k.shape))
    adjoint = controls.reverse(k, derivative, gradient)
    left = sum(np.sum(tangent[key]*gradient[key]) for key in gradient)
    np.testing.assert_allclose(left, adjoint @ direction, rtol=1.e-12)
    eps = 1.e-6
    plus = controls.bind(x+eps*direction, base)
    minus = controls.bind(x-eps*direction, base)
    for index, name in enumerate(("conductivity", "source")):
        difference = (plus[index] - minus[index]) / (2.*eps)
        actual = tangent[name]
        if name == "conductivity":
            actual = actual[..., 0]
        np.testing.assert_allclose(difference, actual, rtol=1.e-8, atol=1.e-8)


def test_terrain_exceedance_is_distinct_from_exchange():
    data = dict(active=np.ones((1, 4)), dem_min=np.array([[10., 10., np.nan, 10.]]),
                transmissivity=np.array([[BASEMENT_T, 200., 100., 80.]]),
                mass_balance_ghb_valid_mask=np.array([[1, 1, 0, 1]]),
                mass_balance_ghb_conductance=np.full((1, 4), 250.),
                gh_head=np.array([[11., 11., 0., 11.]]), gh_width=np.ones((1, 4)))
    result = terrain_check(data, np.array([[12., 8., 14., 10.]]))
    assert result == dict(valid_dem=3, above_minimum=1, basement_above=1, other_above=0,
                          ghb_count=3, ghb_violations=1, ghb_violations_at_or_below_minimum=1)
