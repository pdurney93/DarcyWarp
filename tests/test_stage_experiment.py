"""Explicit experimental closure leaves the default device test unchanged."""
import pytest
from DARCY_WARP_PACKAGE.solvers.stage_experiment import StageExperiment


def test_experimental_head_and_local_balance():
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import device_accepted
    row = dict(finite=True, acceptance_head_residual_rms=2.e-6, gross_throughput=10.,
               physical_rms=1.e-13, relative_cell_imbalance=1.e-9, local_balance_valid=True)
    assert not device_accepted(metrics=row)
    assert device_accepted(metrics=dict(row, experimental_head_tolerance=3.e-6))
    assert not device_accepted(metrics=dict(row, experimental_head_tolerance=3.e-6,
                                            local_balance_valid=False))
    assert not device_accepted(metrics=row)


def test_supported_controls():
    profile = StageExperiment(.01, 1.e-4, 2.e-5, 1.e-3, 1.e-3)
    assert profile.rust_options()["linear_tolerance"] == profile.linear
    assert profile.rust_options()["npf_final_head_tolerance_m"] == profile.head
    with pytest.raises(ValueError):
        StageExperiment(.01, 1.e-4, 2.e-5, 1.e-3, 1.e-4).validate_backend(True, False)
    with pytest.raises(ValueError):
        StageExperiment(.01, 1.e-4, 2.e-5, 1.e-3, 1.e-3, adaptive=True).validate_backend(False, True)
    for bad in (float("nan"), 0., 1., -1.):
        with pytest.raises(ValueError):
            StageExperiment(.01, 1.e-4, 2.e-5, 1.e-3, 1.e-3, steady_linear=bad)
        with pytest.raises(ValueError):
            StageExperiment(bad, 1.e-4, 2.e-5, 1.e-3, 1.e-3)
