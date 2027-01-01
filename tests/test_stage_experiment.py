"""Explicit experimental closure leaves the default device test unchanged."""
import pytest

from DARCY_WARP_PACKAGE.solvers.stage_experiment import StageExperiment


def test_experimental_head_and_local_balance():
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import device_accepted
    row = {"finite": True, "acceptance_head_residual_rms": 2.e-6, "gross_throughput": 10.,
               "physical_rms": 1.e-13, "relative_cell_imbalance": 1.e-9, "local_balance_valid": True}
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


def test_production_profiles_and_overrides():
    from DARCY_WARP_PACKAGE.solvers.flow_profiles import forward_controls

    shared = forward_controls()
    assert shared.worker_values() == (6.e-5, 2.e-5, .004, .004, .0003, .01, 80, 400)
    assert shared.restart == 24
    custom = forward_controls(overrides={"npf_final_relative_tolerance": 1.e-9,
        "npf_final_physical_tolerance": .001, "linear_tolerance": .0002, "krylov_restart": 12,
        "max_outer": 40, "max_cycles": 125})
    assert custom.worker_values() == (6.e-5, 1.e-9, .001, .001, .0002, .0002, 40, 125)
    assert custom.restart == 12
    assert forward_controls() == shared
    strict = forward_controls("strict")
    assert strict.worker_values() == (1.e-8, 1.e-10, 1.e-12, 1.e-12, 1.e-6, 1.e-6, 80, 400)
    with pytest.raises(ValueError):
        forward_controls("absent")


def test_only_named_forward_profiles():
    from DARCY_WARP_PACKAGE.solvers.flow_profiles import (
        FLOW_PROFILES,
        archived_profile,
        resolve_profile,
    )

    assert set(FLOW_PROFILES) == {"strict", "jrel"}
    assert resolve_profile() == "jrel"
    for old in ("auto", "prescribed_stage"):
        with pytest.warns(DeprecationWarning):
            assert resolve_profile(old) == "jrel"
    with pytest.raises(ValueError, match="Retired"):
        archived_profile(StageExperiment(.005, 3.e-4, .01, .002, .002))
    with pytest.warns(DeprecationWarning):
        assert archived_profile(StageExperiment(.01, 6.e-5, 2.e-5, .004, .004,
                                                 steady_linear=.0003)) == "jrel"
