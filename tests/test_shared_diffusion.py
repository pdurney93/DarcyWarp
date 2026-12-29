# SPDX-License-Identifier: AGPL-3.0-or-later
"""Direct Vulkan selection, independent rejection and physical worker coverage."""
import os
import sys
from types import ModuleType

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver


def model_for_test():
    shape = (1, 3, 5)
    fixed = np.zeros(shape, dtype=int)
    fixed[:, :, (0, -1)] = 1
    values = np.broadcast_to(np.linspace(12., 8., 5), shape).copy()
    model = create_solver(dim=3, nx=5, ny=3, nz=1, dx=2., dz=1., device="vulkan:0")
    model.build_from_K_fields(kx_field=np.ones(shape), ky_field=np.ones(shape), kz_field=np.ones(shape),
                              active=np.ones(shape), bc_mask=fixed, bc_values=values,
                              rhs=np.zeros(shape), initial_head=np.full(shape, 12.))
    return model, values


def test_shared_rejects_bad_heads_and_unsupported_controls(monkeypatch):
    created = []

    class Plan:
        def __init__(self, binary, inputs, restart, **settings):
            assert restart == 24
            self.closed = False
            self.settings = dict(head_pair=False)
            created.append(self)

        def run(self):
            return [{}]

        def field(self, step):
            return np.full(9, 12.)

        def close(self):
            self.closed = True

    def worker():
        return "test"

    def write(path, **inputs):
        assert len(inputs["periods"]) == 1

    module = ModuleType("gpu_execution.finite_volume")
    module.Session = Plan
    module.executable = worker
    module.write_input = write
    monkeypatch.setitem(sys.modules, "gpu_execution", ModuleType("gpu_execution"))
    monkeypatch.setitem(sys.modules, "gpu_execution.finite_volume", module)
    model, _ = model_for_test()
    with model:
        with pytest.raises(RuntimeError, match="independent physical"):
            model.solve()
        assert created[0].closed
        with pytest.raises(ValueError, match="Shared Vulkan"):
            model.solve(npf_layout="dense")
        with pytest.raises(ValueError, match="Shared Vulkan"):
            model.solve(max_cycles=5)
        assert len(created) == 1


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a Vulkan release worker")
def test_real_shared_replay():
    model, expected = model_for_test()
    with model:
        for run in range(2):
            head, info = model.solve()
            np.testing.assert_allclose(head, expected, atol=1.e-8, rtol=0.)
            assert info["implementation"] == "shared_rust_vulkan"
            assert info["independent_acceptance"]["local_balance_valid"]
            assert info["workspace_reused"] == bool(run)
        model.update_initial_head(head)
        transient, info = model.solve(transient=True, dt=1., head_prev=head, ss=.1, sy=0.)
        np.testing.assert_allclose(transient, expected, atol=1.e-8, rtol=0.)
        assert not info["workspace_reused"]
        model.update_rhs(np.full_like(head, .1))
        updated, info = model.solve(transient=True, dt=1., head_prev=head, ss=.1, sy=0.)
        assert info["workspace_reused"]
        assert np.all(updated[:, :, 1:-1] > head[:, :, 1:-1])


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a Vulkan release worker")
def test_trajectory_reseed_and_gradient():
    model, expected = model_for_test()
    k = np.broadcast_to(np.linspace(.5, 1., 5), expected.shape).copy()
    direction = np.sin(k)
    direction[:, :, (0, -1)] = 0.
    observations = [(0., 9., 1.), (0., 10., 1.)]
    options = dict(head_prev=np.full_like(k, 10.), ss=.05, sy=0., dt=[1., .5])
    with model:
        model.update_K_fields(kx_field=k, ky_field=k, kz_field=k)
        heads, info = model.solve_transient_npf(**options, npf_vulkan_calibration=dict(
            log_direction=direction, observations=observations))
        result = info["calibration"]
        replay = model.differentiate_vulkan(log_direction=2.*direction, observations=observations)
        np.testing.assert_allclose(replay["tangent"], 2.*result["tangent"], atol=1.e-9)
        values = []
        for eps in (1.e-4, -1.e-4):
            field = k * np.exp(direction * eps)
            model.update_K_fields(kx_field=field, ky_field=field, kz_field=field)
            with pytest.raises(ValueError, match="current physical"):
                model.differentiate_vulkan(log_direction=direction, observations=observations)
            values.append(model.solve_transient_npf(**options)[0])
        fd = (values[0] - values[1]) / 2.e-4
        np.testing.assert_allclose(result["tangent"], fd, atol=1.e-7)
        derivative = np.sum((heads - np.array([9., 10.])[:, None, None, None])*fd)
        assert np.sum(result["log_gradient"]*direction) == pytest.approx(derivative, abs=1.e-7)


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a Vulkan release worker")
def test_prepared_resident_restart(tmp_path, monkeypatch):
    from pathlib import Path
    from DARCY_WARP_PACKAGE.mf6_checkpoint import RunCheckpoint
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    root = Path(__file__).parent / "fixtures/prepared"
    setup = root / "confined-four-steps.dw"
    output = tmp_path / "run"
    save = RunCheckpoint.save
    saved = []

    def interrupt_after_two(self, **kwargs):
        if len(saved) == 2:
            raise InterruptedError("interrupt after second checkpoint")
        save(self, **kwargs)
        saved.append(kwargs["record"])

    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpoint, "save", interrupt_after_two)
        with pytest.raises(InterruptedError, match="second checkpoint"):
            run_mf6_model(setup, output, device="vulkan:0", verbose=False)
    assert saved[0]["resident_steps"] == 4
    report = run_mf6_model(setup, output, device="vulkan:0", verbose=False, resume=True,
                           reference_head_file=root / "confined-four-steps.mf6-heads")
    assert report["recovered_step_count"] == 2
    assert report["accepted_steps"] == 4
    assert report["steps"][-1]["resident_steps"] == 2
    assert all(row["physical_acceptance"]["local_balance_valid"] for row in report["steps"])


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a Vulkan release worker")
def test_2d_storage_and_updates():
    expected = np.tile(np.linspace(12., 8., 5), (3, 1))
    mask = np.zeros_like(expected, dtype=int)
    mask[:, (0, -1)] = 1
    with create_solver(dim=2, nx=5, ny=3, dx=2., device="vulkan:0") as model:
        model.build_from_fields(T_field=np.ones_like(expected), R_field=0.,
                                active=np.ones_like(mask), bc_mask=mask, bc_values=expected)
        head, info = model.solve()
        np.testing.assert_allclose(head, expected, atol=1.e-8)
        model.update_T_in_place(2.)
        model.update_uniform_recharge_in_place(.1)
        model.update_wel_in_place([((1, 2), .01)])
        transient, info = model.solve(transient=True, dt=1., storage_coeff=.1, head_prev=head)
        assert info["physical_acceptance"]["local_balance_valid"]
        assert np.all(transient[:, 1:-1] > head[:, 1:-1])


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a Vulkan release worker")
def test_shared_withdrawal_and_segmented_evt():
    fixed = np.zeros((1, 3, 5), dtype=int)
    fixed[:, :, (0, -1)] = 1
    ones = np.ones(fixed.shape)
    cell = (0, 1, 2)
    with create_solver(dim=3, nx=5, ny=3, nz=1, dx=2., dz=1., device="vulkan:0") as model:
        model.build_from_layers(z_interfaces=np.concatenate((10.*ones, 0.*ones)),
                                kx_field=ones, ky_field=ones, kz_field=ones, active=ones,
                                bc_mask=fixed, bc_values=6.*ones, initial_head=6.*ones,
                                reducing_wel_entries=[(cell, .1, 9., 3.)],
                                evt_entries=[(cell, .2, 7.9, 3., [.6], [.45], .8),
                                             (cell, .1, 7., 2., [], [], 1.)])
        head, info = model.solve(unconfined=True, npf_cell_type=1)
        t = (head[cell]-3.)/6.
        assert info["reducing_wel_budget"]["outflow"] == pytest.approx(.1*t*t*(3.-2.*t))
        rate = .2*.45*(head[cell]-4.9)/1.2 + .1*(head[cell]-5.)/2.
        assert info["evt_budget"]["outflow"] == pytest.approx(rate)
        assert info["independent_acceptance"]["local_balance_valid"]
