"""Test transient GHB closure below one FP64 head increment."""

import os

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.mf6_checkpoint import RunCheckpoint
from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model


def _routed_model(path, stage, weight):
    import flopy

    sim = flopy.mf6.MFSimulation(sim_name="roundoff", sim_ws=path)
    flopy.mf6.ModflowTdis(sim, time_units="days", nper=2, perioddata=[(1., 1, 1.), (2., 2, 1.)])
    flopy.mf6.ModflowIms(sim, outer_dvclose=1.e-8, inner_dvclose=1.e-9, rcloserecord=1.e-6)
    gwf = flopy.mf6.ModflowGwf(sim, modelname="gwf")
    cells = list(np.ndindex(2, 1, 6))
    flopy.mf6.ModflowGwfdis(gwf, nlay=2, nrow=1, ncol=6, top=340., botm=[330., 320.])
    flopy.mf6.ModflowGwfic(gwf, strt=stage)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=1.)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=0, ss=weight / 10., steady_state={0: True}, transient={1: True})
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=[(cell, stage, weight) for cell in cells])
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data={
        0: [(cell, 1.) for cell in cells],
        1: [(cell, 2.) for cell in cells],
    })
    flopy.mf6.ModflowGwfsfr(gwf, nreaches=1,
        packagedata=[(0, cells[0], 1., 1., 0.001, 339., 0.5, 0., 0.03, 0, 1., 0)],
        connectiondata=[(0,)], perioddata={0: [(0, "INFLOW", 1.)]})
    sim.write_simulation(silent=True)


def _check_routed_closure(tmp_path, monkeypatch, backend, device):
    stage = 340.9093
    weight = 1.e10
    source = tmp_path / "source"
    output = tmp_path / "output"
    _routed_model(source, stage, weight)
    options = dict(model_directory=source, backend=backend, device=device, convergence_mode="strict",
                   verbose=False, acceptance_mode="device", detailed_diagnostics=True)
    if device != "cpu":
        options.update(checkpoint_interval=1)
    else:
        options.update(threads=4)
    save = RunCheckpoint.save_batch

    def stop_on_transient(self, **kwargs):
        if kwargs["records"][-1]["kper"] == 2:
            raise InterruptedError("interrupt first transient commit")
        save(self, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(RunCheckpoint, "save_batch", stop_on_transient)
        with pytest.raises(InterruptedError, match="interrupt first transient commit"):
            run_mf6_model(output_directory=output, **options)
    with np.load(output / "darcywarp_checkpoint.npz") as checkpoint:
        flow = weight * ((checkpoint["head"] - stage) + checkpoint["head_low"])
        np.testing.assert_allclose(flow, 1., atol=1.e-8, rtol=0.)
        assert np.max(np.abs((checkpoint["head"] - stage) * weight - 1.)) > 1.e-6
    restored = run_mf6_model(output_directory=output, resume=True, **options)
    assert restored["recovered_step_count"] == 1
    assert restored["accepted_steps"] == 3
    assert all(step["converged"] and step["compensated_head"] for step in restored["steps"])
    # No head gradients or bed leakage. Q = (Q_previous + source)/2.
    with np.load(output / "darcywarp_checkpoint.npz") as checkpoint:
        flow = weight * ((checkpoint["head"] - stage) + checkpoint["head_low"])
        np.testing.assert_allclose(flow, 1.75, atol=1.e-8, rtol=0.)


def test_rust_routed_closure(tmp_path, monkeypatch):
    pytest.importorskip("darcywarp_rust")
    _check_routed_closure(tmp_path, monkeypatch, "rust", "cpu")


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a direct Vulkan worker")
def test_vulkan_routed_closure(tmp_path, monkeypatch):
    _check_routed_closure(tmp_path, monkeypatch, "warp", "vulkan:0")


def test_cuda_routed_closure(tmp_path, monkeypatch):
    import warp as wp

    if not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    _check_routed_closure(tmp_path, monkeypatch, "warp", "cuda:0")


def test_bulk_jrel_allowance_does_not_hide_a_head_jump():
    from types import SimpleNamespace
    from DARCY_WARP_PACKAGE.solver_profiles import FORWARD_CONTROLS
    from DARCY_WARP_PACKAGE.validation.npf662_metrics import acceptance_head_rms

    zero = np.zeros(1)
    case = SimpleNamespace(source=zero, source_gross=None, fixed=zero)
    controls = FORWARD_CONTROLS["profiles"]
    fields = dict(case=case, free=np.ones(1, bool), left=[], right=[], conductance=[],
                  boundary_tangent=zero, boundary_throughput=zero, equivalent=np.ones(1))
    for tolerance, flow, expected in (
            (controls["jrel"]["absolute"], 1.e-5, 1.),
            (controls["jrel"]["absolute"], 5.e-13, 0.),
            (1.e-14, 5.e-13, 1.)):
        actual = acceptance_head_rms(physical_tolerance=tolerance, residual=np.array([flow]),
                                     diagonal=np.array([flow]), **fields)
        assert actual == expected


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_compensated_thin_donor_mobility(device):
    """Resolve the quadratic saturation cap below a head ULP on a single face."""
    import warp as wp
    from DARCY_WARP_PACKAGE.solvers.npf662_kernels import physical_faces

    if device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("requires CUDA")
    high = 326.891
    low = np.spacing(high) / 3.
    bottom = high - 1.e-7
    k = 3.e7
    # Independent analytic flux and derivative in the lower cap.
    depth = (high - bottom) + low
    delta = (high - 326.) + low
    denom = 1.e-6 * (1. - 1.e-6)
    expected = k * depth**2 / (2. * denom)
    tangent = k * depth / denom
    right = np.full((2, 3), -1, dtype=np.int32)
    right[0, 0] = 1
    c0 = np.zeros((2, 3))
    c0[0, 0] = k
    with wp.ScopedDevice(device):
        q, c, dl, dr = [wp.zeros((2, 3), dtype=wp.float64) for _ in range(4)]
        wp.launch(physical_faces, dim=2, inputs=[
            wp.array([high, 326.], dtype=wp.float64),
            wp.array([bottom, 325.], dtype=wp.float64),
            wp.array([1, 1], dtype=wp.int32),
            wp.array(right, dtype=wp.int32),
            wp.array(c0, dtype=wp.float64), q, c, dl, dr,
            wp.array([1., 1.], dtype=wp.float64), 1, wp.empty(0, dtype=wp.int32),
            wp.array([low, 0.], dtype=wp.float64)])
        actual = [a.numpy()[0, 0] for a in (q, c, dl, dr)]
    np.testing.assert_allclose(actual, [expected * delta, expected, expected + tangent * delta, -expected],
                               rtol=1.e-14, atol=0.)
