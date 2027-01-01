# SPDX-License-Identifier: AGPL-3.0-or-later
"""Direct Vulkan selection, independent rejection and physical worker coverage."""
import os
import sys
from types import ModuleType

import numpy as np
import pytest

from DARCY_WARP_PACKAGE import create_solver


requires_worker = pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a Vulkan release worker")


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
            assert len(inputs["periods"]) == 1
            self.closed = False
            self.settings = dict(head_pair=False)
            self.flow = settings["routed_flow"]
            created.append(self)

        def run(self):
            return [{}]

        def field(self, step):
            return np.full(9, 12.)

        def close(self):
            self.closed = True

    def worker():
        return "test"

    module = ModuleType("gpu_execution.finite_volume")
    module.Session = Plan
    module.executable = worker
    monkeypatch.setitem(sys.modules, "gpu_execution", ModuleType("gpu_execution"))
    monkeypatch.setitem(sys.modules, "gpu_execution.finite_volume", module)
    model, _ = model_for_test()
    with model:
        with pytest.raises(RuntimeError, match="independent physical"):
            model.solve(acceptance_mode="independent")
        assert created[0].closed
        with pytest.raises(ValueError, match="Shared Vulkan"):
            model.solve(npf_layout="dense")
        with pytest.raises(ValueError, match="Shared Vulkan"):
            model.solve(max_levels=5)
        assert len(created) == 1
        with pytest.raises(RuntimeError, match="independent physical"):
            model.solve(max_cycles=5, acceptance_mode="independent")
        assert created[-1].flow[-1] == 5 and created[-1].closed


@requires_worker
def test_real_shared_replay():
    model, expected = model_for_test()
    with model:
        for run in range(2):
            head, info = model.solve(npf_profile="strict", acceptance_mode="periodic", acceptance_interval=2, acceptance_step=run+1)
            np.testing.assert_allclose(head, expected, atol=1.e-8, rtol=0.)
            assert info["implementation"] == "shared_rust_vulkan"
            assert info["physical_acceptance"]["local_balance_valid"]
            assert info["independent_audit_performed"] is bool(run)
            assert (info["independent_acceptance"] is not None) is bool(run)
            assert (info["independent_acceptance_seconds"] > 0.) is bool(run)
            assert info["workspace_reused"] == bool(run)
        model.update_initial_head(head)
        transient, info = model.solve(npf_profile="strict", transient=True, dt=1., head_prev=head, ss=.1, sy=0.)
        np.testing.assert_allclose(transient, expected, atol=1.e-8, rtol=0.)
        assert not info["workspace_reused"]
        model.update_rhs(np.full_like(head, .1))
        updated, info = model.solve(npf_profile="strict", transient=True, dt=1., head_prev=head, ss=.1, sy=0.)
        assert info["workspace_reused"]
        assert np.all(updated[:, :, 1:-1] > head[:, :, 1:-1])


@requires_worker
def test_device_face_binding_never_supplies_an_independent_audit():
    model, expected = model_for_test()
    with model:
        # Inject a reciprocal preparation error after physical K construction.
        # Device acceptance sees the supplied equation. A subsequent audit
        # must use K to rebuild the operator even though no inputs changed.
        model._session.faces[0][0, 1, 1] *= 2.
        model._session.faces[1][0, 1, 2] *= 2.
        head, info = model.solve(acceptance_mode="device")
        assert not info["independent_audit_performed"]
        assert np.max(abs(head-expected)) > .01
        with pytest.raises(RuntimeError, match="independent physical"):
            model.solve(acceptance_mode="independent")


@requires_worker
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
            values.append(model.solve_transient_npf(npf_profile="strict", **options)[0])
        fd = (values[0] - values[1]) / 2.e-4
        np.testing.assert_allclose(result["tangent"], fd, atol=1.e-7)
        derivative = np.sum((heads - np.array([9., 10.])[:, None, None, None])*fd)
        assert np.sum(result["log_gradient"]*direction) == pytest.approx(derivative, abs=1.e-7)


@requires_worker
def test_prepared_resident_restart(tmp_path, monkeypatch):
    from pathlib import Path
    from DARCY_WARP_PACKAGE.mf6_checkpoint import RunCheckpoint
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    root = Path(__file__).parent / "fixtures/prepared"
    setup = root / "confined-four-steps.dw"
    output = tmp_path / "run"
    save = RunCheckpoint.save_batch
    saved = []

    def interrupt_after_two(self, **kwargs):
        if len(saved) == 2:
            raise InterruptedError("interrupt after second checkpoint")
        save(self, **kwargs)
        saved.extend(kwargs["records"])

    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpoint, "save_batch", interrupt_after_two)
        with pytest.raises(InterruptedError, match="second checkpoint"):
            run_mf6_model(setup, output, device="vulkan:0", verbose=False, checkpoint_interval=2)
    assert saved[0]["resident_steps"] == 4
    report = run_mf6_model(setup, output, device="vulkan:0", verbose=False, resume=True,
                           reference_head_file=root / "confined-four-steps.mf6-heads")
    assert report["recovered_step_count"] == 2
    assert report["accepted_steps"] == 4
    assert report["steps"][-1]["resident_steps"] == 2
    for row in report["steps"]:
        assert row["numerical_solution_seconds"] == pytest.approx(
            row["numerical_setup_seconds"] + row["solve_seconds"] + row["solution_retrieval_seconds"])
    assert all(row["physical_acceptance"]["local_balance_valid"] for row in report["steps"])


@requires_worker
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


@requires_worker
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
        assert info["physical_acceptance"]["local_balance_valid"]


@requires_worker
def test_vulkan_npf_linearization():
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

    shape = (2, 3, 5)
    fixed = np.zeros(shape, dtype=int)
    fixed[:, :, (0, -1)] = 1
    ones = np.ones(shape)
    values = np.broadcast_to(np.linspace(7., 5., 5), shape).copy()
    cell = (0, 1, 2)
    ghb = np.zeros(shape)
    ghb[cell] = .5
    rng = np.random.default_rng(1947)
    with create_solver(dim=3, nx=5, ny=3, nz=2, dx=2., dz=1., device="vulkan:0") as model:
        model.build_from_layers(z_interfaces=np.broadcast_to(np.array([10., 3., 0.])[:, None, None], (3, 3, 5)),
                                kx_field=ones, ky_field=2.*ones, kz_field=.5*ones, active=ones,
                                bc_mask=fixed, bc_values=values, initial_head=values,
                                ghb_conductance=ghb, ghb_head=values, ghb_mask=ghb > 0.,
                                drn_entries=[(cell, .2, 5.7)], riv_entries=[(cell, .1, 7., 5.)],
                                hfb_entries=[(cell, (0, 1, 3), .4)],
                                reducing_wel_entries=[(cell, .1, 9., 3.)],
                                evt_entries=[(cell, .2, 7.9, 3., [.6], [.45], .8)])
        options = dict(transient=True, head_prev=values, dt=2., ss=.001, sy=.1, unconfined=True, npf_cell_type=1)
        _, info = model.solve(**options, npf_vulkan_calibration=True)
        assert info["seconds"] == info["solve_seconds"]
        assert info["numerical_solution_seconds"] == pytest.approx(
            info["numerical_setup_seconds"] + info["solve_seconds"] + info["solution_retrieval_seconds"])
        op = NPFLinearization(model)
        direction = {key: rng.normal(size=size) for key, size in op.fields.items()}
        dh, dq, obs = op.jvp(direction, face_flows=True, boundary_flows=True)
        plane_bytes = int(np.sum(fixed == 0)) * 8
        assert info["bulk_upload_bytes"] > plane_bytes
        assert info["bulk_download_bytes"] == plane_bytes
        assert op.diagnostics["bulk_upload_bytes"] == op.diagnostics["bulk_download_bytes"] == plane_bytes
        seed, flux = rng.normal(size=shape), rng.normal(size=dq.shape)
        rates = {key: rng.normal(size=value.shape) for key, value in obs.items()}
        gradient = op.vjp(seed, face_forcing=flux, boundary_forcing=rates)
        assert op.diagnostics["bulk_upload_bytes"] == op.diagnostics["bulk_download_bytes"] == plane_bytes
        lhs = np.vdot(seed, dh)+np.vdot(flux, dq)+sum(np.vdot(rates[key], obs[key]) for key in obs)
        rhs = sum(np.vdot(value, gradient[key]) for key, value in direction.items())
        assert lhs == pytest.approx(rhs, rel=1.e-9, abs=1.e-9)
        dk = direction["conductivity"]
        tangent = op.jvp(dict(conductivity=dk))
        saved = op.checkpoint()
        endpoints = []
        for step in (1.e-5, -1.e-5):
            model.update_K_fields(kx_field=ones+step*dk[..., 0], ky_field=2.*ones+step*dk[..., 1],
                                  kz_field=.5*ones+step*dk[..., 2])
            endpoints.append(model.solve(npf_profile="strict", **options)[0])
        np.testing.assert_allclose(tangent, (endpoints[0]-endpoints[1])/2.e-5, atol=1.e-6)
        with pytest.raises(RuntimeError):
            op.vjp(seed)
        model.solve(**options, npf_vulkan_calibration=True)
        with pytest.raises(RuntimeError, match="Face conductances changed"):
            op.refresh(conductivity_changed=False)
        op.refresh()
        with pytest.raises(RuntimeError, match="Incompatible"):
            op.restore(saved)
        saved.close()
        op.close()


@requires_worker
def test_linearized_history_duality():
    model, values = model_for_test()
    with model:
        heads, _ = model.solve_transient_npf(head_prev=values, ss=.05, sy=0., dt=[1., .5],
                                             npf_vulkan_calibration=True)
        from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
        source = np.cos(heads)
        seed = np.sin(heads)
        tangent, _ = model.solve_linearized_vulkan(source)
        op = NPFLinearization(model)
        np.testing.assert_allclose(op.jvp(dict(source=source)), tangent)
        assert not op._cached_maps
        direction = dict(conductivity=np.ones((*values.shape, 3)))
        first = op.jvp(direction)
        assert len(op._cached_maps) == 1
        np.testing.assert_allclose(op.jvp(direction), first)
        op.refresh()
        assert not op._cached_maps
        op._retain_maps = False
        np.testing.assert_allclose(op.jvp(direction), first)
        assert not op._cached_maps
        op.close()
        reverse, reports = model.solve_linearized_vulkan(seed, transpose=True)
        assert [row["step"] for row in reports] == [1, 0]
        assert np.vdot(seed, tangent) == pytest.approx(np.vdot(source, reverse), abs=1.e-9)


@requires_worker
def test_mf6_calibration_output(tmp_path):
    from pathlib import Path
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    setup = Path(__file__).parent / "fixtures/prepared/confined-four-steps.dw"
    calibration = dict(log_direction=np.array(0.), observations=[(.5, 0., 1.)]*4)
    report = run_mf6_model(setup, tmp_path, device="vulkan:0", verbose=False,
                           solver_options=dict(npf_vulkan_calibration=calibration))
    assert report["resident_history"] == dict(schedules=1, maximum_steps=4)
    assert report["checkpoint_interval"] == 4
    assert report["calibration"]["loss"] > 0.
    with np.load(report["calibration"]["file"]) as fields:
        assert fields["source_gradient"].shape == (4, *report["shape"])
        assert np.isfinite(fields["log_gradient"]).all()
        assert np.any(fields["tangent"])


@requires_worker
def test_confined_steady_vertical_lines_and_explicit_override():
    shape = (3, 9, 9)
    field = np.ones(shape)
    fixed = np.zeros(shape, dtype=int)
    fixed[-1] = 1
    source = np.zeros(shape)
    source[0] = 1.
    with create_solver(dim=3, nx=9, ny=9, nz=3, dx=1., dz=1., device="vulkan:0") as model:
        model.build_from_K_fields(kx_field=field, ky_field=field, kz_field=field,
                                  active=np.ones(shape, dtype=int), bc_mask=fixed, bc_values=5.*field,
                                  initial_head=5.*field, rhs=source)
        _, default = model.solve()
        assert default["effective_solver_settings"]["npf_profile"] == "jrel"
        assert default["multigrid"]["smoother"] == "vertical_lines"
        for choice, smoother in ((None, "vertical_lines"), (False, "red_black")):
            head, info = model.solve(npf_profile="strict", npf_vulkan_lines=choice)
            assert info["multigrid"]["smoother"] == smoother
            assert info["effective_solver_settings"]["lines"] == (choice is None)
            np.testing.assert_allclose(head[0], 7., atol=1.e-8)
            np.testing.assert_allclose(head[1], 6., atol=1.e-8)


@requires_worker
def test_shared_vertical_gaps():
    shape = (4, 9, 9)
    field = np.ones(shape)
    active = np.ones(shape, dtype=int)
    active[1] = 0
    fixed = np.zeros(shape, dtype=int)
    fixed[3] = 1
    source = np.zeros(shape)
    source[0] = 1.
    with create_solver(dim=3, nx=9, ny=9, nz=4, dx=1., dz=1., device="vulkan:0") as model:
        model.build_from_layers(z_interfaces=np.broadcast_to(np.arange(4., -1., -1.)[:, None, None], (5, 9, 9)),
                                kx_field=field, ky_field=field, kz_field=field, active=active,
                                bc_mask=fixed, bc_values=5.*field, initial_head=5.*field,
                                rhs=source, pass_through=active == 0)
        head, info = model.solve(npf_vulkan_calibration=True)
        assert info["multigrid"]["smoother"] == "vertical_lines"
        assert len(info["multigrid"]["unknowns"]) > 1
        np.testing.assert_allclose(head[0], 7., atol=1.e-8)
        np.testing.assert_allclose(head[2], 6., atol=1.e-8)

        # Two unit resistances connect layer zero to the fixed head.
        # Pass-through layer one owns no K derivative.
        from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
        op = NPFLinearization(model)
        change = np.zeros(shape+(3,))
        change[..., 2] = 1.
        tangent = op.jvp(dict(conductivity=change))
        gradient = op.vjp(source, fields=("conductivity",))["conductivity"]
        np.testing.assert_allclose(tangent[0], -2., atol=1.e-9)
        np.testing.assert_allclose(tangent[2], -1., atol=1.e-9)
        np.testing.assert_array_equal(gradient[1], 0.)
        assert np.vdot(gradient, change) == pytest.approx(-162., abs=1.e-8)
        op.close()


@requires_worker
def test_fixed_stage_and_depletion():
    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage

    reaches = [Reach(length=10., width=3., bed_top=9.5, bed_thickness=.5, bed_k=.01,
                     slope=.001, manning_n=.03, cell=(0, 0, j)) for j in (1, 2)]
    package = SFRPackage(network=SFRNetwork(reaches=reaches, connections=[]),
                         inflow=[1., .02], lateral=[0., 0.], evaporation=[.001, .0001],
                         reach_status=[-1, -1], constant_stage=[10., 11.])
    ones = np.ones((1, 1, 3))
    with create_solver(dim=3, nx=3, ny=1, nz=1, dx=10., dz=1., device="vulkan:0") as model:
        model.build_from_layers(z_interfaces=np.concatenate((15.*ones, 0.*ones)),
                                kx_field=ones, ky_field=ones, kz_field=ones, active=ones,
                                bc_mask=np.array([[[1, 0, 0]]]), bc_values=10.*ones, initial_head=10.*ones,
                                sfr_packages=[package])
        head, info = model.solve()
        result, = info["sfr_results"]
        np.testing.assert_allclose(result.depth, [.5, 0.])
        np.testing.assert_allclose(result.evaporation, [.03, 0.])
        assert result.exchange[1] == pytest.approx(-.02)
        assert result.outflow[1] == 0.


def test_routing_layout_only_reuses_topology():
    from dataclasses import replace
    from types import SimpleNamespace

    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage
    from DARCY_WARP_PACKAGE.solvers.shared_diffusion import _channels

    reach = Reach(10., 3., 9., .5, .01, .01, .1, (0, 0, 0))
    net = SFRNetwork([reach, replace(reach, cell=(0, 0, 1))], [(1, 0, 1.)])
    package = SFRPackage(network=net, inflow=[1., 2.], lateral=[0., 0.])
    case = SimpleNamespace(active=np.ones((1, 1, 2)), fixed=np.zeros((1, 1, 2)),
                           sfr_packages=(package,))
    rows = np.arange(2)
    layouts = {}
    initial, order, *_ = _channels(case, rows, None, False, layouts)
    np.testing.assert_array_equal(order, [1, 0])
    case.fixed[0, 0, 1] = 1
    case.sfr_packages = (replace(package, cross_sections=(((4., 0., 1.),), None),
                                 bed_k_values=[.02, .03], manning_values=[.2, .3],
                                 evaporation=[.002, .001], reach_status=[1, -1],
                                 constant_stage=[9., 9.5]),)
    current, order, _, surface, *_ = _channels(case, rows, None, False, layouts)
    assert len(layouts) == 1
    np.testing.assert_allclose(initial[:, 4:6], [[.6, 3.], [.6, 3.]])
    np.testing.assert_allclose(current[:, 4:6], [[0., .5], [1.6, 2.]])
    np.testing.assert_allclose(surface[:, 0], [0., .08])
    assert current[0, 8] == pytest.approx(.03)


@requires_worker
def test_native_directed_drain_adjoint():
    import warp as wp
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

    shape = (1, 1, 4)
    ones = np.ones(shape)
    ghb = np.zeros(shape)
    ghb[0, 0, -1] = 1.
    source = np.zeros(shape)
    source[0, 0, 0] = .75
    seed = np.array([[[-.2, .55, .142, .037]]])
    dk = np.zeros(shape+(3,))
    dk[..., 0] = [.12, -.03, .1, .2]
    direction = dict(conductivity=dk, source=source, drn=np.array([[.1, 0.]]))

    def response(device, offset):
        with create_solver(dim=3, nx=4, ny=1, nz=1, dx=1., dz=10.,
                           formulation="mf6_6_6_2_npf", device=device) as model:
            model.build_from_layers(z_interfaces=np.concatenate((10.*ones, 0.*ones)),
                                    kx_field=.1*ones + offset*dk[..., 0], ky_field=.1*ones, kz_field=ones,
                                    active=ones, bc_mask=0.*ones, bc_values=5.*ones, initial_head=5.*ones,
                                    rhs=source*(1.+offset), ghb_conductance=ghb, ghb_head=5.*ones,
                                    ghb_mask=ghb > 0., drn_entries=[((0, 0, 0), 1.+.1*offset, 5.)])
            options = dict(unconfined=True, npf_cell_type=1)
            if device == "vulkan:0":
                options.update(npf_vulkan_calibration=True, npf_compensated_head=False)
            else:
                options.update(npf_layout="packed")
            heads, info = model.solve(**options)
            if offset:
                return heads
            if device == "vulkan:0":
                assert info["effective_solver_settings"]["max_outer"] == 80
                assert info["riv_budget"]["net"] == 0.
            op = NPFLinearization(model)
            try:
                dh, dq, rates = op.jvp(direction, face_flows=True, boundary_flows=True)
                gradients = op.vjp(seed, fields=tuple(direction))
                inner = sum(np.vdot(gradients[key], value) for key, value in direction.items())
                assert inner == pytest.approx(np.vdot(seed, dh), abs=1.e-8)
                return heads, dh, dq, rates["drn"], gradients["conductivity"], gradients["source"]
            finally:
                op.close()

    direct = response("vulkan:0", 0.)
    delta = 1.e-5
    fd = (response("vulkan:0", delta)-response("vulkan:0", -delta))/(2.*delta)
    np.testing.assert_allclose(direct[1], fd, rtol=1.e-6, atol=1.e-7)
    if wp.is_cuda_available():
        for vk, cu in zip(direct, response("cuda:0", 0.), strict=True):
            np.testing.assert_allclose(vk, cu, rtol=1.e-7, atol=1.e-8)


@requires_worker
def test_directed_drain_remainder_survives_automatic_retry_and_adjoint():
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

    ones = np.ones((1, 1, 1))
    conductance = 2.**18
    source = 2.**-28
    with create_solver(dim=3, nx=1, ny=1, nz=1, dx=1., dz=1., device="vulkan:0") as model:
        model.build_from_layers(z_interfaces=np.concatenate((1024.*ones, 1023.*ones)),
                                kx_field=ones, ky_field=ones, kz_field=ones, active=ones,
                                bc_mask=0.*ones, bc_values=1024.*ones, initial_head=1024.*ones,
                                rhs=source*ones, drn_entries=[((0, 0, 0), conductance, 1024.)])
        head, info = model.solve(npf_vulkan_calibration=True, unconfined=True, npf_cell_type=1)
        retry = info["compensated_retry"]
        assert retry["inclusive"] is True
        assert retry["elapsed_seconds"] > 0.
        assert info["setup_seconds"] >= retry["elapsed_seconds"]
        assert info["numerical_setup_seconds"] >= info["setup_seconds"]
        assert info["numerical_solution_seconds"] == pytest.approx(
            info["numerical_setup_seconds"] + info["solve_seconds"] + info["solution_retrieval_seconds"])
        assert info["numerical_solution_seconds"] <= info["public_total_seconds"]
        assert head.item() == 1024.
        assert info["head_low"].item() == pytest.approx(source / conductance, abs=1.e-19)
        assert info["drn_budget"]["outflow"] == pytest.approx(source, abs=1.e-14)
        op = NPFLinearization(model)
        try:
            dh, rates = op.jvp(dict(source=ones), boundary_flows=True)
            assert dh.item() == pytest.approx(1./conductance)
            assert rates["drn"].item() == pytest.approx(1.)
            gradient = op.vjp(ones, fields=("drn", "source"))
            assert gradient["source"].item() == pytest.approx(1./conductance)
            assert gradient["drn"][0, 0] == pytest.approx(-source / conductance**2, abs=1.e-25)
        finally:
            op.close()


@requires_worker
def test_shared_solute():
    from DARCY_WARP_PACKAGE.transport import StructuredGrid3D, TransportProblem, TransportSolver

    grid = StructuredGrid3D(23, 6, 2, x_faces=np.r_[0., np.cumsum(np.linspace(.5, 1., 23))])
    problem = TransportProblem(grid, .4, .1, 0., 0., dispersion=.002,
                               inflow_concentrations={"xmin": .8}, injection_rate=.001,
                               extraction_rate=.001, injection_concentration=1.2)
    values = np.random.default_rng(1947).random(grid.shape)
    options = dict(stop_time=2., output_times=[.4, 1.], observation_cells=[1, 7, 241])
    expected = TransportSolver(problem, maximum_time_step=.1).run(values, **options)
    solver = TransportSolver(problem, device="vulkan:0", maximum_time_step=.1)
    backend = solver.backend
    try:
        backend.reset(values)
        limited = backend.trial_step(20., method="ssprk2", advection="upwind")
        assert limited["limited_faces"] > 0
        np.testing.assert_array_equal(backend.to_numpy(), values)
        actual = solver.run(values, **options)
        np.testing.assert_allclose(actual.states, expected.states, rtol=0., atol=1e-12)
        np.testing.assert_allclose(actual.observation_history, expected.observation_history, atol=1e-12)
        assert abs(actual.budget.mass_error) < 1e-10
    finally:
        backend.close()


@requires_worker
def test_implicit_solute_retry_and_fixed_stencil():
    from DARCY_WARP_PACKAGE.transport import StructuredGrid3D, TransportProblem, TransportSolver

    grid = StructuredGrid3D(23, 6, 2)
    problem = TransportProblem(grid, .4, .1, 0., 0., dispersion=.002,
                               inflow_concentrations={"xmin": .8}, injection_rate=.001, extraction_rate=.001)
    initial = np.random.default_rng(1947).random(grid.shape)
    controls = dict(method="backward_euler", advection="upwind", maximum_time_step=.1, linear_restart=5)
    options = dict(stop_time=.4, output_times=[.2], observation_cells=[1, 241])
    expected = TransportSolver(problem, **controls).run(initial, **options)
    solver = TransportSolver(problem, device="vulkan:0", **controls)
    try:
        solver.backend.reset(initial)
        failed = solver.backend.trial_step(.1, method="backward_euler", advection="upwind",
                                           maximum_iterations=1)
        assert not failed["linear_converged"]
        assert failed["linear_iterations"] == 1
        np.testing.assert_array_equal(solver.backend.to_numpy(), initial)
        actual = solver.run(initial, **options)
        np.testing.assert_allclose(actual.states, expected.states, rtol=0., atol=2.e-9)
        np.testing.assert_allclose(actual.observation_history, expected.observation_history, atol=2.e-9)
        assert abs(actual.budget.relative_mass_error) < solver.mass_relative_tolerance
    finally:
        solver.backend.close()


def test_device_certificate_rejects_failed_local_row():
    from types import SimpleNamespace
    from DARCY_WARP_PACKAGE.solvers.shared_diffusion import _device_budgets

    report = dict(physical_rms=0., head_rms=0., relative=0., signed=0.,
                  physical_accepted=True, failed_local_rows=1)
    ref = SimpleNamespace(case=None, free=np.array([True]))
    with pytest.raises(RuntimeError, match="device physical acceptance"):
        _device_budgets(ref, np.array([9.]), report, {})


@requires_worker
def test_native_trajectory_gradient_and_flux_transpose():
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

    model, values = model_for_test()
    initial = np.full_like(values, 10.)
    initial[:, :, 1:-1] += .3
    options = dict(dt=[.25, .75, 1.5], head_prev=initial, ss=.05, sy=0.)
    rng = np.random.default_rng(1050)
    with model:
        heads, report = model.solve_transient_npf(**options, npf_vulkan_calibration=True)
        assert report["output_history_readbacks"] == 1
        op = NPFLinearization(model)
        direction = {key: rng.normal(size=op.fields[key]) for key in
                     ("fixed", "source", "ss", "previous", "conductivity")}
        dh, dq = op.jvp(direction, face_flows=True)
        seed = rng.normal(size=heads.shape)
        flux = rng.normal(size=dq.shape)
        gradient = op.vjp(seed, face_forcing=flux, fields=direction)
        assert [entry["step"] for entry in op.diagnostics["periods"]] == [2, 1, 0]
        product = sum(np.vdot(gradient[name], value) for name, value in direction.items())
        assert product == pytest.approx(np.vdot(seed, dh)+np.vdot(flux, dq), abs=1.e-8)
        cost, grad = op.objective_gradient(seed, 1., fields=("conductivity",))
        assert cost == pytest.approx(.5*np.vdot(seed, seed))
        dk = direction["conductivity"]
        tangent = op.jvp(dict(conductivity=dk))
        assert np.vdot(seed, tangent) == pytest.approx(np.vdot(dk, grad["conductivity"]), abs=1.e-8)
        samples = []
        for eps in (1.e-5, -1.e-5):
            model.update_K_fields(kx_field=1.+eps*dk[..., 0], ky_field=1.+eps*dk[..., 1],
                                  kz_field=1.+eps*dk[..., 2])
            samples.append(model.solve_transient_npf(npf_profile="strict", **options)[0])
        np.testing.assert_allclose(tangent, (samples[0]-samples[1])/2.e-5, atol=2.e-7)
        with pytest.raises(RuntimeError):
            op.vjp(seed)
        op.close()


@requires_worker
def test_convertible_history_storage_direction():
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

    shape = (1, 2, 5)
    ones = np.ones(shape)
    fixed = np.zeros(shape, dtype=int)
    fixed[:, :, (0, -1)] = 1
    values = np.broadcast_to(np.linspace(7., 5., 5), shape).copy()
    ghb = np.zeros(shape)
    ghb[0, 1, 2] = .2
    with create_solver(dim=3, nx=5, ny=2, nz=1, dx=2., dz=1., device="vulkan:0") as model:
        model.build_from_layers(z_interfaces=np.concatenate((10.*ones, 0.*ones)),
                                kx_field=ones, ky_field=ones, kz_field=ones, active=ones,
                                bc_mask=fixed, bc_values=values, initial_head=values,
                                ghb_conductance=ghb, ghb_head=values, ghb_mask=ghb > 0.)
        controls = dict(dt=[.03, .2, .75], unconfined=True, npf_cell_type=1)
        initial = np.where(fixed, values, 6.2)
        heads, _ = model.solve_transient_npf(**controls, ss=.001, sy=.15, head_prev=initial,
                                             npf_vulkan_calibration=True)
        op = NPFLinearization(model)
        direction = dict(ss=.0003*ones, sy=.02*ones, previous=np.where(fixed, 0., .1))
        dh, rates = op.jvp(direction, boundary_flows=True)
        seed, flow = np.sin(heads), np.cos(heads)
        grad = op.vjp(seed, boundary_forcing=dict(ghb=flow), fields=direction)
        dot = sum(np.vdot(grad[name], value) for name, value in direction.items())
        assert dot == pytest.approx(np.vdot(seed, dh)+np.vdot(flow, rates["ghb"]), abs=1.e-9)
        samples = []
        for eps in (1.e-4, -1.e-4):
            h, _ = model.solve_transient_npf(npf_profile="strict", **controls, ss=.001+eps*direction["ss"],
                sy=.15+eps*direction["sy"], head_prev=initial+eps*direction["previous"])
            samples.append(h)
        np.testing.assert_allclose(dh, (samples[0]-samples[1])/2.e-4, atol=2.e-7)
        op.close()


def test_shared_stress_reuse_preserves_step_storage():
    from types import SimpleNamespace
    from DARCY_WARP_PACKAGE.mf6_import import _vulkan_periods

    solver, values = model_for_test()
    inputs = dict(bc_mask=solver._session.bc_mask, sfr_packages=())
    model = SimpleNamespace(active=solver._session.active, cell_type=np.zeros_like(values, dtype=int),
                            periods=[(False, [1.]), (True, [.25, .5, .25])], ss=.1, sy=0.)

    class Steps:
        def read(self, **coordinates):
            return inputs, {}

    with solver:
        series = _vulkan_periods(solver=solver, model=model, schedules=None,
            prepared_steps=Steps(), forcing=inputs, elapsed=0., kper=0, kstp=0,
            ignore_inactive_boundaries=False)
    steady, first, second, third = series["steps"]
    assert third["storage"] is first["storage"]
    assert "storage" not in steady
    assert steady["source"] is first["source"] is second["source"]
    np.testing.assert_allclose(first["storage"], 2.*second["storage"])
    assert np.all(first["storage"] > 0.)


def test_resident_storage_reuses_only_unchanged_audit_fields():
    from DARCY_WARP_PACKAGE.solvers.npf662_3d import _transient_state, case_from_model

    model, values = model_for_test()
    with model:
        def snapshot():
            case = case_from_model(model=model, top=0.)
            case._resident_session = model._session
            state, _ = _transient_state(model, case, values, .5, .1, 0.)
            return state._owned_audit_case()

        original = snapshot()
        model.update_initial_head(values)
        retained = snapshot()
        assert retained.values is original.values
        assert retained.source is original.source
        model.update_rhs(np.ones_like(values))
        model.update_boundary_values(values + 1.)
        updated = snapshot()
        np.testing.assert_array_equal(updated.source, 1.)
        np.testing.assert_array_equal(updated.values, values + 1.)
        np.testing.assert_array_equal(original.source, 0.)
        np.testing.assert_array_equal(original.values, values)


@requires_worker
def test_unconfined_2d_picard_and_storage_history():
    active = np.ones((8, 8))
    fixed = np.zeros_like(active)
    fixed[:, (0, -1)] = 1
    initial = np.broadcast_to(np.linspace(9., 7., 8), active.shape).copy()
    options = dict(formulation="unconfined", K_field=active, initial_head=initial,
                   zbot_field=0.*active, ztop_field=10.*active, hclose=1.e-8)
    for device in ("cpu", "vulkan:0"):
        with create_solver(dim=2, nx=8, ny=8, dx=1., device=device, solver="kcycle") as model:
            model.build_from_fields(T_field=8.*active, R_field=.01, active=active,
                                    bc_mask=fixed, bc_values=initial)
            steady, info = model.solve(**options)
            assert info["physical_period_balance"]["accepted"]
            if device == "vulkan:0":
                assert info["linear_solver_type"] == "shared_rust_vulkan"
                assert info["band_solves"] == 0 and info["linear_plan_reuses"] > 0
                _, rejected = model.solve(**options, max_outer_iterations=1,
                                           max_head_change_per_outer_iteration=1.e-10,
                                           accept_on_head_change_only=True)
                assert not rejected["converged"] and not rejected["physical_period_balance"]["accepted"]
            heads, history = model.solve_transient_2d_unconfined(
                initial_head=steady, recharge_rates=[.005, -.002], k_field=active, zbot_field=active*0.,
                ztop_field=active*10., sy=.2, ss=.01, dt=1., bc_mask=fixed, bc_values=initial,
                solve_controls=dict(hclose=1.e-8))
            assert history["last_info"]["converged"]
            if device == "cpu":
                expected = steady, heads
            else:
                np.testing.assert_allclose(steady, expected[0], rtol=0., atol=1.e-7)
                np.testing.assert_allclose(heads, expected[1], rtol=0., atol=1.e-7)


@requires_worker
def test_unconfined_2d_thin_ghb():
    a = np.ones((1, 1))
    with create_solver(dim=2, nx=1, ny=1, dx=1., device="vulkan:0", use_ghb=True) as model:
        model.build_from_fields(T_field=5.*a, R_field=0., active=a, bc_mask=0.*a, bc_values=a,
                                gh_mask=a, gh_head=5.*a, gh_width=a, aq_thickness=10.*a)
        model.update_ghb_factor_in_place(aq_thickness=6.)
        head, info = model.solve_multigrid_kcycle(unconfined=True, K_field=a, initial_head=4.*a,
                                                   zbot_field=0.*a, ztop_field=10.*a, hclose=1.e-9)
        assert info["converged"] and info["band_solves"] == 0
        np.testing.assert_allclose(head, 5., atol=1.e-8, rtol=0.)


@requires_worker
def test_transient_distinct_initial_and_previous():
    shape = (1, 1, 3)
    a = np.ones(shape)
    with create_solver(dim=3, nx=3, ny=1, nz=1, dx=1., dz=1., device="vulkan:0") as model:
        model.build_from_K_fields(kx_field=a, ky_field=a, kz_field=a, active=a, bc_mask=0*a,
                                  bc_values=a, initial_head=9.*a)
        for guess in (9., 3.):
            model.update_initial_head(guess*a)
            h, info = model.solve(transient=True, dt=1., head_prev=8.*a, ss=.1, sy=0.)
            np.testing.assert_allclose(h, 8., atol=1.e-8, rtol=0.)
            assert abs(info["storage_budget"]["net"]) < 1.e-10


@requires_worker
@pytest.mark.parametrize("optimizer_name", ["scipy", "model_optimizer"])
def test_native_optimizer_conductivity(optimizer_name):
    """Recover a uniform K under a known source and two fixed heads."""
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
    if optimizer_name == "model_optimizer":
        optimizer = pytest.importorskip("model_optimizer.adjoint")
    shape = (1, 3, 5)
    ones = np.ones(shape)
    x = np.arange(shape[-1])
    fixed = np.broadcast_to((x == 0) | (x == 4), shape).copy()
    initial = ones*(12.-x)
    source = np.where(fixed, 0., 1.)
    truth = initial+ones*x*(4-x)/(2.*2.5)
    with create_solver(dim=3, nx=5, ny=3, nz=1, dx=2., dz=1., device="vulkan:0") as model:
        model.build_from_K_fields(kx_field=ones, ky_field=ones, kz_field=ones, active=ones,
                                  bc_mask=fixed, bc_values=initial, rhs=source, initial_head=initial)

        def evaluate(parameters, observed, weights):
            k = ones*parameters[0]
            model.update_K_fields(kx_field=k, ky_field=k, kz_field=k)
            head, _ = model.solve(npf_vulkan_calibration=True)
            op = NPFLinearization(model)
            try:
                _, gradient = op.objective_gradient(head-observed.reshape(shape),
                    weights.reshape(shape), fields=("conductivity",))
                return head.ravel(), [gradient["conductivity"].sum()]
            finally:
                op.close()

        if optimizer_name == "scipy":
            from scipy.optimize import minimize

            def objective(parameters):
                predictions, gradient = evaluate(parameters, truth.ravel(), ones.ravel())
                error = predictions - truth.ravel()
                return 0.5 * np.dot(error, error), np.asarray(gradient)

            fit = minimize(objective, [1.], method="L-BFGS-B", jac=True, bounds=[(.2, 5.)],
                           options=dict(gtol=1.e-8, ftol=1.e-14))
            assert fit.success and fit.nfev > 1
            assert fit.x[0] == pytest.approx(2.5, abs=1.e-6)
            predictions, _ = evaluate(fit.x, truth.ravel(), ones.ravel())
            np.testing.assert_allclose(predictions, truth.ravel(), atol=1.e-7, rtol=0.)
            return

        result = optimizer.calibrate_adjoint(evaluate=evaluate, initial=[1.], lower=[.2], upper=[5.],
            log=[True], observed=truth.ravel(), weights=ones.ravel(), gtol=1.e-8, ftol=1.e-14)
        assert result.converged and result.evaluations > 1
        assert result.parameters[0] == pytest.approx(2.5, abs=1.e-6)
        np.testing.assert_allclose(result.predictions, truth.ravel(), atol=1.e-7, rtol=0.)


@requires_worker
def test_resident_history_periodic_acceptance():
    """Fixed geometry may be shared, forcing and storage datums must advance."""
    model, initial = model_for_test()
    with model:
        rates = np.array([0.01, -0.005, 0.015, 0.])
        controls = dict(dt=[.5, 1., .5, 1.], head_prev=initial, ss=.05, sy=0., recharge_rates=rates)
        heads, report = model.solve_transient_npf(**controls, acceptance_mode="periodic", acceptance_interval=2)
        assert report["output_history_readbacks"] == 1
        rows = report["periods"]
        assert [row["independent_acceptance_seconds"] > 0. for row in rows] == [False, True, False, True]
        assert report["independent_acceptance_seconds"] == sum(row["independent_acceptance_seconds"] for row in rows)
        assert all(row["physical_acceptance"]["local_balance_valid"] for row in rows)
        old = initial
        for i, rate in enumerate(rates):
            current, step = model.solve_transient_npf(head_prev=old, ss=.05, sy=0., dt=[controls["dt"][i]],
                recharge_rates=[rate], acceptance_mode="independent")
            np.testing.assert_allclose(current[0], heads[i], atol=1.e-9, rtol=0.)
            assert rows[i]["storage_budget"]["net"] == pytest.approx(
                step["periods"][0]["storage_budget"]["net"], abs=1.e-9)
            old = current[0]


def test_schedule_size_uses_bytes_and_limits_routed_inputs(monkeypatch):
    from types import SimpleNamespace
    from DARCY_WARP_PACKAGE import mf6_import

    solver, values = model_for_test()
    inputs = dict(bc_mask=solver._session.bc_mask, sfr_packages=())
    model = SimpleNamespace(active=solver._session.active, cell_type=np.zeros_like(values, dtype=int),
                            periods=[(False, [1.]), (True, [.25] * 300)], ss=.1, sy=0.)

    class Steps:
        def read(self, **coordinates):
            return inputs, {}

    options = dict(solver=solver, model=model, schedules=None, prepared_steps=Steps(), forcing=inputs,
                   elapsed=0., kper=0, kstp=0, ignore_inactive_boundaries=False)
    with solver:
        full = mf6_import._vulkan_periods(**options)
        assert len(full["steps"]) == 301
        cost = mf6_import._vulkan_period_cost(values.size, full["steps"][1])
        assert mf6_import._vulkan_period_cost(values.size, dict(channels=np.zeros((100, 10)))) > cost
        settings = dict(initial_local_bytes=2 * 27 * cost + 128, allocated_bytes=128,
                        budget_ext=True, max_storage_range=128 << 20)
        with monkeypatch.context() as patch:
            patch.setitem(solver._session._npf662_workspace_holder, "diffusion",
                          (None, SimpleNamespace(settings=settings)))
            limited = mf6_import._vulkan_periods(**options)
            assert len(limited["steps"]) == 27
            settings["max_storage_range"] = 2 * cost
            assert mf6_import._vulkan_periods(**options) is None
