# SPDX-License-Identifier: AGPL-3.0-or-later
"""Direct routed exchange, native control and observation consistency."""

from dataclasses import replace
import os
import pytest
import warp as wp
import numpy as np
from DARCY_WARP_PACKAGE import create_solver
from DARCY_WARP_PACKAGE.physics.sfr import ChannelState, Reach, SFRNetwork, SFRPackage
from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

pytestmark = pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a direct Vulkan worker")


def _response(device, shift=0.0, history=False, split=False, storage=False, divert=False):
    shape = (1, 2, 5)
    fixed = np.zeros(shape, dtype=int)
    fixed[:, :, (0, -1)] = 1
    ones = np.ones(shape)
    values = np.broadcast_to(np.linspace(8.0, 7.0, 5), shape).copy()
    rng = np.random.default_rng(1947)
    cols = [2, 3, 1, 2] if split else [2, 3, 1]
    n = len(cols)
    links = [(2, 0, 0.4), (2, 3, 0.6), (0, 1, 1.0), (3, 1, 1.0)] if split else [(2, 0, 1.0), (0, 1, 1.0)]
    d = rng.normal(size=(n, 5)) * [0.06, 0.03, 0.012, 0.012, 0.002]
    inputs = np.broadcast_to([0.5, 0.06, 0.02, 0.09, 0.03], (n, 5)) + shift * d
    inputs[2, 0] += 1.8
    reaches = [
        Reach(2.0, 1.7, 6.85 - 0.15 * col, 0.5, inputs[i, 3], 0.002, inputs[i, 4], (0, 1, col))
        for i, col in enumerate(cols)
    ]
    diversions = []
    if divert:
        links = [(2, 0, 1.0), (0, 1, 1.0), (3, 1, 1.0)]
        diversions = [(2, 3, "FRACTION"), (2, 1, "UPTO")]
    movers = ()
    if divert == "mover":
        movers = [(2, 3, "FACTOR"), (2, 1, "FACTOR")]
        diversions = []
    network = SFRNetwork(reaches=reaches, connections=links, diversions=diversions, movers=movers)
    take = np.array([0.06, -0.03])
    outlet = np.arange(n) == 1
    evaporating = np.where(outlet, 1.0, 0.25 if split else 0.0)
    if storage:
        outlet[:] = False
        evaporating[:] = 1.0
    package = SFRPackage(
        network=network,
        diversion_values=[0.2, 0.4] + shift * take if divert else None,
        inflow=inputs[:, 0],
        lateral=inputs[:, 1],
        rainfall=inputs[:, 2],
        depth_tolerance=1.0e-10 if storage else 1.0e-12,
        storage_weight=0.8 if storage else None,
        initial_stage=[r.bed_top + 0.5 for r in reaches] if storage else None,
        max_picard=100,
        reach_status=np.where(outlet, -1, 1),
        constant_stage=outlet * (7.9 + shift * 0.07),
        evaporation=evaporating * (0.001 + shift * 0.0005),
    )
    direction = dict(sfr=d, sfr_stage=outlet * 0.07, sfr_evaporation=evaporating * 0.0005)
    if divert:
        direction["sfr_diversion"] = take
    with create_solver(
        dim=3,
        nx=5,
        ny=2,
        nz=1,
        dx=2.0,
        dz=1.0,
        formulation="mf6_6_6_2_npf",
        implementation="fast",
        solver="kcycle",
        device=device,
    ) as model:
        model.build_from_layers(
            z_interfaces=np.concatenate((10.0 * ones, 0.0 * ones)),
            kx_field=ones,
            ky_field=ones,
            kz_field=ones,
            active=ones,
            bc_mask=fixed,
            bc_values=values,
            initial_head=values,
            sfr_packages=[package],
        )
        # Small finite-difference perturbations need the same precision
        # as the endpoint used to construct the linearization.
        options = dict(npf_profile="strict")
        if shift == 0.0 and device.startswith("vulkan"):
            options["npf_vulkan_calibration"] = True
        durations = [0.25, 0.5]
        if storage:
            durations.append(5.0)
            direction.pop("sfr_stage")
            direction["sfr_previous"] = rng.normal(size=(n, 2)) * 0.04
            state = (
                np.array([[2.0, 2.1], [3.6, 3.9], [2.3, 2.5], [1.42, 1.5]][:n])
                + shift * direction["sfr_previous"]
            )
            model.restore_sfr_state(
                states=(
                    ChannelState(
                        upstream=state[:, 0], downstream=state[:, 1], network_id=network.fingerprint
                    ),
                )
            )
        packages = [package] * len(durations)
        if history and split:
            if divert:
                packages = [
                    replace(package, diversion_values=package.diversion_values + [0.03 * i, -0.04 * i])
                    for i in range(len(durations))
                ]
            else:
                packages[1] = replace(package, upstream_fraction=[0.25, 1.0, 0.0, 0.75])
            options["sfr_forcing"] = [(item,) for item in packages]
        if history:
            head, info = model.solve_transient_npf(head_prev=values, dt=durations, ss=0.01, sy=0.1, **options)
            rows = info["periods"]
        else:
            head, info = model.solve(**options)
            rows = [info]
        flux = np.stack(
            [np.column_stack((r.depth, r.outflow, r.exchange)) for row in rows for r in row["sfr_results"]]
        )
        if split:
            for row in rows:
                np.testing.assert_allclose(row["sfr_results"][0].evaporation, package.evaporation * 3.4)
        if divert:
            for row, pkg in zip(rows, packages):
                r = row["sfr_results"][0]
                requested, fraction = pkg.diversion_values
                if movers:
                    np.testing.assert_allclose(r.diversion, pkg.diversion_values*r.outflow[2])
                else:
                    np.testing.assert_allclose(r.diversion, [requested, fraction * (r.outflow[2] - requested)])
                arrivals = np.bincount(network.connection_targets, weights=r.connection_flows, minlength=n)
                np.testing.assert_allclose(r.upstream, arrivals + package.inflow)
        if shift:
            if storage:
                states = [
                    np.column_stack((r.upstream, r.outflow)) for row in rows for r in row["sfr_results"]
                ]
                return np.r_[head.ravel(), flux.ravel(), np.ravel(states)]
            return np.r_[head.ravel(), flux.ravel()]
        op = NPFLinearization(model)
        dh, outputs = op.jvp(direction, boundary_flows=True)
        seed = rng.normal(size=dh.shape)
        rates = {name: rng.normal(size=out.shape) for name, out in outputs.items()}
        gradient = op.vjp(seed, boundary_forcing=rates, fields=tuple(direction))
        lhs = np.vdot(seed, dh) + sum(np.vdot(rates[key], out) for key, out in outputs.items())
        rhs = sum(np.vdot(v, gradient[k]) for k, v in direction.items())
        np.testing.assert_allclose(lhs, rhs, rtol=1.0e-9, atol=1.0e-11)
        return np.concatenate([dh.ravel(), *(out.ravel() for out in outputs.values())])


@pytest.mark.parametrize(
    "history,split,storage,divert",
    [
        (False, False, False, False),
        (True, False, False, False),
        (False, True, False, False),
        (True, False, True, False),
        (False, True, False, True),
        (False, True, False, "mover"),
        (True, True, False, False),
        (True, True, True, True),
    ],
)
def test_routed_channel_actions(history, split, storage, divert):
    # The input package orders the reaches differently from the channel.
    tangent = _response("vulkan:0", history=history, split=split, storage=storage, divert=divert)
    step = 1.0e-4
    fd = (
        _response("vulkan:0", step, history, split, storage, divert)
        - _response("vulkan:0", -step, history, split, storage, divert)
    ) / (2.0 * step)
    np.testing.assert_allclose(tangent, fd, rtol=1.0e-5, atol=1.0e-8)
    if not history and wp.is_cuda_available():
        native = _response("cuda:0", split=split, divert=divert)
        np.testing.assert_allclose(tangent, native, rtol=1.0e-6, atol=1.0e-8)


def _section_response(options, perturb=0.0, device="vulkan:0", gradients=False):
    from working_tests.npf_adjoint import run

    model, direction, controls = run(
        device=device,
        streams=True,
        tabular=options.get("tabular", False),
        prepare_only=True,
        layout="packed",
        perturb=perturb,
        **{key: val for key, val in options.items() if key != "tabular"},
    )
    with model:
        if device.startswith("vulkan") and gradients:
            controls["npf_vulkan_calibration"] = True
        head, info = model.solve(**controls)
        if not gradients:
            flow = info["sfr_results"][0]
            values = [head, np.column_stack((flow.depth, flow.outflow, flow.exchange))]
            if options["storage"]:
                (state,) = model.sfr_state()
                values.append(np.column_stack((state.upstream, state.downstream)))
            return np.concatenate([v.ravel() for v in values])
        op = NPFLinearization(model)
        tangent, flows = op.jvp(direction, boundary_flows=True)
        rng = np.random.default_rng(383)
        seed = rng.normal(size=tangent.shape)
        rates = {k: rng.normal(size=v.shape) for k, v in flows.items() if k.startswith("sfr")}
        gradient = op.vjp(seed, boundary_forcing=rates, fields=tuple(direction))
        lhs = np.vdot(seed, tangent) + sum(np.vdot(val, flows[k]) for k, val in rates.items())
        rhs = sum(np.vdot(v, gradient[k]) for k, v in direction.items())
        np.testing.assert_allclose(lhs, rhs, atol=1.0e-9, rtol=1.0e-8)
        return np.concatenate([tangent.ravel(), *(flows[k].ravel() for k in rates)])


@pytest.mark.parametrize(
    "options",
    [
        dict(storage=False, tabular=True, structures=True, dt=4.0),
        dict(storage=True, tabular=True, structures=True, dt=4.0),
        dict(storage=False, dry_reaches=True, structures=True, dt=4.0),
        dict(storage=True, dry_reaches=True, structures=True, dt=4.0),
        dict(storage=True, depth_control="dry_inlet", dt=4.0),
        dict(storage=True, depth_control="wet_inlet", dt=0.25),
    ],
)
def test_section_discharge_and_depth_directions(options):
    tangent = _section_response(options, gradients=True)
    step = 1.0e-4
    if "depth_control" in options:
        # Use the right derivative at zero depth.
        fd = (
            4.0 * _section_response(options, step / 2)
            - _section_response(options, step)
            - 3.0 * _section_response(options)
        ) / step
    else:
        fd = (_section_response(options, step) - _section_response(options, -step)) / (2.0 * step)
    np.testing.assert_allclose(tangent, fd, rtol=3.0e-5, atol=2.0e-7)
    if wp.is_cuda_available():
        native = _section_response(options, device="cuda:0", gradients=True)
        np.testing.assert_allclose(tangent, native, rtol=1.0e-5, atol=1.0e-8)


def test_invalid_dry_storage_perturbation():
    with pytest.raises(ValueError, match="Cannot perturb dry SFR history at reach 0"):
        _section_response(dict(storage=True, dry_start=True, dt=4.0), gradients=True)


@pytest.mark.parametrize("transient", [False, True])
def test_restore_step_without_overwriting_latest_trajectory(transient):
    from working_tests.npf_adjoint import run

    model, direction, controls = run(
        device="vulkan:0",
        streams=True,
        storage=True,
        structures=True,
        packages=True,
        tabular=False,
        dt=4.0,
        transient=transient,
        prepare_only=True,
        layout="packed",
    )
    with model:
        controls["npf_vulkan_calibration"] = True
        heads, info = model.solve(**controls)
        op = NPFLinearization(model)
        expected, rates = op.jvp(direction, boundary_flows=True)
        seed = np.random.default_rng(187).normal(size=heads.shape)
        expected_gradient = op.vjp(seed, boundary_forcing={"sfr": rates["sfr"]}, fields=tuple(direction))
        saved = op.checkpoint()
        assert saved.memory_bytes > heads.nbytes
        assert saved.revision == model._session.face_revision
        assert op.fields["sfr"].shape[0] == rates["sfr"].shape[0]
        assert not op.w.closed and op.w is op._current()
        controls.update(transient=True, dt=0.75, head_prev=heads, ss=0.0009, sy=0.15)
        latest, info = model.solve(**controls)
        op.refresh(conductivity_changed=False)
        current = op.jvp(direction)
        assert not np.allclose(current, expected)
        state = model.sfr_state()
        op.restore(saved)
        np.testing.assert_allclose(op.jvp(direction), expected, rtol=1.0e-9, atol=1.0e-10)
        gradient = op.vjp(seed, boundary_forcing={"sfr": rates["sfr"]}, fields=tuple(direction))
        for key in direction:
            np.testing.assert_allclose(gradient[key], expected_gradient[key], rtol=1.0e-9, atol=1.0e-10)
        assert state == model.sfr_state()
        op.refresh(conductivity_changed=False)
        np.testing.assert_allclose(op.jvp(direction), current, atol=1.0e-10)
        saved.close()
        with pytest.raises(RuntimeError, match="Incompatible"):
            op.restore(saved)
        op.close()
