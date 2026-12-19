# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check public selection, graph replay, flow budgets and transpose products."""

import numpy as np
import pytest
import warp as wp

from DARCY_WARP_PACKAGE import create_solver, rust_cpu
from DARCY_WARP_PACKAGE._rust import dispatch, executor


@pytest.fixture
def guard(monkeypatch):
    # Exercise the opt-in API with the process default left on Warp. Fail
    # immediately on a DarcyWarp kernel bypassing the Rust launcher.
    monkeypatch.setattr(dispatch, "_default", "warp")
    # Force the small package fixtures through the same parallel path as
    # large models when running the suite with multiple CPU workers.
    n = executor.width()
    if n > 1:
        monkeypatch.setattr(executor.team(n), "minimum", n)
    original = wp.launch

    def reject(kernel, *args, **kwargs):
        if kernel.func.__module__.startswith("DARCY_WARP_PACKAGE."):
            pytest.fail(f"Unexpected Warp launch of {kernel.key}")
        return original(kernel, *args, **kwargs)

    def enable():
        monkeypatch.setattr(wp, "launch", reject)

    return enable


def test_context_restores_after_exception(guard):
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import _mask

    assert dispatch._scope.get() is None
    with pytest.raises(ValueError, match="Wrong argument count"), rust_cpu():
        dispatch.launch(_mask, 1, device="cpu")
    assert dispatch._scope.get() is None
    for backend in ("rust", "rust-dev"):
        with pytest.raises(ValueError, match="cpu"):
            create_solver(dim=2, nx=2, ny=2, dx=1, device="cuda:0", backend=backend)


def test_2d_strip(guard):
    guard()
    nx, ny = 8, 3
    shape = ny, nx
    fixed = np.zeros(shape, np.int32)
    fixed[:, 0] = 1
    with create_solver(
        dim=2, nx=nx, ny=ny, dx=1, backend="rust", device="cpu", solver="pcg"
    ) as model:
        model.build_from_fields(
            T_field=np.full(shape, 4.0),
            R_field=0.0,
            active=np.ones_like(fixed),
            bc_mask=fixed,
            bc_values=np.full(shape, 10.0),
            wel_entries=[((j, nx - 1), -1.0) for j in range(ny)],
        )
        head, info = model.solve(
            solver="confined_pcg", rel_tol=1e-11, abs_tol_min=1e-11
        )
        assert info["converged"]
        np.testing.assert_allclose(
            head, np.tile(10.0 - 0.25 * np.arange(nx), (ny, 1)), rtol=0, atol=1e-8
        )


@pytest.mark.parametrize(
    "formulation,implementation,solver",
    [
        ("legacy", "fast", "kcycle"),
        ("legacy", "classic", "kcycle"),
        ("legacy", "classic", "chebyshev"),
        ("mf6_6_6_2_npf", "fast", "kcycle"),
    ],
)
def test_3d_heads_and_accepted_water(guard, formulation, implementation, solver):
    def run(backend):
        with create_solver(
            dim=3,
            nx=5,
            ny=1,
            nz=1,
            dx=1,
            dz=1,
            formulation=formulation,
            implementation=implementation,
            solver=solver,
            device="cpu",
            backend=backend,
        ) as model:
            k = np.ones((1, 1, 5))
            model.enable_water_receipts()
            model.build_from_K_fields(
                kx_field=k,
                ky_field=k,
                kz_field=k,
                active=k.astype(np.int32),
                initial_head=8 * k,
                bc_mask=np.array([[[1, 0, 0, 0, 1]]], np.int32),
                bc_values=np.array([[[10.0, 0.0, 0.0, 0.0, 6.0]]]),
            )
            options = {}
            if formulation == "mf6_6_6_2_npf":
                options.update(
                    npf_preconditioner="kcycle", final_budget_relative_tol=1e-12
                )
            if implementation == "classic":
                options = (
                    {"max_cycles": 60} if solver == "kcycle" else {"max_iter": 250}
                )
                options.update(rel_tol=1e-11, abs_tol_min=1e-11)
            head, info = model.solve(**options)
            assert info["converged"]
            receipt = model.accepted_water_receipt(head=head, info=info)
            if formulation == "mf6_6_6_2_npf":
                from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

                # Unit injection in the middle cell splits equally towards
                # the two fixed ends. The confined operator is symmetric.
                op = NPFLinearization(model)
                try:
                    source = np.array([[[0.0, 0.0, 1.0, 0.0, 0.0]]])
                    tangent = op.jvp({"source": source})
                    gradient = op.vjp(source, fields=["source"])["source"]
                    exact = np.array([[[0.0, 0.5, 1.0, 0.5, 0.0]]])
                    for derivative in (tangent, gradient):
                        np.testing.assert_allclose(
                            derivative, exact, rtol=0, atol=1e-10
                        )
                finally:
                    op.close()
            return head, receipt

    expected, ref = run("warp")
    guard()
    head, receipt = run("rust-dev")
    np.testing.assert_allclose(head, expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        head.ravel(), np.arange(10.0, 5.0, -1.0), rtol=0, atol=1e-9
    )
    for key in ("qx_rate", "qy_rate", "qz_rate", "cell_residual_rate"):
        np.testing.assert_allclose(
            getattr(receipt, key), getattr(ref, key), rtol=0, atol=1e-9
        )


def test_legacy_water_replay(tmp_path, guard):
    from examples.uzf_lak_cases import CASES
    from examples.validate_uzf_lak import simulation

    def run(folder):
        return {
            case: simulation(CASES[case](folder / case, True), case, True)
            for case in ("percolation", "stream", "runoff")
        }

    reference = run(tmp_path / "baseline")
    guard()
    with rust_cpu() as submitted:
        result = run(tmp_path / "rust")
    for module in (
        "physics.lak",
        "physics.uzf",
        "physics.sfr2_routing",
        "solvers.local_krylov",
    ):
        assert any(module in name for name in submitted), module
    for case, variables in reference.items():
        for name, expected in variables.items():
            np.testing.assert_allclose(
                result[case][name], expected, rtol=1e-10, atol=1e-11
            )


@pytest.mark.parametrize("method", ["ssprk2", "backward_euler"])
def test_transport_transpose(guard, method):
    from DARCY_WARP_PACKAGE.transport import (
        FlowInterval,
        StructuredGrid3D,
        TransientTransportSolver,
    )
    from DARCY_WARP_PACKAGE.transport_adjoint import TransportStep

    grid = StructuredGrid3D(5, 1, 1)
    water = np.ones(grid.shape)
    packet = FlowInterval(
        0.0,
        0.1,
        water,
        water,
        np.full((1, 1, 6), 0.02),
        np.zeros((1, 2, 5)),
        np.zeros((2, 1, 5)),
        inflow_concentrations={"xmin": 0.2},
    )

    def run(backend):
        solver = TransientTransportSolver(
            grid, backend=backend, device="cpu", method=method, advection="upwind"
        )
        solver.reset(np.linspace(0.3, 0.7, 5).reshape(grid.shape), water_volume=water)
        op = TransportStep.from_interval(solver, packet)
        seed = np.linspace(-0.7, 0.3, 5)
        grad = op.vjp({"mass": seed})
        assert solver.backend.name == backend
        return {key: val.numpy().copy() for key, val in grad.items()}

    ref = run("warp")
    guard()
    for key, value in run("rust").items():
        np.testing.assert_allclose(value, ref[key], rtol=2e-11, atol=1e-12)


def test_coupled_mass_transfer(guard):
    from DARCY_WARP_PACKAGE.transport import (
        CoupledTransportSolver,
        ExchangeLinks,
        FlowInterval,
        StructuredGrid3D,
    )

    guard()
    grid = StructuredGrid3D(1, 1, 1)
    system = CoupledTransportSolver(
        {"a": grid, "b": grid}, backend="rust", device="cpu"
    )
    system.reset({"a": 1.0, "b": 0.0}, water_volumes={"a": 1.0, "b": 1.0})
    faces = (np.zeros((1, 1, 2)), np.zeros((1, 2, 1)), np.zeros((2, 1, 1)))
    packets = {
        "a": FlowInterval(0.0, 1.0, 1.0, 1.0, *faces, injection_volume=1.0),
        "b": FlowInterval(0.0, 1.0, 1.0, 2.0, *faces),
    }
    out = system.advance(
        packets, [ExchangeLinks("a", [0], "b", [0], [1.0])], record_exchange=True
    )
    np.testing.assert_allclose(out.exchange_masses[0], [0.5], atol=1e-12, rtol=0)
    assert abs(out.budget.mass_error) < 1e-12


def test_paths_and_seeded_walk(guard):
    from DARCY_WARP_PACKAGE.transport import (
        ParticleFlowInterval,
        ParticleTracker,
        RandomWalkFlowInterval,
        RandomWalkTransportSolver,
        StructuredGrid3D,
    )

    grid = StructuredGrid3D(4, 1, 1)
    water = np.ones(grid.shape)
    flow = ParticleFlowInterval(
        0.0,
        1.0,
        water,
        water,
        np.full((1, 1, 5), 0.15),
        np.zeros((1, 2, 4)),
        np.zeros((2, 1, 4)),
        hydraulic_storage_change=0.0,
    )
    packet = RandomWalkFlowInterval(
        flow,
        storage_convention="mobile_pore_volume",
        dispersion=0.001,
        inflow_concentrations={"xmin": 0.0},
    )
    x = np.tile([0.35, 0.5, 0.5], (40, 1))

    def run(backend):
        paths = ParticleTracker(grid, backend=backend, device="cpu")
        paths.reset(x, start_time=0.0)
        end = paths.run([flow]).snapshots[-1].positions
        walk = RandomWalkTransportSolver(grid, backend=backend, device="cpu", seed=108)
        walk.reset(x, 1.0, water_volume=water)
        walk.advance(packet)
        return end, walk.snapshot().positions

    ref = run("numpy")
    guard()
    for actual, expected in zip(run("rust"), ref, strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
def test_strided_views_and_replay(guard, dtype):
    from DARCY_WARP_PACKAGE.kernels_3d import copy_field_3d_kernel

    guard()
    x = wp.array(np.arange(48).reshape(2, 3, 8), device="cpu", dtype=dtype)
    y = wp.zeros_like(x)
    with rust_cpu():
        command = dispatch.launch(
            copy_field_3d_kernel,
            (2, 3, 4),
            [x[:, :, ::2], y[:, :, 1::2], 4, 3, 2],
            device="cpu",
            record_cmd=True,
        )
        with wp.ScopedCapture(device="cpu") as recording:
            command.launch()
        np.testing.assert_array_equal(y.numpy(), 0)
        for k in (1, 2):
            x.assign(np.arange(48).reshape(2, 3, 8) * k)
            dispatch.capture_launch(recording.graph)
            np.testing.assert_array_equal(y.numpy()[:, :, 1::2], x.numpy()[:, :, ::2])
            np.testing.assert_array_equal(y.numpy()[:, :, ::2], 0)
        y.zero_()
        command.launch()
        np.testing.assert_array_equal(y.numpy()[:, :, 1::2], x.numpy()[:, :, ::2])


@pytest.mark.parametrize("method", ["ssprk2", "backward_euler"])
def test_fixed_water_transport(guard, method):
    from DARCY_WARP_PACKAGE.transport import (
        StructuredGrid3D,
        TransportProblem,
        TransportSolver,
    )

    grid = StructuredGrid3D(8, 1, 1)
    problem = TransportProblem(
        grid,
        1.0,
        np.full((1, 1, 9), 0.1),
        np.zeros((1, 2, 8)),
        np.zeros((2, 1, 8)),
        inflow_concentrations={"xmin": 0.25},
        dispersion=0.01,
    )

    def run(backend):
        solver = TransportSolver(
            problem,
            backend=backend,
            device="cpu",
            method=method,
            advection="upwind" if method == "backward_euler" else "muscl",
            maximum_time_step=0.25,
        )
        c = np.linspace(0.0, 1.0, 8).reshape(grid.shape)
        return solver.run(c, stop_time=1.0, observation_cells=[0, 3, 7])

    reference = run("numpy")
    guard()
    result = run("rust")
    assert abs(result.budget.mass_error) < 1e-10
    for name in ("final_concentration", "observation_history"):
        np.testing.assert_allclose(
            getattr(result, name), getattr(reference, name), rtol=0, atol=1e-10
        )


@pytest.mark.parametrize(
    "storage,reduction",
    [(np.float32, np.float32), (np.float32, np.float64), (np.float64, np.float64)],
)
def test_krylov_vector_operations(guard, storage, reduction):
    from DARCY_WARP_PACKAGE._transport_core.backend.warp_vector import WarpVectorOps

    guard()
    n = 4099
    x = (np.arange(n) % 13 - 6).astype(storage) / 8
    active = (np.arange(n) % 3 != 1).astype(np.int32)
    weights = (np.arange(n) % 5 + 1).astype(reduction) / 4
    with rust_cpu():
        ops = WarpVectorOps(
            device="cpu", dtype=storage, reduction_dtype=reduction, size=n
        )
        mask = wp.array(active, device="cpu")
        w = wp.array(weights, device="cpu")
        a = wp.array(x, device="cpu")
        b, c = ops.empty(), ops.empty()
        ops.fill(b, 2.0)
        ops.copy(a, c)
        ops.scale(c, 2.0)
        ops.axpy(a, -1.0, c)
        ops.multiply(b, c, c)
        ops.linear_combination(b, 0.5, c, 0.25, c)
        ops.masked_axpy(a, 0.5, mask, c)
        target = 1 + 0.5 * x + 0.5 * x * active
        np.testing.assert_array_equal(c.numpy(), target)
        assert ops.dot(a, c, w, mask) == np.sum(weights * x * target * active)
        expected = np.sqrt(np.sum(weights * x**2 * active))
        assert ops.norm(a, w, mask) == pytest.approx(
            expected, rel=float(2 * np.finfo(reduction).eps)
        )
        assert ops.all_finite(c)
        x[-1] = np.nan
        a.assign(x)
        assert not ops.all_finite(a)
