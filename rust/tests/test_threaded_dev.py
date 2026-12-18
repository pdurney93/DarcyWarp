# SPDX-License-Identifier: AGPL-3.0-or-later
"""Determinism of generated Rust CPU kernels with real Rayon workers."""

import numpy as np
import pytest
import warp as wp

from DARCY_WARP_PACKAGE import create_solver, rust_cpu
from DARCY_WARP_PACKAGE._rust import dispatch, executor
from DARCY_WARP_PACKAGE.config import NP_FLOAT, WP_FLOAT
from DARCY_WARP_PACKAGE.warped_darcy import (
    add_well_depth_rates_kernel,
    copy_field_kernel,
    dot_active_kernel,
)

pytest.importorskip("darcywarp_rust")


@pytest.mark.parametrize("bad", [False, 0, -1, 1025, 1.5, "4"])
def test_worker_count_validation(bad):
    with pytest.raises(ValueError, match="threads"), rust_cpu(threads=bad):
        pass
    with pytest.raises(ValueError, match="threads"):
        create_solver(
            dim=2, nx=3, ny=2, dx=1, backend="rust", device="cpu", threads=bad
        )


def test_nested_models_and_scopes(monkeypatch):
    from DARCY_WARP_PACKAGE.integrated.ensemble import run_ensemble
    from DARCY_WARP_PACKAGE.transport import StructuredGrid3D, TransientTransportSolver

    monkeypatch.setenv("DARCYWARP_CPU_THREADS", "2")
    with rust_cpu() as outer:
        assert outer.threads == 2
        with rust_cpu(threads=4):
            with create_solver(
                dim=2, nx=4, ny=3, dx=1, device="cpu", backend="rust"
            ) as model:
                assert model.threads == 4
            tracker = TransientTransportSolver(
                StructuredGrid3D(4, 1, 1), device="cpu", backend="rust", threads=3
            )
            tracker.reset(0.0, water_volume=1.0)
            assert tracker.backend.threads == 3
            assert executor.width() == 4
            members = run_ensemble(
                count=3,
                seed=271,
                workers=2,
                draw=lambda rng: {},
                simulate=lambda seed, params: [
                    executor.width(),
                    int(dispatch._scope.get() is not None),
                ],
            )
            np.testing.assert_array_equal(members.predictions, [[4, 1]] * 3)
        assert executor.width() == 2
    assert dispatch._scope.get() is None


@pytest.mark.parametrize("replay", [False, True])
def test_graph_and_reduction_order(replay):
    # Not divisible by the worker count. Spans three ordered batches.
    shape = (333, 411)
    rng = np.random.default_rng(17)
    x = wp.array(rng.normal(size=shape).astype(NP_FLOAT), device="cpu")
    b = wp.array(rng.normal(size=shape).astype(NP_FLOAT), device="cpu")
    active = wp.ones(shape, dtype=wp.int32, device="cpu")
    fixed = wp.zeros_like(active)
    y = wp.zeros_like(x)
    dot = wp.zeros(1, dtype=wp.float64, device="cpu")

    def step():
        dispatch.launch(copy_field_kernel, shape, [x, y, *shape[::-1]], device="cpu")
        dispatch.launch(
            dot_active_kernel,
            shape,
            [y, b, active, fixed, dot, *shape[::-1]],
            device="cpu",
        )

    for n in (1, 2, 4):
        dot.fill_(0.25)
        y.zero_()
        with rust_cpu(threads=n) as report:
            if replay:
                with wp.ScopedCapture(device="cpu") as recording:
                    step()
                assert dot.numpy()[0] == 0.25
                dispatch.capture_launch(recording.graph)
            else:
                step()
        np.testing.assert_array_equal(x.numpy(), y.numpy())
        if n == 1:
            baseline = dot.numpy().tobytes()
            assert report.parallel["lanes"] == 0
        else:
            assert report.parallel["direct_batches"] == 1
            assert report.parallel["ordered_batches"] == 3
            assert report.parallel["lanes"] == 2 * np.prod(shape)
            assert dot.numpy().tobytes() == baseline


def test_overlapping_storage_and_strides():
    shape = (129, 97)
    data = np.arange(np.prod(shape), dtype=NP_FLOAT).reshape(shape)
    x = wp.array(data.copy(), device="cpu")
    with rust_cpu(threads=4) as identical:
        dispatch.launch(add_well_depth_rates_kernel, shape, [x, x], device="cpu")
    assert identical.parallel["direct_batches"] == 1
    np.testing.assert_array_equal(x.numpy(), 2 * data)

    # Each row becomes the input for the next row. Parallel copies here
    # would read stale values even though both views are contiguous.
    with rust_cpu(threads=4) as shifted:
        dispatch.launch(
            copy_field_kernel, (128, 97), [x[:-1], x[1:], 97, 128], device="cpu"
        )
    assert shifted.parallel["lanes"] == 0
    np.testing.assert_array_equal(x.numpy(), np.tile(2 * data[0], (129, 1)))

    wide = wp.zeros((129, 194), dtype=WP_FLOAT, device="cpu")
    with rust_cpu(threads=4) as strided:
        dispatch.launch(
            copy_field_kernel, shape, [x, wide[:, ::2], 97, 129], device="cpu"
        )
    assert strided.parallel["lanes"] == 0
    np.testing.assert_array_equal(wide.numpy()[:, ::2], x.numpy())


def test_scattered_entries_and_transpose():
    from DARCY_WARP_PACKAGE.transport_adjoint import _map, _signed_entries

    # Distinct input controls and many duplicate cell destinations.
    rng = np.random.default_rng(119)
    n = 70013
    cells = rng.integers(0, 131, n, dtype=np.int32)
    indices = rng.integers(0, 63, n, dtype=np.int32)
    rates = rng.normal(size=n)
    factors = rng.normal(size=n)
    fixed = [wp.array(x, device="cpu") for x in (cells, indices, rates, factors)]
    x = wp.array(rng.normal(size=63), device="cpu", requires_grad=True)
    y = wp.zeros((131, 2), dtype=wp.float64, device="cpu", requires_grad=True)
    y.grad.assign(rng.normal(size=(131, 2)))

    for threads in (1, 4, 2):
        y.zero_()
        x.grad.zero_()
        with rust_cpu(threads=threads) as report:
            for reverse in (False, True):
                _map(_signed_entries, n, fixed, [x], [y], reverse)
        result = y.numpy().tobytes(), x.grad.numpy().tobytes()
        if threads == 1:
            baseline = result
            lhs = np.sum(y.numpy() * y.grad.numpy())
            rhs = np.sum(x.numpy() * x.grad.numpy())
            assert abs(lhs - rhs) < 2.0e-11
        else:
            assert result == baseline
            assert report.parallel["ordered_batches"] == 2
            assert report.parallel["transpose_batches"] == 2


def test_threaded_layered_flow_and_adjoint():
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization

    nz, ny, nx = shape = (4, 133, 17)
    k = np.ones(shape)
    mask = np.zeros(shape, dtype=np.int32)
    mask[:, :, [0, -1]] = 1
    exact = np.broadcast_to(np.linspace(10, 6, nx), shape).copy()
    rng = np.random.default_rng(23)
    direction = rng.normal(size=shape)
    seed = rng.normal(size=shape)

    def run(n):
        with create_solver(
            dim=3,
            nx=nx,
            ny=ny,
            nz=nz,
            dx=1.0,
            dz=1.0,
            implementation="fast",
            formulation="mf6_6_6_2_npf",
            backend="rust-dev",
            device="cpu",
            threads=n,
        ) as model:
            model.enable_water_receipts()
            model.build_from_K_fields(
                kx_field=k,
                ky_field=k,
                kz_field=k,
                active=k.astype(np.int32),
                initial_head=8 * k,
                bc_mask=mask,
                bc_values=exact,
            )
            head, info = model.solve(
                npf_preconditioner="kcycle", final_budget_relative_tol=1e-10
            )
            assert info["converged"]
            np.testing.assert_allclose(head, exact, rtol=0, atol=1e-7)
            receipt = model.accepted_water_receipt(head=head, info=info)
            op = NPFLinearization(model)
            try:
                assert op.threads == n
                tangent = op.jvp({"source": direction})
                gradient = op.vjp(seed, fields=["source"])["source"]
                np.testing.assert_allclose(
                    np.vdot(tangent, seed),
                    np.vdot(direction, gradient),
                    rtol=1e-8,
                    atol=1e-9,
                )
            finally:
                op.close()
            return tuple(
                x.tobytes()
                for x in (
                    head,
                    receipt.qx_rate,
                    receipt.cell_residual_rate,
                    tangent,
                    gradient,
                )
            )

    baseline = run(1)
    before = executor.counters(4)
    assert run(4) == baseline
    direct, _, transposes, _ = executor.counters(4)
    assert direct > before[0]
    assert transposes >= before[2] + 2


@pytest.mark.parametrize("method", ["ssprk2", "backward_euler"])
def test_transport_threads_and_gradients(method):
    from DARCY_WARP_PACKAGE.transport import (
        FlowInterval,
        StructuredGrid3D,
        TransientTransportSolver,
    )
    from DARCY_WARP_PACKAGE.transport_adjoint import TransportStep

    nx, ny = 127, 67
    grid = StructuredGrid3D(nx, ny, 1)
    water = np.ones(grid.shape)
    interval = FlowInterval(
        0.0,
        0.1,
        water,
        water,
        np.full((1, ny, nx + 1), 0.02),
        np.zeros((1, ny + 1, nx)),
        np.zeros((2, ny, nx)),
        inflow_concentrations={"xmin": 0.2},
    )
    seed = np.linspace(-0.7, 0.3, nx * ny)
    initial = np.linspace(0.3, 0.7, nx * ny).reshape(grid.shape)

    def run(n):
        solver = TransientTransportSolver(
            grid,
            backend="rust",
            threads=n,
            device="cpu",
            method=method,
            advection="upwind",
        )
        solver.reset(initial.copy(), water_volume=water)
        step = TransportStep.from_interval(solver, interval)
        assert step.threads == n
        grad = step.vjp({"mass": seed})
        return {key: value.numpy().tobytes() for key, value in grad.items()}

    baseline = run(1)
    before = executor.counters(4)
    assert run(4) == baseline
    after = executor.counters(4)
    assert after[0] > before[0]
    assert after[2] > before[2]


def test_seeded_particles():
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
    start = np.tile([0.35, 0.5, 0.5], (9023, 1))
    start[:, 0] += 0.22 * (np.arange(len(start)) % 3)

    def run(n):
        options = {"backend": "rust", "device": "cpu", "threads": n}
        paths = ParticleTracker(grid, **options)
        paths.reset(start.copy(), start_time=0.0)
        end = paths.run([flow]).snapshots[-1].positions
        walk = RandomWalkTransportSolver(grid, seed=108, **options)
        walk.reset(start.copy(), 1.0, water_volume=water)
        walk.advance(packet)
        return end.tobytes(), walk.snapshot().positions.tobytes()

    baseline = run(1)
    before = executor.counters(4)
    assert run(4) == baseline
    assert executor.counters(4)[3] >= before[3] + 2 * len(start)


def test_recharge_and_sparse_wells():
    from DARCY_WARP_PACKAGE.solvers.npf662_kernels import (
        add_sparse_period_wells,
        add_surface_recharge,
        add_surface_recharge_gross,
    )

    # Include multiple entries per cell, with cancelling signed rates.
    rng = np.random.default_rng(1807)
    n, columns = 70211, 513
    cells = wp.array(rng.integers(0, 3 * columns, n, dtype=np.int32), device="cpu")
    rates = rng.normal(size=n)
    well = wp.array(rates, device="cpu")
    gross = wp.array(np.abs(rates), device="cpu")
    recharge = wp.array(rates[:columns].copy(), device="cpu")
    area = wp.array(rng.uniform(1, 3, n), device="cpu")
    for threads in (1, 4):
        q = wp.ones(3 * columns, dtype=wp.float64, device="cpu")
        g = wp.ones_like(q)
        with rust_cpu(threads=threads) as report:
            dispatch.launch(
                add_sparse_period_wells, n, [cells, well, gross, q, g, 1], device="cpu"
            )
            inputs = [cells, recharge, columns, 0.0, area, 0, 0.0]
            dispatch.launch(add_surface_recharge, n, [*inputs, q], device="cpu")
            dispatch.launch(add_surface_recharge_gross, n, [*inputs, g], device="cpu")
        result = q.numpy().tobytes(), g.numpy().tobytes()
        if threads == 1:
            baseline = result
        else:
            assert result == baseline
            assert report.parallel["ordered_batches"] == 6


def test_replay_retains_workers_and_recovers_from_error():
    # The captured command must outlive the recording scope. The last lane
    # of the first graph reads out of bounds. Its failure must cross the
    # worker barrier and the graph ABI without infecting the next replay.
    shape = (129, 97)
    x = wp.ones(shape, dtype=WP_FLOAT, device="cpu")
    y = wp.zeros_like(x)

    def record(src):
        with rust_cpu(threads=4), wp.ScopedCapture(device="cpu") as recording:
            dispatch.launch(copy_field_kernel, shape, [src, y, 97, 129], device="cpu")
        return recording.graph

    invalid = record(x[:-1])
    valid = record(x)
    with rust_cpu(threads=1):
        with pytest.raises(RuntimeError, match="graph replay"):
            dispatch.capture_launch(invalid)
        y.zero_()
        before = executor.counters(4)
        dispatch.capture_launch(valid)
        assert executor.counters(4)[0] == before[0] + 1
        np.testing.assert_array_equal(x.numpy(), y.numpy())
