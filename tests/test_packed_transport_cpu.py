"""Independent CPU transport and multigrid checks."""

import itertools

import numpy as np
import pytest
from scipy.fft import dctn, idctn

from DARCY_WARP_PACKAGE._transport_core.transport.packed_cpu import from_links
from DARCY_WARP_PACKAGE.transport import (
    FlowInterval,
    StructuredGrid3D,
    TransientTransportSolver,
    TransportProblem,
    TransportSolver,
)


def unit_grid(nx, ny, nz):
    return StructuredGrid3D(
        nx, ny, nz, x_faces=np.arange(nx + 1), y_faces=np.arange(ny + 1), z_faces=np.arange(nz + 1)
    )


@pytest.mark.parametrize("backend", ["warp", "numpy", "rust"])
def test_auto_3d_backward_euler_against_discrete_neumann_solution(backend):
    grid = unit_grid(13, 9, 5)
    initial = np.random.default_rng(8253).uniform(0.25, 1.25, grid.shape)
    problem = TransportProblem(grid, 0.3, 0.0, 0.0, 0.0, dispersion=4.0)
    options = {
        "backend": backend,
        "method": "backward_euler",
        "advection": "upwind",
        "maximum_time_step": 0.5,
        "linear_relative_tolerance": 1.0e-11,
    }
    solver = TransportSolver(problem, **options)
    result = solver.run(initial, stop_time=1.125)
    assert solver.backend._packed is not None
    np.testing.assert_array_equal(result.step_times, [0.0, 0.5, 1.0, 1.125])
    assert abs(result.budget.mass_error) < 1.0e-9 * result.budget.initial_mass
    rate = sum(
        8.0 * (1.0 - np.cos(np.pi * k / n)) for k, n in zip(np.indices(grid.shape), grid.shape)
    )
    exact = idctn(
        dctn(initial, norm="ortho") / (1.0 + 0.5 * rate) ** 2 / (1.0 + 0.125 * rate), norm="ortho"
    )
    np.testing.assert_allclose(result.final_concentration, exact, atol=1.0e-10, rtol=0.0)


@pytest.mark.parametrize("backend", ["warp", "numpy", "rust"])
def test_changing_donor_and_dispersion_match_diagonal(backend):
    grid = unit_grid(15, 7, 2)
    initial = np.random.default_rng(330).uniform(0.2, 1.0, grid.shape)
    options = {
        "backend": backend,
        "method": "backward_euler",
        "advection": "upwind",
        "linear_relative_tolerance": 1.0e-11,
    }
    solver = TransientTransportSolver(grid, **options)
    reference = TransientTransportSolver(grid, linear_preconditioner="diagonal", **options)
    for run in (solver, reference):
        run.reset(initial, water_volume=0.5)
    for i, (flow, face, dispersion) in enumerate([(0.3, "xmin", 0.0), (-0.2, "xmax", 0.75)]):
        packet = FlowInterval(
            i,
            i + 1.0,
            0.5,
            0.5,
            flow,
            0.0,
            0.0,
            inflow_concentrations={face: 0.75},
            dispersion=dispersion,
        )
        for run in (solver, reference):
            report = run.advance(packet)
            assert abs(report.budget.mass_error) < 1.0e-9 * report.budget.initial_mass
        assert solver.backend._packed is not None
        assert reference.backend._packed is None
        np.testing.assert_allclose(
            solver.snapshot()["concentration"],
            reference.snapshot()["concentration"],
            rtol=0.0,
            atol=1.0e-10,
        )


def test_every_level_is_galerkin_and_frozen_transpose_is_dual():
    # Nonsymmetric monotone matrix, nonuniform storage, odd extents.
    shape = (3, 5, 7)
    n = np.prod(shape)
    rng = np.random.default_rng(232)
    edges = np.arange(n - 1, dtype=np.int32)
    dst, src = np.r_[edges + 1, edges], np.r_[edges, edges + 1]
    weights = rng.uniform(0.1, 4.0, src.size)
    diagonal = 1.0 + np.bincount(src, weights)
    exact = np.diag(diagonal)
    exact[dst, src] -= weights
    cycle = from_links(diagonal, dst, src, weights, shape=shape)
    offsets, parent, ptr, col, data, diag = map(np.asarray, cycle.buffers[:6])
    for a, b in itertools.pairwise(offsets):
        actual = np.diag(diag[a:b])
        for i in range(a, b):
            sl = slice(ptr[i], ptr[i + 1])
            actual[i - a, col[sl] - a] -= data[sl]
        np.testing.assert_allclose(actual, exact, rtol=1.0e-13, atol=1.0e-13)
        if b < offsets[-1]:
            groups = parent[a:b] - b
            p = np.eye(groups.max() + 1)[groups]
            exact = p.T @ exact @ p
    x, y = rng.normal(size=(2, n))
    frozen = cycle.snapshot()
    dual = frozen.snapshot(transpose=True)
    np.testing.assert_allclose(x @ cycle.numpy(y), dual.numpy(x) @ y, rtol=1.0e-12, atol=1.0e-12)
    expected = frozen.numpy(y)
    from_links(diagonal + 5.0, dst, src, weights, shape=shape, previous=cycle)
    np.testing.assert_array_equal(frozen.numpy(y), expected)


@pytest.mark.parametrize("backend", ["warp", "numpy", "rust"])
def test_coupled_exchange_uses_off_domain_donor_links(backend):
    from DARCY_WARP_PACKAGE.transport import CoupledTransportSolver, ExchangeLinks

    grid = unit_grid(7, 1, 1)
    grids = {"soil": grid, "surface": grid}
    source = np.linspace(0.1, 2.0, grid.size).reshape(grid.shape)
    packets = {
        "surface": FlowInterval(0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, injection_volume=1.0),
        "soil": FlowInterval(0.0, 1.0, 1.0, 2.0, 0.0, 0.0, 0.0),
    }
    cells = np.arange(grid.size)
    exchange = ExchangeLinks("surface", cells, "soil", cells, np.ones(grid.size))
    solver = CoupledTransportSolver(grids, backend=backend, linear_relative_tolerance=1.0e-12)
    solver.reset({"surface": source, "soil": 0.0}, water_volumes=dict.fromkeys(grids, 1.0))
    report = solver.advance(packets, [exchange], record_exchange=True)
    assert solver.backend._packed is not None
    state = solver.snapshot()
    np.testing.assert_allclose(
        state["surface"]["concentration"], 0.5 * source, atol=1.0e-11, rtol=0.0
    )
    np.testing.assert_allclose(
        state["soil"]["concentration"], 0.25 * source, atol=1.0e-11, rtol=0.0
    )
    np.testing.assert_allclose(
        report.exchange_masses[0], 0.5 * source.ravel(), atol=1.0e-11, rtol=0.0
    )
    assert abs(report.budget.mass_error) < 1.0e-10


def test_diagonal_dispersion_setup_matches_cell_assembly():
    # The scalar row accumulator is also used for full tensors and retains
    # signed cancellation before taking the absolute stability bound.
    nx, ny, nz = 9, 7, 3
    rng = np.random.default_rng(81)
    shape = nz, ny, nx
    active = rng.random(shape) > 0.2
    grid = StructuredGrid3D(
        nx,
        ny,
        nz,
        x_faces=np.arange(nx + 1) ** 1.2,
        y_faces=np.arange(ny + 1) ** 1.3,
        active=active,
    )
    water = np.where(active & (rng.random(shape) > 0.15), 0.3 * grid.cell_volumes, 0.0)
    tensor = np.zeros(shape + (3, 3))
    for j in range(3):
        tensor[..., j, j] = rng.uniform(0.05, 2.0, shape)
    problem = TransportProblem(
        grid,
        water,
        0.0,
        0.0,
        0.0,
        allow_dry=True,
        dispersion=tensor,
        dispersion_boundaries={"xmin": 0.2, "ymax": 1.0},
    )
    diag, rate = problem.linear_diagonal.copy(), problem.explicit_rate.copy()
    problem._prepare_diagonal_and_rate()
    np.testing.assert_array_equal(diag, problem.linear_diagonal)
    np.testing.assert_array_equal(rate, problem.explicit_rate)


def test_explicit_methods_do_not_select_a_linear_solver():
    grid = unit_grid(3, 2, 1)
    problem = TransportProblem(grid, 1.0, 0.0, 0.0, 0.0)
    assert not TransportSolver(problem).packed_enabled
    assert not TransientTransportSolver(grid).packed_enabled
    with pytest.raises(ValueError, match="backward_euler"):
        TransientTransportSolver(grid, linear_preconditioner="packed")
    with pytest.raises(ValueError, match="linear_preconditioner"):
        TransientTransportSolver(grid, linear_preconditioner="unknown")


def test_cpu_heat_packed_and_diagonal_match():
    from DARCY_WARP_PACKAGE.heat import HeatProperties, HeatSolver

    grid = unit_grid(13, 7, 3)
    initial = np.random.default_rng(922).uniform(-1.0, 10.0, grid.shape)
    results = []
    for choice in ("auto", "diagonal"):
        solver = HeatSolver(
            grid, HeatProperties(0.3, dry_conductivity=2.0), initial, linear_preconditioner=choice
        )
        solver.advance(
            86400.0, water_start=0.0, temperature_boundaries={"xmin": -2.0, "xmax": 10.0}
        )
        assert (solver._packed is not None) == (choice == "auto")
        results.append(solver.temperature)
    np.testing.assert_allclose(results[0], results[1], atol=1.0e-8, rtol=0.0)


def test_packed_sweep_overwrites_stale_scratch_and_resizes_for_new_links():
    # Include empty rows, a partial aggregate and an initially one-way graph.
    n = 43
    edges = np.arange(n - 3, dtype=np.int32)[::-1]
    diag = np.full(n, 5.0)
    weights = np.ones(edges.size)
    one = from_links(diag, edges, edges + 1, weights, shape=(1, 1, n))
    values = np.linspace(-2.0, 3.0, n)
    for cycle in (one, one.snapshot(transpose=True)):
        expected = cycle.numpy(values)
        for buf in cycle.buffers[-2:]:
            np.asarray(buf).fill(np.nan)
        np.testing.assert_array_equal(cycle.numpy(values), expected)
    rows = np.r_[edges, edges + 1]
    cols = np.r_[edges + 1, edges]
    data = np.r_[weights, 2.0 * weights]
    both = from_links(diag, rows, cols, data, shape=(1, 1, n), previous=one)
    assert both.buffers is not one.buffers
    fresh = from_links(diag, rows, cols, data, shape=(1, 1, n))
    np.testing.assert_array_equal(both.numpy(values), fresh.numpy(values))
    smaller = from_links(diag, edges, edges + 1, weights, shape=(1, 1, n), previous=both)
    assert smaller.buffers is both.buffers
    np.testing.assert_array_equal(smaller.numpy(values), one.numpy(values))
