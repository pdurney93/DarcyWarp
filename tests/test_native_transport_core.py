"""Physical transport verification for the implementation installed here.

The analytical and transactional cases originated with the transport prototype.
Imports and execution use only this native package and its declared dependencies.
"""

from dataclasses import asdict
import os

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.transport import (
    CoupledTransportSolver,
    ExchangeLinks,
    FlowInterval,
    StructuredGrid3D,
    TransientTransportSolver,
    TransportProblem,
    TransportSolver,
)
from DARCY_WARP_PACKAGE._transport_core.interchange import (
    import_flow_interval,
    import_transport_grid,
)


def _zero_flow(grid):
    return (
        np.zeros((grid.nz, grid.ny, grid.nx + 1)),
        np.zeros((grid.nz, grid.ny + 1, grid.nx)),
        np.zeros((grid.nz + 1, grid.ny, grid.nx)),
    )


def _constant_flow(grid, velocity, porosity=0.3):
    dx = np.diff(grid.x_faces)
    dy = np.diff(grid.y_faces)
    dz = np.diff(grid.z_faces)
    qx = np.broadcast_to(
        porosity * velocity[0] * dz[:, None, None] * dy[None, :, None],
        (grid.nz, grid.ny, grid.nx + 1),
    ).copy()
    qy = np.broadcast_to(
        porosity * velocity[1] * dz[:, None, None] * dx[None, None, :],
        (grid.nz, grid.ny + 1, grid.nx),
    ).copy()
    qz = np.broadcast_to(
        porosity * velocity[2] * dy[None, :, None] * dx[None, None, :],
        (grid.nz + 1, grid.ny, grid.nx),
    ).copy()
    return qx, qy, qz


def _inflow(velocity, concentration=0.0):
    result = {}
    for axis, value in zip("xyz", velocity):
        if value > 0.0:
            result[axis + "min"] = concentration
        elif value < 0.0:
            result[axis + "max"] = concentration
    return result


def _coordinates(grid):
    z, y, x = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    return np.stack((x, y, z), axis=-1)


def _moments(concentration, water_volume, coordinates):
    weights = (np.asarray(concentration) * water_volume).ravel()
    locations = coordinates.reshape(-1, 3)
    total = float(np.sum(weights))
    mean = np.sum(weights[:, None] * locations, axis=0) / total
    offsets = locations - mean
    covariance = np.einsum("n,ni,nj->ij", weights, offsets, offsets) / total
    return total, mean, covariance


def _assert_budget(result, *, absolute=2.0e-11):
    budget = result.budget
    expected = (
        budget.initial_mass
        + budget.boundary_in
        - budget.boundary_out
        + budget.injection
        - budget.extraction
        + budget.loading
    )
    assert abs(budget.final_mass - expected) < absolute
    assert abs(budget.mass_error) < absolute


def test_implicit_sources_and_dry_residue(subtests):
    with subtests.test(
        "single_cell_sources_extraction_and_loading_match_implicit_solution"
    ):
        _check_single_cell_sources_extraction_and_loading_match_implicit_solution()
    for backend in ["numpy", "warp"]:
        with subtests.test(
            "evaporation_to_dry_preserves_residue_loading_and_redissolution",
            backend=backend,
        ):
            _check_evaporation_to_dry_preserves_residue_loading_and_redissolution(
                backend
            )


def _check_single_cell_sources_extraction_and_loading_match_implicit_solution():
    grid = StructuredGrid3D(1, 1, 1)
    problem = TransportProblem(
        grid,
        2.0,
        *_zero_flow(grid),
        injection_rate=0.2,
        injection_concentration=3.0,
        extraction_rate=0.2,
        mass_loading_rate=0.04,
    )
    result = TransportSolver(
        problem, method="backward_euler", advection="upwind", maximum_time_step=0.1
    ).run(np.ones(grid.shape), stop_time=2.0)
    exact_discrete = 3.2 + (1.0 - 3.2) / 1.01**20
    np.testing.assert_allclose(
        result.final_concentration, exact_discrete, atol=2.0e-11, rtol=0.0
    )
    assert result.budget.injection == pytest.approx(1.2, abs=2.0e-12)
    assert result.budget.loading == pytest.approx(0.08, abs=2.0e-12)
    assert result.budget.extraction > 0.0
    _assert_budget(result)


def test_analytical_gaussian_transport(subtests):
    with subtests.test(
        "one_dimensional_advection_dispersion_matches_gaussian_solution"
    ):
        _check_one_dimensional_advection_dispersion_matches_gaussian_solution()
    with subtests.test(
        "three_dimensional_full_tensor_preserves_gaussian_covariance_orientation"
    ):
        _check_three_dimensional_full_tensor_preserves_gaussian_covariance_orientation()


def _check_one_dimensional_advection_dispersion_matches_gaussian_solution():
    grid = StructuredGrid3D(96, 1, 1, x_faces=np.linspace(0.0, 4.0, 97))
    velocity = (0.35, 0.0, 0.0)
    diffusivity = 0.03
    duration = 0.4
    sigma = 0.16
    initial = np.exp(-0.5 * ((grid.x_centres - 1.0) / sigma) ** 2)[None, None, :]
    problem = TransportProblem(
        grid,
        0.3 * grid.cell_volumes,
        *_constant_flow(grid, velocity),
        dispersion=diffusivity,
        inflow_concentrations=_inflow(velocity),
    )
    result = TransportSolver(problem).run(initial, stop_time=duration)
    variance = sigma**2 + 2.0 * diffusivity * duration
    exact = (
        sigma
        / np.sqrt(variance)
        * np.exp(-0.5 * (grid.x_centres - 1.0 - velocity[0] * duration) ** 2 / variance)
    )
    relative_l1 = np.sum(np.abs(result.final_concentration.ravel() - exact)) / np.sum(
        exact
    )
    assert relative_l1 < 0.035
    assert float(result.final_concentration.min()) >= -1.0e-13
    _assert_budget(result)


def _check_three_dimensional_full_tensor_preserves_gaussian_covariance_orientation():
    faces = np.linspace(-2.1, 2.1, 22)
    grid = StructuredGrid3D(21, 21, 21, x_faces=faces, y_faces=faces, z_faces=faces)
    coordinates = _coordinates(grid)
    sigma = 0.28
    initial = np.exp(-0.5 * np.sum(coordinates**2, axis=-1) / sigma**2)
    water = 0.3 * grid.cell_volumes
    tensor = np.array(
        [[0.040, 0.012, 0.006], [0.012, 0.025, 0.008], [0.006, 0.008, 0.018]]
    )
    problem = TransportProblem(
        grid,
        water,
        *_zero_flow(grid),
        dispersion=np.broadcast_to(tensor, grid.shape + (3, 3)).copy(),
    )
    duration = 0.5
    result = TransportSolver(problem, maximum_time_step=0.05).run(
        initial, stop_time=duration
    )
    initial_mass, initial_mean, initial_covariance = _moments(
        initial, water, coordinates
    )
    final_mass, final_mean, covariance = _moments(
        result.final_concentration, water, coordinates
    )
    expected = initial_covariance + 2.0 * tensor * duration
    assert final_mass == pytest.approx(initial_mass, abs=2.0e-11)
    np.testing.assert_allclose(final_mean, initial_mean, atol=2.0e-6, rtol=0.0)
    np.testing.assert_allclose(
        np.diag(covariance), np.diag(expected), atol=0.003, rtol=0.0
    )
    for row, column in ((0, 1), (0, 2), (1, 2)):
        assert covariance[row, column] == pytest.approx(
            expected[row, column], rel=0.10, abs=1.0e-4
        )
    exact_variance = sigma**2 * np.eye(3) + 2.0 * tensor * duration
    inverse = np.linalg.inv(exact_variance)
    exact = (
        sigma**3
        / np.sqrt(np.linalg.det(exact_variance))
        * np.exp(
            -0.5 * np.einsum("...i,ij,...j->...", coordinates, inverse, coordinates)
        )
    )
    assert np.sum(np.abs(result.final_concentration - exact)) / np.sum(exact) < 0.08
    _assert_budget(result)


def _zero_volumes(grid):
    return (
        np.zeros((grid.nz, grid.ny, grid.nx + 1)),
        np.zeros((grid.nz, grid.ny + 1, grid.nx)),
        np.zeros((grid.nz + 1, grid.ny, grid.nx)),
    )


def _packet(grid, start, end, water_start, water_end, *, face_volumes=None, **options):
    volumes = _zero_volumes(grid) if face_volumes is None else face_volumes
    return FlowInterval(start, end, water_start, water_end, *volumes, **options)


def _budget_closes(budget, absolute=3.0e-12):
    expected = (
        budget.initial_mass
        + budget.boundary_in
        - budget.boundary_out
        + budget.injection
        - budget.extraction
        + budget.loading
    )
    assert abs(budget.final_mass - expected) < absolute
    assert abs(budget.mass_error) < absolute


def _assert_snapshot_equal(actual, expected):
    for name in ("concentration", "water_volume", "solute_mass", "retained_mass"):
        np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)


def _check_evaporation_to_dry_preserves_residue_loading_and_redissolution(backend):
    if backend == "warp":
        pytest.importorskip("warp")
    grid = StructuredGrid3D(1, 1, 1)
    packets = [
        _packet(grid, 0.0, 1.0, 1.0, 0.0, evaporation_volume=1.0),
        _packet(grid, 1.0, 2.0, 0.0, 0.0, mass_loading=0.4),
        _packet(grid, 2.0, 3.0, 0.0, 2.0, injection_volume=2.0),
    ]
    device = "vulkan:0" if backend == "vulkan" else "cpu"
    result = TransientTransportSolver(grid, backend=backend, device=device).run(
        1.0, packets, output_times=[0.0, 1.0, 2.0, 3.0]
    )
    np.testing.assert_array_equal(result.states[1], 0.0)
    np.testing.assert_array_equal(result.states[2], 0.0)
    np.testing.assert_allclose(result.retained_masses[1], 1.0, atol=2.0e-12)
    np.testing.assert_allclose(result.retained_masses[2], 1.4, atol=2.0e-12)
    np.testing.assert_allclose(result.final_concentration, 0.7, atol=2.0e-12)
    np.testing.assert_allclose(result.solute_masses[-1], 1.4, atol=2.0e-12)
    np.testing.assert_array_equal(result.retained_masses[-1], 0.0)
    assert result.dry_event_steps == 2
    assert result.budget.loading == pytest.approx(0.4, abs=2.0e-12)
    _budget_closes(result.budget)


def test_three_dimensional_transient_cpu_warp_parity(subtests):
    for device in ["cpu", "cuda"]:
        for method in ["ssprk2", "backward_euler"]:
            with subtests.test(device=device, method=method):
                _check_three_dimensional_transient_cpu_warp_parity(method, device)


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires the direct Vulkan release worker")
def test_transient_vulkan_water_and_dispersion():
    _check_three_dimensional_transient_cpu_warp_parity("ssprk2", "vulkan:0")
    _check_three_dimensional_transient_cpu_warp_parity("backward_euler", "vulkan:0")
    _check_evaporation_to_dry_preserves_residue_loading_and_redissolution("vulkan")


def _check_three_dimensional_transient_cpu_warp_parity(method, device):
    wp = pytest.importorskip("warp")
    if device == "cuda" and not wp.is_cuda_available():
        pytest.skip("Actual CUDA hardware is unavailable")
    grid = StructuredGrid3D(3, 2, 2)
    start = 0.3 * grid.cell_volumes
    qx, qy, qz = _zero_volumes(grid)
    qx[..., 1] = 0.0002
    qx[..., 2] = 0.0003
    first_end = start - np.diff(qx, axis=2)
    second_end = first_end + 0.5 * np.diff(qx, axis=2)
    tensor = np.array(
        [[0.008, 0.001, 0.0008], [0.001, 0.006, 0.0005], [0.0008, 0.0005, 0.004]]
    )
    packets = [
        _packet(
            grid,
            0.0,
            0.05,
            start,
            first_end,
            face_volumes=(qx, qy, qz),
            dispersion=tensor,
        ),
        _packet(
            grid,
            0.05,
            0.10,
            first_end,
            second_end,
            face_volumes=(-0.5 * qx, qy, qz),
            dispersion=tensor,
        ),
    ]
    z, y, x = np.meshgrid(grid.z_centres, grid.y_centres, grid.x_centres, indexing="ij")
    initial = 0.3 + np.exp(-((x - 0.3) ** 2 + (y - 0.4) ** 2 + (z - 0.6) ** 2) / 0.1)
    options = dict(method=method, advection="upwind", maximum_time_step=0.025)
    reference = TransientTransportSolver(grid, **options).run(initial, packets)
    backend = None if device == "vulkan:0" else "warp"
    result = TransientTransportSolver(
        grid, backend=backend, device=device, **options
    ).run(initial, packets)
    if device == "vulkan:0":
        assert result.backend == "vulkan"
    np.testing.assert_allclose(
        result.final_concentration,
        reference.final_concentration,
        atol=2.0e-9,
        rtol=2.0e-9,
    )
    np.testing.assert_allclose(
        result.solute_masses[-1], reference.solute_masses[-1], atol=2.0e-10
    )
    np.testing.assert_array_equal(result.water_volumes[-1], reference.water_volumes[-1])
    np.testing.assert_array_equal(
        result.retained_masses[-1], reference.retained_masses[-1]
    )
    _budget_closes(reference.budget, absolute=2.0e-10)
    _budget_closes(result.budget, absolute=2.0e-10)


def test_late_interval_failure_and_external_restore_revert_complete_accepted_state(
    monkeypatch,
):
    grid = StructuredGrid3D(2, 1, 1)
    start = np.ones(grid.shape)
    end = np.array([[[0.8, 1.2]]])
    volumes = list(_zero_volumes(grid))
    volumes[0][0, 0, 1] = 0.2
    packet = _packet(grid, 0.0, 0.2, start, end, face_volumes=volumes)
    initial = np.array([[[1.0, 0.2]]])
    solver = TransientTransportSolver(
        grid, maximum_time_step=0.05, minimum_time_step=0.025
    )
    solver.reset(initial, water_volume=start)
    before = solver.snapshot()
    before_budget = asdict(solver.last_budget)
    before_water = solver.water_volume.copy()
    checkpoint = solver.checkpoint()
    original = solver.backend.trial_step
    calls = 0

    def fail_after_first_trial(*args, **kwargs):
        nonlocal calls
        calls += 1
        metrics = dict(original(*args, **kwargs))
        if calls >= 2:
            metrics["linear_converged"] = False
        return metrics

    monkeypatch.setattr(solver.backend, "trial_step", fail_after_first_trial)
    with pytest.raises(RuntimeError):
        solver.advance(packet)
    assert calls >= 3
    _assert_snapshot_equal(solver.snapshot(), before)
    np.testing.assert_array_equal(solver.water_volume, before_water)
    assert asdict(solver.last_budget) == before_budget
    assert solver.current_time == 0.0
    assert solver.accepted_steps == 0
    assert solver.rejected_steps == 0
    assert solver.dry_event_steps == 0
    monkeypatch.setattr(solver.backend, "trial_step", original)
    report = solver.advance(packet)
    assert report.accepted_steps >= 4
    reference = TransientTransportSolver(
        grid, maximum_time_step=0.05, minimum_time_step=0.025
    )
    reference.reset(initial, water_volume=start)
    reference.advance(packet)
    _assert_snapshot_equal(solver.snapshot(), reference.snapshot())
    solver.restore(checkpoint)
    _assert_snapshot_equal(solver.snapshot(), before)
    assert asdict(solver.last_budget) == before_budget
    assert solver.current_time == 0.0
    assert solver.accepted_steps == 0
    assert solver.rejected_steps == 0
    assert solver.dry_event_steps == 0


class ForeignTransportObject:
    """Represent an independently installed producer without sharing classes."""

    def __init__(self, payload):
        self.payload = payload

    def transport_payload(self):
        return self.payload


def test_exchange_identity_and_inventory(subtests):
    with subtests.test("versioned_native_exchange_conserves_one_diluted_donor_mass"):
        _check_versioned_native_exchange_conserves_one_diluted_donor_mass()
    with subtests.test(
        "interchange_owns_arrays_and_keeps_version_and_physical_rejection_gates"
    ):
        _check_interchange_owns_arrays_and_keeps_version_and_physical_rejection_gates()


def _check_versioned_native_exchange_conserves_one_diluted_donor_mass():
    surface = StructuredGrid3D(1, 1, 1)
    soil = StructuredGrid3D(1, 1, 1)
    solver = CoupledTransportSolver(
        {
            "surface": surface,
            "soil": ForeignTransportObject(soil.transport_payload()),
        }
    )
    solver.reset(
        {"surface": 1.0, "soil": 0.0}, water_volumes={"surface": 1.0, "soil": 1.0}
    )
    packets = {
        "surface": _packet(surface, 0.0, 1.0, 1.0, 1.0, injection_volume=1.0),
        "soil": ForeignTransportObject(
            _packet(soil, 0.0, 1.0, 1.0, 2.0).transport_payload()
        ),
    }
    link = ExchangeLinks("surface", [0], "soil", [0], [1.0])
    report = solver.advance(packets, [link.transport_payload()], record_exchange=True)
    state = solver.snapshot()
    np.testing.assert_allclose(state["surface"]["concentration"], 0.5, atol=2.0e-12)
    np.testing.assert_allclose(state["soil"]["concentration"], 0.25, atol=2.0e-12)
    np.testing.assert_allclose(report.exchange_masses[0], [0.5], atol=2.0e-12)
    assert report.budget.injection == report.budget.extraction == 0.0
    _budget_closes(report.budget)


def _check_interchange_owns_arrays_and_keeps_version_and_physical_rejection_gates():
    grid = StructuredGrid3D(1, 1, 1)
    packet = _packet(grid, 0.0, 1.0, 1.0, 2.0, injection_volume=1.0)
    payload = packet.transport_payload()
    restored = import_flow_interval(payload)
    payload["fields"]["injection_volume"][...] = 7.0
    np.testing.assert_array_equal(packet.injection_volume, 1.0)
    np.testing.assert_array_equal(restored.injection_volume, 1.0)
    grid_payload = grid.transport_payload()
    copied_grid = import_transport_grid(grid_payload)
    grid_payload["fields"]["x_faces"][:] += 3.0
    np.testing.assert_array_equal(grid.x_faces, [0.0, 1.0])
    np.testing.assert_array_equal(copied_grid.x_faces, grid.x_faces)
    payload["version"] = 2
    with pytest.raises(ValueError, match="version 1"):
        import_flow_interval(payload)
    payload = packet.transport_payload()
    payload["fields"].pop("extraction_volume")
    with pytest.raises(ValueError, match="fields"):
        import_flow_interval(payload)

    solver = CoupledTransportSolver({"surface": grid, "soil": grid})
    solver.reset(
        {"surface": 1.0, "soil": 0.0}, water_volumes={"surface": 1.0, "soil": 1.0}
    )
    before = solver.snapshot()
    # A well-formed envelope cannot bypass the native physical water balance.
    bad = _packet(grid, 0.0, 1.0, 1.0, 2.0).transport_payload()
    with pytest.raises(ValueError):
        solver.advance({"surface": bad, "soil": _packet(grid, 0.0, 1.0, 1.0, 1.0)}, [])
    for domain, state in solver.snapshot().items():
        _assert_snapshot_equal(state, before[domain])
    assert solver.current_time == 0.0


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires the direct Vulkan release worker")
def test_vulkan_inventory_rollback_and_updated_forcing(monkeypatch):
    grid = StructuredGrid3D(13, 7, 3)
    water = .3*grid.cell_volumes
    first = _packet(grid, 0., .1, water, 1.1*water, injection_volume=.1*water,
                    injection_concentration=2., dispersion=.002)
    second = _packet(grid, .1, .2, 1.1*water, water, extraction_volume=.1*water,
                     mass_loading=.01*water, dispersion=.002)
    initial = np.random.default_rng(47).uniform(.2, 2., grid.shape)
    options = dict(maximum_time_step=.025, minimum_time_step=.01)
    reference = TransientTransportSolver(grid, **options).run(initial, [first, second])
    solver = TransientTransportSolver(grid, device="vulkan:0", **options)
    solver.reset(initial, water_volume=water)
    solver.advance(first)
    before = solver.snapshot()
    checkpoint = solver.checkpoint()
    worker = solver.backend.worker
    trial = solver.backend.trial_step
    calls = 0

    def reject_second_step(*args, **kwargs):
        nonlocal calls
        calls += 1
        metrics = trial(*args, **kwargs)
        if calls >= 2:
            metrics["mass_after"] += 1.
        return metrics

    monkeypatch.setattr(solver.backend, "trial_step", reject_second_step)
    with pytest.raises(RuntimeError, match="mass defect"):
        solver.advance(second)
    assert solver.current_time == .1
    _assert_snapshot_equal(solver.snapshot(), before)
    monkeypatch.setattr(solver.backend, "trial_step", trial)
    report = solver.advance(second, observation_cells=[0, 151])
    assert solver.backend.worker is worker
    _budget_closes(report.budget)
    np.testing.assert_allclose(solver.snapshot()["solute_mass"], reference.solute_masses[-1], atol=1.e-12)
    np.testing.assert_allclose(report.observation_history[-1],
                               reference.final_concentration.ravel()[[0, 151]], atol=1.e-12)
    solver.restore(checkpoint)
    _assert_snapshot_equal(solver.snapshot(), before)


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a direct Vulkan worker")
def test_vulkan_changing_dispersion_stencil():
    # Adjacent off-diagonal terms cancel at one water volume. The two
    # stages can have different CSR columns while all cells remain wet.
    grid = StructuredGrid3D(3, 3, 1, x_faces=np.arange(4), y_faces=np.arange(4))
    tensor = np.tile(np.eye(3)*.1, grid.shape+(1, 1))
    tensor[..., 0, 1] = tensor[..., 1, 0] = [.01, -.01, .01]
    start = .3*grid.cell_volumes
    end = start.copy()
    end[..., 1] = .31
    packets = [
        _packet(grid, 0., .1, start, end, injection_volume=end-start, dispersion=tensor),
        _packet(grid, .1, .2, end, start, evaporation_volume=end-start, dispersion=tensor),
        _packet(grid, .2, .3, start, start, dispersion=0.),
    ]
    initial = np.random.default_rng(258).uniform(.4, .7, grid.shape)
    options = dict(method="ssprk2", advection="upwind", maximum_time_step=.1)
    reference = TransientTransportSolver(grid, **options).run(initial, packets)
    solver = TransientTransportSolver(grid, device="vulkan:0", **options)
    solver.reset(initial, water_volume=start)
    solver.advance(packets[0])
    worker = solver.backend.worker
    for packet in packets[1:]:
        solver.advance(packet)
        assert solver.backend.worker is worker
    np.testing.assert_allclose(solver.snapshot()["concentration"], reference.final_concentration,
                               atol=1.e-12, rtol=0.)
    _budget_closes(solver.last_budget)


def test_proportional_water_stages_reuse_only_wet_normal_stencils():
    grid = StructuredGrid3D(4, 2, 2, x_faces=np.array([0., 1., 1.5, 2., 4.]))
    water = .25 * grid.cell_volumes
    rates = np.full(grid.shape, .01)
    options = dict(allow_dry=True, injection_rate=rates, extraction_rate=rates,
                   dispersion=np.array([.001, .004, .002]), dispersion_boundaries={"xmin": .7})
    base = TransportProblem(grid, water, *_zero_flow(grid), **options)
    current = base
    for scale in (1.25, .5, 1.):
        current = current._stage_at_water(water * scale)
        reference = TransportProblem(grid, water * scale, *_zero_flow(grid), **options)
        assert current.dispersion_indptr is base.dispersion_indptr
        assert current.dispersion_indices is base.dispersion_indices
        for name in ("dispersion_offset", "dispersion_data", "explicit_rate", "linear_diagonal"):
            np.testing.assert_allclose(getattr(current, name), getattr(reference, name), rtol=1.e-13)
    for cell_volume in (.1, 0.):
        changed = water.copy()
        changed.flat[1] = cell_volume
        current = base._stage_at_water(changed)
        assert current.dispersion_indptr is not base.dispersion_indptr
        reference = TransportProblem(grid, changed, *_zero_flow(grid), **options)
        np.testing.assert_allclose(current.dispersion_data, reference.dispersion_data)
        np.testing.assert_allclose(current.explicit_rate, reference.explicit_rate)
