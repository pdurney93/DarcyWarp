"""Algebra, physical acceptance and implicit derivatives on reduced NPF rows."""
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls
from DARCY_WARP_PACKAGE.solvers.npf662_packed import PackedHierarchy


def _action(level, vector):
    adj, weights, diagonal = level.adj.numpy(), level.weights.numpy(), level.diag.numpy()
    if level.stencil.size:
        order = level.stencil.numpy()
        adj, weights, diagonal = adj[order], weights[order], diagonal[order]
    return diagonal*vector - np.sum(weights*vector[adj], axis=1)


def test_matrix_and_exact_actions(subtests):
    for nz, direction_major in [(1, False), (3, False), (3, True)]:
        with subtests.test(
            "galerkin_and_symmetric_inverse", nz=nz, direction_major=direction_major
        ):
            _check_galerkin_and_symmetric_inverse(nz, direction_major)
    for variant in ["x", "layered", "disconnected"]:
        with subtests.test("analytical", variant=variant):
            _check_analytical(variant)
    with subtests.test("pass_through_link_keeps_exact_action"):
        _check_pass_through_link_keeps_exact_action()


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
def test_cuda_point_sweeps_preserve_galerkin_and_symmetry():
    for nz in (1, 3):
        _check_galerkin_and_symmetric_inverse(nz, True, device="cuda:0")


def _check_galerkin_and_symmetric_inverse(nz, direction_major, *, lines=False, short=False, device="cpu"):
    # Odd extents, holes, two separate components, anisotropy, CHD rows.
    shape = (nz, 19, 27)
    grid = np.arange(np.prod(shape)).reshape(shape)
    active = grid % 17 != 7
    active[:, :, 12] = False
    fixed = active & (grid % 19 == 0)
    rows = np.flatnonzero(active & ~fixed)
    rng = np.random.default_rng(548)
    c = rng.uniform(.1, 5., (grid.size, 3))
    anchor = rng.uniform(.1, 1., grid.size)
    left = np.full_like(c, -1, dtype=np.int32)
    right = left.copy()
    for axis in range(3):
        neighbours = np.moveaxis(grid, 2-axis, 0)
        a, b = neighbours[:-1], neighbours[1:]
        both = active.ravel()[a] & active.ravel()[b]
        right[a[both], axis] = b[both]
        left[b[both], axis] = a[both]
    w = SimpleNamespace(active_snapshot=active, fixed_snapshot=fixed, shape=shape, device=device,
                        c0=wp.array(c, device=device), left=wp.array(left, device=device),
                        right=wp.array(right, device=device), previous_operator_tangent=wp.array(anchor, device=device))
    controls = NPF662KCycleControls(coefficient_state="current" if lines else "saturated")
    mg = PackedHierarchy(w, controls, direction_major=direction_major, short_lines=short)
    assert mg.invalid_count == 0
    assert len(mg.levels) >= 3
    u = rng.normal(size=rows.size)
    v = rng.normal(size=rows.size)
    full = np.zeros(grid.size)
    full[rows] = u
    expected = anchor*full
    i, axis = np.nonzero(right >= 0)
    j = right[i, axis]
    flux = (full[i] - full[j])*c[i, axis]
    np.add.at(expected, i, flux)
    np.add.at(expected, j, -flux)
    fine = mg.levels[0]
    np.testing.assert_allclose(_action(fine, u), expected[rows], atol=1.e-13)
    for child, parent in zip(mg.levels[:-1], mg.levels[1:], strict=True):
        ids = child.parent.numpy()
        p = rng.normal(size=parent.n)
        restricted = np.bincount(ids, weights=_action(child, p[ids]))
        np.testing.assert_allclose(restricted, _action(parent, p), atol=1.e-13)
    # The CUDA point RHS follows the red/black stencil. The solution
    # and the physical oracle above both retain compact DIS order.
    order = slice(None)
    if fine.stencil.size:
        order = np.concatenate((fine.red.numpy(), fine.black.numpy()))
        np.testing.assert_array_equal(fine.stencil.numpy()[order], np.arange(rows.size))
    fine.b.assign(u[order])
    mg._cycle(0)
    mu = fine.x.numpy().copy()
    fine.b.assign(v[order])
    mg._cycle(0)
    mv = fine.x.numpy().copy()
    assert u @ mu > 0. and v @ mv > 0.
    np.testing.assert_allclose(u @ mv, v @ mu, rtol=1.e-12, atol=1.e-13)
    if lines:
        for _ in range(2):
            for level in mg.levels:
                adj = level.adj.numpy()
                weights = level.weights.numpy()
                np.testing.assert_array_equal(level.below.numpy(), weights[:, 2]*level.inv.numpy())
                for indices, offsets in ((level.red, level.red_starts), (level.black, level.black_starts)):
                    ordered = indices.numpy()
                    bounds = offsets.numpy()
                    assert bounds[0] == 0 and bounds[-1] == len(ordered)
                    assert (np.diff(bounds) > 0).all()
                    first, last = ordered[bounds[:-1]], ordered[bounds[1:]-1]
                    assert not np.any(weights[first, 5]) and not np.any(level.below.numpy()[last])
                    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
                        block = ordered[lo:hi]
                        np.testing.assert_array_equal(adj[block[:-1], 2], block[1:])
            if fine.row_views is not None:
                # Same V-cycle with a separate thread per segment as on CUDA.
                fine.b.assign(u)
                mg._cycle(0)
                grouped = fine.x.numpy().copy()
                if short:
                    # Includes different indices for red child restriction.
                    assert fine.red_factors is not None
                    plain = PackedHierarchy(w, controls, direction_major=True)
                    plain.levels[0].b.assign(u)
                    plain._cycle(0)
                    assert plain.levels[0].x.numpy().tobytes() == grouped.tobytes()
                    plain.close()
                views = [level.row_views for level in mg.levels]
                for level in mg.levels:
                    level.row_views = None
                mg._cycle(0)
                assert fine.x.numpy().tobytes() == grouped.tobytes()
                for level, view in zip(mg.levels, views, strict=True):
                    level.row_views = view
            w.c0.assign(rng.uniform(.1, 5., c.shape))
            mg.refresh(w)
        # A switch in either direction must replace captured scalar bindings.
        # Reuse the same irregular topology and coefficients in all three solves.
        original = [(l.weights.numpy().copy(), l.anchor.numpy().copy()) for l in mg.levels]
        invalidations = []
        w.flexible = SimpleNamespace(invalidate_graphs=lambda: invalidations.append(True))
        for transient in (True, False):
            w.transient = transient
            mg.refresh(w)
            mg.refresh(w)
            assert mg.coarse_gain == (1. if transient else 1.5)
            assert mg.invalid_count == 0
            for depth, (level, (weights, anchors)) in enumerate(zip(mg.levels, original, strict=True)):
                expected = weights.copy()
                if transient:
                    expected[:, [0, 1, 3, 4]] *= .5**depth
                np.testing.assert_array_equal(level.weights.numpy(), expected)
                np.testing.assert_array_equal(level.anchor.numpy(), anchors)
            fine.b.assign(u)
            mg._cycle(0)
            mu = fine.x.numpy().copy()
            fine.b.assign(v)
            mg._cycle(0)
            mv = fine.x.numpy().copy()
            assert u @ mu > 0. and v @ mv > 0.
            np.testing.assert_allclose(u @ mv, v @ mu, rtol=1.e-12, atol=1.e-13)
        assert len(invalidations) == 2
    mg.close()


def _case(variant, nz=3, ny=9, nx=17):
    from working_tests.validate_npf662_confined import make_case
    return make_case(shape=(nz, ny, nx), spacing=(2., 3., 1.), variant=variant,
                     end_heads=(12., 9.), contrast=(-1., 1.), source=-.2,
                     seed=561, layer_kz=(.1, .2, 3.))


def _solve(case, **kwargs):
    from working_tests.validate_npf662_confined import make_gpu_model
    with make_gpu_model(case=case, device="cpu") as model:
        return model.solve(npf_profile="strict", acceptance_mode="independent", npf_preconditioner="kcycle",
                           npf_final_relative_tolerance=1.e-11, **kwargs)


def _check_analytical(variant):
    case = _case(variant)
    h, info = _solve(case, npf_layout="packed")
    assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
    assert info["krylov_method"] == "PCG" and info["npf_layout"] == "packed"
    assert all(row["true_residual"] <= row["target"] for row in info["linear_history"])
    mask = case.active != 0
    np.testing.assert_allclose(h[mask], case.values[mask], atol=1.e-8, rtol=0.)


def test_native_flux_and_transient_history(subtests, pinned_mf6, tmp_path_factory):
    with subtests.test("mf6_conductivity_and_flux"):
        _check_mf6_conductivity_and_flux(pinned_mf6, tmp_path_factory.mktemp("model"))
    with subtests.test("transient_mf6_mixed"):
        _check_transient_mf6_mixed(pinned_mf6, tmp_path_factory.mktemp("model"))


def _check_mf6_conductivity_and_flux(pinned_mf6, tmp_path):
    from DARCY_WARP_PACKAGE.validation.npf662_mf6 import run_reference_mf6
    from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference
    case = _case("masked")
    native, result, fields = run_reference_mf6(case=case, directory=tmp_path/"mf6", executable=pinned_mf6)
    h, info = _solve(case, npf_layout="packed")
    reference = NPF662Reference(case=case)
    check, physical = reference.evaluate(head=h)
    assert result["independent_conservation"] and info["converged"] and check["independent_accepted"]
    error = np.max(np.abs(h[reference.free] - native[reference.free]))
    flux_error = np.max(np.abs(physical["flux"]-fields["flux_native"]))
    print("MF6 maximum errors", error, flux_error)
    assert error < 1.e-7 and flux_error < 1.e-7


def test_derivatives_and_history(subtests):
    for convertible, transient, route in [
        (False, True, False),
        (True, True, False),
        (True, False, True),
    ]:
        with subtests.test(
            "derivatives", convertible=convertible, transient=transient, route=route
        ):
            _check_derivatives(convertible, transient, route)
    with subtests.test("history_refresh_and_rebinding"):
        _check_history_refresh_and_rebinding()


def _check_derivatives(convertible, transient, route):
    from working_tests.npf_adjoint import run
    options = dict(convertible=convertible, transient=transient, packages=convertible,
                   streams=route, structures=route, storage=route, advance=route, dt=4. if route else .25)
    # run checks the full joint dot product including direct flux and CHD terms.
    reference, expected = run(gradients=True, **options)
    base, v = run(layout="packed", gradients=True, restore=not route, **options)
    np.testing.assert_allclose(base, reference, atol=1.e-8, rtol=1.e-8)
    np.testing.assert_allclose(v, expected, atol=1.e-8, rtol=1.e-8)
    step = 1.e-4
    fd = (run(layout="packed", perturb=step, **options)
          - run(layout="packed", perturb=-step, **options))/(2.*step)
    error = np.linalg.norm(v-fd)/np.linalg.norm(fd)
    print("Directional relative error", error)
    assert error < 1.e-5


def _check_history_refresh_and_rebinding():
    from working_tests.validate_npf662_confined import make_gpu_model
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
    case = _case("masked")
    with make_gpu_model(case=case, device="cpu") as model:
        opts = dict(npf_layout="packed", acceptance_mode="independent", npf_preconditioner="kcycle")
        steady, info = model.solve(npf_profile="strict", **opts)
        assert info["converged"]
        op = NPFLinearization(model)
        previous = op.checkpoint()
        response = op.jvp(dict(source=case.source))
        h, history = model.solve_transient_npf(npf_profile="strict", dt=[.2, 2., .5], head_prev=steady,
            ss=.001, sy=0., source_factors=[.5, 2., 1.], **opts)
        for step in history["periods"]:
            assert step["converged"] and step["npf_layout"] == "packed"
            assert step["multigrid"]["hierarchy_reused"]
            settings = step["effective_solver_settings"]
            assert settings["npf_profile"] == "strict"
            assert settings["restart"] == step["krylov_restart"]
            assert settings["hierarchy"] == step["multigrid"]
            assert settings["convergence"] == history["final_acceptance_thresholds"]
        op.refresh(conductivity_changed=False)
        op.restore(previous)
        np.testing.assert_allclose(response, op.jvp(dict(source=case.source)), atol=1.e-9, rtol=1.e-9)
        op.close()
        model.update_K_fields(kx_field=case.kx*1.2, ky_field=case.ky, kz_field=case.kz*.9)
        new, info = model.solve(npf_profile="strict", **opts)
        assert info["multigrid"]["hierarchy_reused"] and info["converged"]
        dense, check = model.solve(npf_profile="strict", npf_preconditioner="kcycle", npf_layout="dense",
                                   acceptance_mode="independent")
        assert check["converged"] and check["npf_layout"] == "dense"
        np.testing.assert_allclose(new, dense, atol=1.e-7, rtol=0.)
    with make_gpu_model(case=case, device="cpu") as model:
        baseline, history = model.solve_transient_npf(npf_profile="strict", dt=[.2, 2., .5], head_prev=steady,
            ss=.001, sy=0., source_factors=[.5, 2., 1.], acceptance_mode="independent", npf_layout="dense")
        assert history["converged"]
        np.testing.assert_allclose(h, baseline, atol=1.e-7, rtol=0.)


def _check_pass_through_link_keeps_exact_action():
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D
    shape = (3, 1, 2)
    active = np.ones(shape, dtype=bool)
    active[1] = False
    fixed = np.zeros_like(active)
    fixed[:, :, 0] = active[:, :, 0]
    head = np.broadcast_to(np.array([4., 3., 2.])[:, None, None], shape).copy()
    initial = head.copy()
    initial[0, 0, 1] = 3.7
    k = np.ones(shape)
    z = np.broadcast_to(np.arange(3., -1., -1.)[:, None, None], (4, 1, 2)).copy()
    with WarpDarcySolver3D(nx=2, ny=1, nz=3, dx=1., dy=1., device="cpu",
                           formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle") as model:
        model.build_from_layers(z_interfaces=z, kx_field=k, ky_field=k, kz_field=k, active=active,
                                pass_through=~active, bc_mask=fixed, bc_values=head, initial_head=initial)
        h, info = model.solve(acceptance_mode="independent")
        dense, baseline = model.solve(npf_layout="dense", acceptance_mode="independent")
        assert info["converged"] and baseline["converged"]
        assert info["npf_layout"] == "packed" and info["krylov_method"] == "FGMRES"
        np.testing.assert_allclose(h, dense, atol=1.e-10)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("graphs", [True, False])
def test_packed_cuda(graphs):
    from working_tests.validate_npf662_confined import make_gpu_model
    from DARCY_WARP_PACKAGE.solvers.npf662_adjoint import NPFLinearization
    case = _case("masked")
    results = []
    for device in ("cpu", "cuda:0"):
        with make_gpu_model(case=case, device=device) as model:
            h, info = model.solve(npf_layout="packed", npf_krylov_method="fgmres",
                npf_kcycle_controls=NPF662KCycleControls(use_cuda_graph=graphs),
                acceptance_mode="independent")
            assert info["npf_layout"] == "packed" and info["converged"]
            if device != "cpu" and wp.is_conditional_graph_supported():
                assert bool(info["fgmres_graph_solves"]) == graphs
            op = NPFLinearization(model)
            results.append((h, op.jvp(dict(source=case.source)), op.vjp(case.source, fields=["source"])["source"]))
            if device != "cpu" and graphs and wp.is_conditional_graph_supported():
                # Replay in both directions with new seeds. Restoring a
                # checkpoint replaces the derivative arrays under both.
                captures = op.krylov.restart_graphs.copy()
                assert len(captures) == 2
                for restored in (False, True):
                    if restored:
                        op.restore(op.checkpoint())
                    tangent = op.jvp(dict(source=-case.source))
                    gradient = op.vjp(-case.source, fields=["source"])["source"]
                    np.testing.assert_allclose(tangent, -results[-1][1], atol=1.e-10, rtol=1.e-9)
                    np.testing.assert_allclose(gradient, -results[-1][2], atol=1.e-10, rtol=1.e-9)
                    assert op.krylov.restart_graphs.keys() == captures.keys()
                    for key, graph in captures.items():
                        assert (op.krylov.restart_graphs[key] is graph) != restored
            op.close()
    for cpu, gpu in zip(*results, strict=True):
        np.testing.assert_allclose(cpu, gpu, atol=5.e-8, rtol=1.e-6)


def test_dry_and_isolated_equations(subtests):
    for initial in [-0.2, 1e-08]:
        with subtests.test("dry_source_safeguards", initial=initial):
            _check_dry_source_safeguards(initial)
    with subtests.test("isolated_equation_and_layout_selection"):
        _check_isolated_equation_and_layout_selection()


def _check_dry_source_safeguards(initial):
    from DARCY_WARP_PACKAGE.validation.npf662_benchmark_cases import make_layered_dry_source
    case = make_layered_dry_source(initial=initial)
    for layout in ("dense", "packed"):
        head, info = _solve(case, unconfined=True, npf_layout=layout)
        assert info["converged"] and info["independent_acceptance"]["local_balance_valid"]
        # The linear branch of the smoothed upstream fraction is
        # (h-eps)/(2*(1-eps)). Solve (8/3)*fraction*h = 1 exactly.
        eps = 1.e-6
        expected = .5*(eps + np.sqrt(eps**2 + 3.*(1.-eps)))
        np.testing.assert_allclose(head[0, 0, 0], expected, atol=1.e-9, rtol=0.)
        if initial < 0.:
            attempts = info["outer_history"][0]["attempts"]
            assert any(item.get("zero_rows") for item in attempts)


def _check_isolated_equation_and_layout_selection():
    from working_tests.validate_npf662_confined import make_gpu_model
    case = _case("disconnected", nz=1, ny=65, nx=80)
    with make_gpu_model(case=case, device="cpu") as model:
        _, info = model.solve(npf_layout="auto", npf_preconditioner="kcycle")
        assert info["npf_layout"] == "packed" and info["converged"]
        _, info = model.solve(npf_layout="packed", npf_kcycle_controls=NPF662KCycleControls(
            cached_line_factors=True, preconditioner_precision="float32"))
        assert info["npf_layout"] == "dense" and "mixed precision" in info["layout_reason"]
        with pytest.raises(ValueError, match="npf_layout"):
            model.solve(npf_layout="invalid")
    case = _case("x", nz=1, ny=3, nx=5)
    case.active[:, :, [1, 3]] = 0
    case.source[0, 1, 2] = .1
    with pytest.raises(ValueError, match="Ungrounded"):
        _solve(case, npf_layout="packed")


def _check_transient_mf6_mixed(pinned_mf6, tmp_path):
    from dataclasses import replace
    from DARCY_WARP_PACKAGE.validation.npf662_transient_mf6 import run_transient_mf6
    from working_tests.validate_npf662_confined import make_gpu_model
    base = _case("masked")
    types = np.zeros_like(base.active)
    types[0] = 1
    case = replace(base, cell_type=types, top=9.6, initial=base.values.copy())
    schedule = [.8, 1.2, .6]
    arrays, result = run_transient_mf6(case=case, directory=tmp_path/"mf6", executable=pinned_mf6,
        source_factors=schedule, dt=.25, ss=.001, sy=.16, executable_sha256=None,
        head_tolerance=1.e-11, residual_tolerance=1.e-10)
    assert result["passed"]
    with make_gpu_model(case=case, device="cpu") as model:
        h, history = model.solve_transient_npf(dt=.25, head_prev=case.initial, ss=.001, sy=.16,
            source_factors=schedule, npf_layout="packed", top_elevation=case.top,
            npf_cell_type=types, unconfined=True, acceptance_mode="independent",
            npf_final_relative_tolerance=1.e-10)
        assert history["converged"] and len(history["periods"]) == len(schedule)
        assert all(step["npf_layout"] == "packed" for step in history["periods"])
        mask = case.active != 0
        error = np.max(np.abs(h[:, mask]-arrays["heads"][:, mask]))
        print("Transient MF6 maximum head error", error)
        assert error < 1.e-7


@pytest.mark.parametrize("nz", [1, 3])
def test_default_cpu_layout_and_explicit_direct_solver(nz):
    from working_tests.validate_npf662_confined import make_gpu_model

    case = _case("x", nz=nz)
    with make_gpu_model(case=case, device="cpu") as model:
        head, info = model.solve(npf_profile="strict", acceptance_mode="independent")
        assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
        assert info["npf_layout"] == "packed" and info["multigrid"]["cycle_kind"] == "v"
        reference, dense = model.solve(npf_profile="strict", npf_layout="dense", acceptance_mode="independent")
        assert dense["converged"] and dense["npf_layout"] == "dense"
        np.testing.assert_allclose(head, reference, atol=1.e-7, rtol=0.)


def test_cpu_import_explicit_auto_matches_default():
    from DARCY_WARP_PACKAGE.mf6_import import _import_solver_options

    grid = SimpleNamespace(
        shape=(1, 9, 17), active=np.ones((1, 9, 17), bool),
        cell_type=np.zeros((1, 9, 17), np.int32), periods=((False, 1.),),
        packages=(), pass_through=None,
    )
    for kwargs in ({}, {"npf_layout": "auto"}):
        _, options = _import_solver_options(
            model=grid, device="cpu", precision="float64", solver_options=kwargs,
        )
        assert options["npf_layout"] == "auto"
        assert options.get("npf_kcycle_controls") is None


@pytest.mark.parametrize("direction_major", [False, True])
def test_packed_vertical_blocks_are_symmetric_and_galerkin(direction_major):
    _check_galerkin_and_symmetric_inverse(5, direction_major, lines=True)


@pytest.mark.parametrize("nz", [2, 3])
def test_short_columns_match_segment_solves_after_refresh(nz):
    _check_galerkin_and_symmetric_inverse(nz, False, lines=True, short=True)


def _column_workspace(mask):
    """One free footprint in all layers, including any prescribed columns."""
    shape = (3, *mask.shape)
    active = np.broadcast_to(mask != 0, shape).copy()
    fixed = np.broadcast_to(mask == 2, shape).copy()
    grid = np.arange(active.size).reshape(shape)
    left = np.full((grid.size, 3), -1, dtype=np.int32)
    right = left.copy()
    for axis in range(3):
        faces = np.moveaxis(grid, 2-axis, 0)
        a, b = faces[:-1], faces[1:]
        valid = active.ravel()[a] & active.ravel()[b]
        right[a[valid], axis] = b[valid]
        left[b[valid], axis] = a[valid]
    rng = np.random.default_rng(391)
    return SimpleNamespace(shape=shape, device="cpu", active_snapshot=active, fixed_snapshot=fixed,
                           left=wp.array(left, device="cpu"), right=wp.array(right, device="cpu"),
                           c0=wp.array(rng.uniform(.001, 10., right.shape), device="cpu"),
                           previous_operator_tangent=wp.array(rng.uniform(.5, 2., grid.size), device="cpu"))


@pytest.mark.parametrize("kind", ["mixed", "red", "black"])
def test_three_layer_columns_match_general_thomas(kind):
    from DARCY_WARP_PACKAGE._rust.dispatch import using_warp_cpu

    # Uneven aggregates at the edges, an interior CHD and a disconnected strip.
    mask = np.ones((17, 23), dtype=np.int32)
    mask[:, 11] = 0
    mask[::3, ::4] = 2
    if kind != "mixed":
        mask = np.array([[1, 0, 1]] if kind == "red" else [[0, 1, 0]])
    w = _column_workspace(mask)
    controls = NPF662KCycleControls(levels=6, coefficient_state="current", cycle_kind="v")
    cached = PackedHierarchy(w, controls, direction_major=False, short_lines=True)
    parallel = PackedHierarchy(w, controls, direction_major=True)
    general = PackedHierarchy(w, controls, direction_major=True)
    # Force the original one-thread-per-segment path on the identical grid.
    general.three_layers = False
    assert parallel.three_layers and all(lev.column_x is None for lev in parallel.levels)
    if using_warp_cpu():
        for lev in cached.levels:
            assert lev.column_x.size*3 == lev.n
            assert lev.red_links.size*3 == lev.red.size
            assert lev.black_links.size*3 == lev.black.size
    rng = np.random.default_rng(851)
    n = cached.rows.size
    scale = wp.array(rng.uniform(.25, 10., w.active_snapshot.size), device="cpu")
    src = wp.array(rng.normal(size=n), device="cpu")
    vector = wp.empty_like(src)
    out = wp.empty_like(src)
    for transient in (False, True, False):
        w.transient = transient
        w.c0.assign(rng.uniform(.001, 100., w.c0.shape))
        for mg in (general, parallel, cached):
            mg.refresh(w)
            mg.refresh(w)
            assert not mg.invalid_count
            for lev, ref in zip(mg.levels, general.levels, strict=True):
                np.testing.assert_array_equal(lev.inv.numpy(), ref.inv.numpy())
                np.testing.assert_array_equal(lev.below.numpy(), ref.below.numpy())
        for length in (2.75, 0.):
            norm = wp.array(np.array([length]), device="cpu")
            for mg in (general, parallel, cached):
                out.fill_(float("nan"))
                vector.fill_(float("nan"))
                mg.enqueue_normalized(src=src, norm=norm, index=0, vector=vector, out=out, diagonal=scale)
                assert np.isfinite(out.numpy()).all()
                result = (vector.numpy().tobytes(), out.numpy().tobytes())
                if mg is general:
                    expected = result
                else:
                    assert result == expected
                out.fill_(float("nan"))
                mg.enqueue_apply(vector=vector, out=out, diagonal=scale, free=None, rows=None, slots=None)
                assert out.numpy().tobytes() == expected[1]
    for mg in (general, parallel, cached):
        mg.close()


@pytest.mark.parametrize("anchors", [[-.25, -.8, 1.], [1., 0., -.5]])
def test_three_layer_columns_reject_invalid_pivots_and_recover(anchors):
    w = _column_workspace(np.ones((1, 1), dtype=np.int32))
    w.c0.fill_(1.)
    controls = NPF662KCycleControls(coefficient_state="current")
    mg = PackedHierarchy(w, controls, short_lines=True)
    for _ in range(2):
        # Every cell diagonal is positive. Elimination alone exposes
        # a nonpositive second or third pivot in this column.
        w.previous_operator_tangent.assign(np.array(anchors))
        mg.refresh(w)
        assert mg.invalid_count and np.all(mg.levels[0].diag.numpy() > 0)
        w.previous_operator_tangent.fill_(1.)
        mg.refresh(w)
        assert not mg.invalid_count
        mg.levels[0].b.fill_(1.)
        mg._cycle(0)
        np.testing.assert_allclose(mg.levels[0].x.numpy(), 1., rtol=1.e-14)
    mg.close()


def test_three_layer_columns_require_matching_free_masks():
    w = _column_workspace(np.ones((4, 5), dtype=np.int32))
    # Same count of free cells per plane, different positions.
    for i in range(3):
        w.fixed_snapshot[i, 1, i] = True
    controls = NPF662KCycleControls(coefficient_state="current")
    for major in (False, True):
        mg = PackedHierarchy(w, controls, direction_major=major, short_lines=True)
        assert not mg.three_layers and all(lev.column_x is None for lev in mg.levels)
        mg.close()


@pytest.mark.parametrize("shape", [
    (1, 1, 1), (1, 3, 11), (2, 7, 1), (3, 5, 7), (4, 9, 8), (5, 1, 13), (11, 13, 17),
])
@pytest.mark.parametrize("device,direction_major", [
    ("cpu", False), ("cpu", True),
    pytest.param("cuda:0", True, marks=pytest.mark.skipif(
        not wp.is_cuda_available(), reason="CUDA unavailable")),
])
def test_cached_jacobian_matches_exact_faces(monkeypatch, shape, device, direction_major):
    from DARCY_WARP_PACKAGE.solvers import npf662_packed as packed
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662Workspace

    # An irregular free-row map with CHDs, gaps and long vertical links.
    rng = np.random.default_rng(691)
    cells = np.arange(np.prod(shape)).reshape(shape)
    active = cells % 13 != 5
    if shape[0] >= 3:
        active[1:-1, 0, 0] = False
        active[-1, 0, 0] = True
    if shape[2] > 8:
        active[:, :, 6] = False
    fixed = active & (cells % 9 == 1)
    fixed[:, 0, 0] = False
    left = np.full((cells.size, 3), -1, dtype=np.int32)
    right = left.copy()
    for a in range(3):
        along = np.moveaxis(cells, 2-a, 0)
        i, j = along[:-1], along[1:]
        both = active.ravel()[i] & active.ravel()[j]
        right[i[both], a] = j[both]
        left[j[both], a] = i[both]
    if shape[0] >= 3:
        right[0, 2] = cells[-1, 0, 0]
        left[cells[-1, 0, 0], 2] = 0

    def data(values):
        return wp.array(values, device=device)

    w = SimpleNamespace(
        shape=shape, device=device, active_snapshot=active, fixed_snapshot=fixed,
        left=data(left), right=data(right), free=data((active & ~fixed).ravel().astype(np.int32)),
        dl=data(rng.normal(size=left.shape)), dr=data(rng.normal(size=left.shape)),
        c=data(rng.random(left.shape)), c0=data(rng.random(left.shape)),
        scale=data(rng.uniform(.1, 5., cells.size)), mode=data(np.zeros(1, np.int32)),
        rhs=data(np.ones(cells.size)),
        jv_counter=data(np.zeros(1, np.int64)),
        previous_operator_tangent=data(rng.random(cells.size)),
        linear_operator_tangent=data(rng.random(cells.size)),
    )
    mg = PackedHierarchy(w, NPF662KCycleControls(coefficient_state="current"),
                         direction_major=direction_major)
    if direction_major:
        # Exercise CUDA's one-row-per-lane schedule even on CPU-only builders.
        mg.serial_warp = False
    launches = []
    launch = packed._launch_kernel

    def track(kernel, **kwargs):
        launches.append(kernel)
        return launch(kernel, **kwargs)

    monkeypatch.setattr(packed, "_launch_kernel", track)
    graph = None
    before = mg.allocated_bytes()
    x = data(rng.normal(size=mg.rows.size))
    actual, reference = wp.empty_like(x), wp.empty_like(x)
    for mode in (1, 0, 2, 1):
        w.mode.fill_(mode)
        w.dl.assign(rng.normal(size=left.shape))
        w.dr.assign(rng.normal(size=left.shape))
        w.c.assign(rng.random(left.shape))
        w.c0.assign(rng.random(left.shape))
        w.scale.assign(rng.uniform(.1, 5., cells.size))
        w.linear_operator_tangent.assign(rng.random(cells.size))
        mg.prepare_arnoldi(w)
        width = 4 if direction_major and shape[0] == 1 else 6
        assert mg.allocated_bytes() - before == mg.rows.size * (width*4 + (2*width+2)*8)
        x.assign(rng.normal(size=mg.rows.size))
        actual.fill_(float("nan"))
        if graph is None:
            mg.arnoldi_action(w, x, actual)
            if device != "cpu" or packed.using_warp_cpu():
                with wp.ScopedCapture(device=device) as capture:
                    mg.arnoldi_action(w, x, actual)
                graph = capture.graph
        else:
            wp.capture_launch(graph)
        NPF662Workspace.compact_matvec(w, vector=x, out=reference, rows=mg.rows, slots=mg.slots)
        np.testing.assert_array_equal(actual.numpy(), reference.numpy())
    assert w.jv_counter.numpy()[0] == 4

    # Include empty rows with a nonzero RHS, empty rows with a zero RHS,
    # and rows with only the external tangent left. Count only free rows.
    from DARCY_WARP_PACKAGE.solvers.npf662_kernels import impossible_linear_rows
    for field in (w.dl, w.dr, w.c, w.c0):
        field.zero_()
    rhs = (cells.ravel() % 3 != 2).astype(float)
    tangent = (cells.ravel() % 5 == 1).astype(float)
    w.rhs.assign(rhs)
    w.linear_operator_tangent.assign(tangent)
    expected = np.count_nonzero(w.free.numpy() & (rhs != 0.) & (tangent == 0.))
    assert expected > 0
    for mode in (0, 1, 2):
        w.mode.fill_(mode)
        direct = data(np.zeros(1))
        fused = data(np.zeros(1))
        wp.launch(impossible_linear_rows, dim=cells.size, device=device,
                  inputs=[w.rhs, w.free, w.left, w.right, w.dl, w.dr, w.c, w.c0,
                          mode, direct, w.linear_operator_tangent])
        mg.prepare_arnoldi(w, impossible=fused)
        assert direct.numpy()[0] == fused.numpy()[0] == expected
    assert launches.count(packed._jacobian_links) == 1
    assert launches.count(packed._pack_jacobian) == 7
    mg.close()


@pytest.mark.parametrize("nz", [1, 4])
def test_cached_jacobian_without_vertical_smoother(monkeypatch, nz):
    """Check the public path with and without space for the cache."""
    from DARCY_WARP_PACKAGE.solvers import npf662_packed as packed
    from working_tests.validate_npf662_confined import make_gpu_model

    case = _case("x", nz=nz, ny=53 if nz == 1 else 13, nx=67)
    # Separate horizontal bands, each grounded on both sides.
    case.active[:, 2::3] = 0
    case.fixed[:, 2::3] = 0
    results = []
    for cached in (True, False):
        if not cached:
            monkeypatch.setattr(packed, "_packed_saving", lambda w, controls: 0)
        with make_gpu_model(case=case, device="cpu") as model:
            for dt in (.25, .5):
                heads, info = model.solve(npf_layout="packed", npf_krylov_method="fgmres",
                                          transient=True, dt=dt, ss=.0001, sy=0., head_prev=case.initial,
                                          acceptance_mode="independent")
                assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
                assert info["npf_layout"] == "packed" and info["krylov_method"] == "FGMRES"
                mg = info["multigrid"]
                assert mg["packed_jacobian"] == cached
                assert mg["smoother"] != "vertical_line_red_black"
                assert all(r["true_residual"] <= r["target"] for r in info["linear_history"])
                results.append(heads.copy())
    for actual, reference in zip(results[:2], results[2:], strict=True):
        np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("device,stage,masked,nz", [
    ("cpu", "prescribed", False, 3), ("cpu", "routed", False, 3), ("cpu", "none", False, 3),
    ("cpu", "prescribed", True, 3), ("cpu", "prescribed", "sparse", 3),
    ("cpu", "prescribed", True, 2), ("cpu", "none", True, 5), ("cpu", "routed", True, 9),
    pytest.param("cuda:0", "prescribed", True, 3, marks=pytest.mark.skipif(
        not wp.is_cuda_available(), reason="CUDA unavailable")),
])
def test_packed_mixed_boundaries(device, stage, masked, nz):
    from DARCY_WARP_PACKAGE._rust.dispatch import using_warp_cpu
    from DARCY_WARP_PACKAGE.physics.sfr import Reach, SFRNetwork, SFRPackage
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    nz, ny, nx = shape = (nz, 17 if masked == "sparse" else 9, 15 if nz == 2 else 12)
    z, _, x = np.indices(shape)
    active = np.ones(shape, bool)
    active[1:-1, 4, 7] = False
    active[1, 4, 8] = False
    if masked:
        active[:, 5:, 1:-1] = False
    through = np.zeros_like(active)
    through[1:-1, 4, 7] = True
    head = 8.6 - 0.02*x
    reaches = [
        Reach(10., 2., 8., .5, .1, .001, .03, (0, 2, 2)),
        Reach(10., 2., 7., .5, .01, .001, .03, (0, 2, 5)),
    ]
    network = SFRNetwork(reaches, [(0, 1, 1.)])
    streams = ()
    if stage != "none":
        fixed = dict(reach_status=[-1, -1], constant_stage=[11., 8.]) if stage == "prescribed" else {}
        streams = (SFRPackage(network, inflow=[.1, 0.], lateral=[0., 0.], **fixed),)
    with WarpDarcySolver3D(nx=nx, ny=ny, nz=nz, dx=5., device=device,
                           formulation="mf6_6_6_2_npf", implementation="fast") as model:
        model.build_from_layers(
            z_interfaces=np.broadcast_to(10.-5.*np.arange(nz + 1)[:, None, None], (nz + 1, ny, nx)),
            kx_field=np.full(shape, 1.3), ky_field=np.full(shape, 1.1),
            kz_field=np.full(shape, 40.), active=active, pass_through=through,
            bc_mask=x == 0, bc_values=head, initial_head=head,
            ghb_conductance=np.where(x == nx-1, 1., 0.), ghb_head=np.full(shape, 8.),
            R_field=np.where((x[0] == 0) | ~active[0], 0., .0001), wel_entries=[((1, 2, 3), -.05)],
            reducing_wel_entries=[((0, 1, 3), .1, 9., 8.)],
            drn_entries=[((0, 1, 3), .1, 8.)],
            riv_entries=[((1, 1, 3), .2, 7.3, 5.8)],
            evt_entries=[((0, 1, 2), .09, 8.8, 2., [.6], [.45], .85)],
            hfb_entries=[((0, 1, 2), (0, 1, 3), .15)], sfr_packages=streams)
        opts = dict(npf_profile="strict", unconfined=True, npf_cell_type=(z == 0).astype(int),
                    transient=True, head_prev=head, dt=.5, ss=.0009, sy=.15,
                    acceptance_mode="independent", npf_final_relative_tolerance=1.e-8)
        layout = {} if device == "cpu" else {"npf_layout": "packed"}
        h, info = model.solve(**layout, **opts)
        assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
        assert info["npf_layout"] == "packed" and info["layout_reason"] is None
        assert info["krylov_method"] == "FGMRES" and info["sparse_recovery_solves"] == 0
        mg = info["multigrid"]
        assert mg["cycle_kind"] == "v" and mg["coefficient_state"] == "current"
        assert mg["smoother"] == "vertical_line_red_black"
        assert mg["coarse_gain"] == 1. and mg["horizontal_coarse_scale"] == .5
        assert mg["packed_jacobian"] == bool(masked)
        assert len(mg["dimensions"]) > 1 and all(d[0] == nz for d in mg["dimensions"])
        if streams:
            from DARCY_WARP_PACKAGE.solvers.flow_profiles import forward_controls
            assert info["controls"]["inner_forcing"] == forward_controls("strict").forcing(True)
            assert info["controls"]["reuse_trial_state"]
            assert info["independent_acceptance"]["sfr_independent_verification"][0]["accepted"]
        if masked == "sparse":
            w = model._session._npf662_workspace_holder["workspace"]
            np.testing.assert_array_equal(w.active_rows.numpy(), np.flatnonzero(active))
            # Inactive data must still be checked when package work is skipped.
            i = np.flatnonzero(~active)[0]
            for field in (w.head, w.scale, w.q, w.c):
                array = field.numpy()
                old = array[i].copy()
                array[i] = np.nan
                assert not w.evaluate(trial=False, linearize=True, ordered=True)["finite"]
                array[i] = old
            assert w.evaluate(trial=False, linearize=True, ordered=True)["finite"]
        # Change both a restraint and the time step without replacing topology.
        model.update_drn_entries(entries=[((0, 1, 3), .2, 8.2)])
        opts.update(head_prev=h, dt=.25)
        h2, second = model.solve(**layout, **opts)
        assert second["converged"] and second["multigrid"]["hierarchy_reused"]
        graphs = using_warp_cpu() if device == "cpu" else wp.is_conditional_graph_supported()
        if graphs:
            assert second["fgmres_graph_solves"] == len(second["linear_history"]) > 0
            assert second["krylov_scalar_readbacks"] == second["fgmres_graph_solves"]
            for row in second["linear_history"]:
                assert 0 <= row["reorthogonalizations_skipped"] <= max(0, row["iterations"] - 2)
        else:
            assert second["fgmres_graph_solves"] == 0
        assert all(row["true_residual"] <= row["target"] for row in second["linear_history"])
        assert second["multigrid"]["value_refresh_count"] > mg["value_refresh_count"]
        from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
        if masked:
            eager, plain = model.solve(npf_layout="packed",
                npf_newton_controls=NPF662NewtonControls(inner_forcing=1.e-8),
                npf_kcycle_controls=NPF662KCycleControls(use_cuda_graph=False), **opts)
            assert plain["converged"] and plain["fgmres_graph_solves"] == 0
            assert plain["multigrid"]["packed_jacobian"]
            assert not plain["controls"]["reuse_trial_state"]
            np.testing.assert_allclose(h2[active], eager[active], rtol=0., atol=1.e-8)
        dense, reference = model.solve(npf_layout="dense",
            npf_newton_controls=NPF662NewtonControls(inner_forcing=1.e-8),
            npf_kcycle_controls=NPF662KCycleControls(cycle_kind="v", coefficient_state="current",
                cached_line_factors=True, pass_through_line_factors=True), **opts)
        assert reference["converged"] and reference["npf_layout"] == "dense"
        np.testing.assert_allclose(h2[active], dense[active], rtol=0., atol=1.e-6)


def test_reorthogonalization_checks_dependence_restart_and_reset():
    from DARCY_WARP_PACKAGE._rust.dispatch import launch
    from DARCY_WARP_PACKAGE.solvers import npf662_fgmres as gm

    owner = SimpleNamespace(device="cpu", shape=(1, 1, 3), n=3,
                            free=wp.ones(3, dtype=wp.int32, device="cpu"))
    solver = gm.RestartedFGMRES3D(workspace=owner, restart=3)
    solver._prepare_state(max_iterations=4)
    state = solver.state
    state.settings.numpy()[:4] = (1.e-8, 4, 0, 0.)
    solver.scalar.fill_(1.)
    launch(gm.start_flexible_solve, dim=1, inputs=[solver.scalar, state], device="cpu")
    values = wp.array(np.array([1., 2., 3.]), device="cpu")
    for remainder, restarts, repeat in [(10., 0, 0), (0., 0, 1), (1.e-16, 0, 1),
                                         (np.inf, 0, 1), (np.nan, 0, 1), (10., 1, 1)]:
        state.report.numpy()[1] = restarts
        solver.scalar.fill_(remainder)
        launch(gm.check_reorthogonalization, dim=1,
               inputs=[state, values, solver.scalar, 2], device="cpu")
        assert state.reorth.numpy()[0] == repeat
    assert state.report.numpy()[-1] == 1
    launch(gm.start_flexible_solve, dim=1, inputs=[solver.scalar, state], device="cpu")
    assert state.report.numpy()[-1] == 0
    solver.close()


def test_restart_optimism_changes_only_estimate_and_resets_between_solves():
    from DARCY_WARP_PACKAGE._rust.dispatch import launch
    from DARCY_WARP_PACKAGE.solvers import npf662_fgmres as gm

    owner = SimpleNamespace(device="cpu", shape=(1, 1, 3), n=3,
                            free=wp.ones(3, dtype=wp.int32, device="cpu"))
    solver = gm.RestartedFGMRES3D(workspace=owner, restart=3)
    solver._prepare_state(max_iterations=4)
    state = solver.state
    state.settings.numpy()[:4] = (1.e-8, 4, 0, 0.)
    solver.scalar.fill_(1.)
    launch(gm.start_flexible_solve, dim=1, inputs=[solver.scalar, state], device="cpu")
    state.report.numpy()[0] = 1
    state.report.numpy()[2] = gm._ESTIMATED
    state.columns.fill_(1)
    solver.scalar.fill_(4.e-16)  # true residual 2e-8 exceeds the 1e-8 tolerance
    launch(gm.finish_restart, dim=1, inputs=[solver.scalar, state], device="cpu")
    assert state.restart_pending.numpy()[0] == 1
    assert state.settings.numpy()[0] == 1.e-8
    assert state.settings.numpy()[4] == 5.e-9
    launch(gm.start_flexible_solve, dim=1, inputs=[solver.scalar, state], device="cpu")
    assert state.settings.numpy()[4] == 1.e-8
    solver.close()


def test_import_profiles_preserve_overrides_for_stream_models():
    from DARCY_WARP_PACKAGE.mf6_import import _import_solver_options
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

    grid = SimpleNamespace(
        cell_type=np.zeros((3, 5, 5), np.int32), periods=((True, [1.]),),
        packages=tuple(SimpleNamespace(package_type=k) for k in ("drn", "riv", "evt", "sfr")),
        pass_through=np.ones((3, 5, 5), bool),
    )
    def profile(precision="float64", **overrides):
        return _import_solver_options(model=grid, device="cpu", precision=precision,
                                      solver_options=overrides)[1]

    assert profile()["npf_layout"] == "auto"
    assert profile()["npf_newton_controls"].inner_forcing == 1.e-8
    assert profile()["npf_newton_controls"].reuse_trial_state
    cuda_options = _import_solver_options(model=grid, device="cuda:0", precision="float64",
                                          solver_options={"npf_layout": "packed"})[1]
    assert cuda_options["npf_newton_controls"].inner_forcing == 1.e-8
    assert cuda_options["npf_newton_controls"].reuse_trial_state
    grid.periods = ((False, [1.]),)
    assert profile()["npf_newton_controls"].inner_forcing == 1.e-5
    explicit = NPF662NewtonControls(inner_forcing=.002)
    assert profile(npf_newton_controls=explicit)["npf_newton_controls"] is explicit
    assert profile(npf_layout="dense")["npf_layout"] == "dense"
    assert profile(npf_cycle_kind="k")["npf_kcycle_controls"].cycle_kind == "k"
    assert profile("mixed_fast")["npf_kcycle_controls"].preconditioner_precision == "float32"


def test_current_connectivity_tracks_cell_type_updates():
    """A confined route between wet cells can disappear on a reused grid."""
    from working_tests.validate_npf662_confined import make_gpu_model

    case = _case("heterogeneous")
    types = np.zeros_like(case.active)
    types[0] = 1
    with make_gpu_model(case=case, device="cpu") as model:
        for fixed_partition in (True, False, True):
            types[1:] = 0 if fixed_partition else 1
            head, info = model.solve(
                unconfined=True, npf_cell_type=types, transient=True, top_elevation=case.top,
                head_prev=case.initial, ss=1.e-4, sy=.1, dt=1.,
                npf_layout="packed", npf_preconditioner="kcycle",
                acceptance_mode="independent", npf_final_relative_tolerance=1.e-7)
            assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
            layout = info["component_connectivity"]
            assert layout["static"] is fixed_partition
            assert (layout["label_rebuilds"] == 0) is fixed_partition
            assert info["krylov_method"] == "FGMRES"


@pytest.mark.parametrize("graded", [False, True])
def test_previous_tangent_matches_independent_storage(graded):
    from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import NPF662TransientReference

    case = _case("masked")
    case.cell_type = np.zeros_like(case.active)
    case.cell_type[0] = 1
    if graded:
        from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662LayeredCase

        nz, ny, nx = case.active.shape
        case = NPF662LayeredCase(
            kx=case.kx, ky=case.ky, kz=case.kz, active=case.active, fixed=case.fixed,
            source=case.source, initial=case.initial, values=case.values, cell_type=case.cell_type,
            dx=np.linspace(1., 3., nx), dy=np.linspace(.75, 2., ny),
            z_interfaces=np.broadcast_to(-np.arange(nz+1.)[:, None, None], (nz+1, ny, nx)))
    rng = np.random.default_rng(301)
    heads = case.bottoms + rng.uniform(-.1, 1.1, case.active.shape)
    heads[0, 0, 1:5] = case.bottoms[0, 0, 1:5] + [0., 2.e-7, 1.-2.e-7, 1.]
    ref = NPF662TransientReference(case=case, previous=heads, dt=.75, ss=.002, sy=.21)
    for dt in (.75, 2.5):
        ref.refresh_storage(previous=heads, dt=dt, ss=.002, sy=.21)
        _, tangent = ref.storage(head=ref.previous)
        np.testing.assert_array_equal(ref.preconditioner_storage, tangent)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
def test_confined_cuda_product_matches_physical_faces():
    """All signed CHD directions, a hole, a partial tile and refreshed K and storage."""
    from DARCY_WARP_PACKAGE.solvers import npf662_kernels as kernels, npf662_packed as packed
    from working_tests.validate_npf662_confined import make_gpu_model

    case = _case("masked", nz=4, ny=15, nx=37)
    case.fixed[1, 3, 7] = 1
    case.fixed[2, 8, 23] = 1
    device = "cuda:0"
    with make_gpu_model(case=case, device=device) as model:
        for dt in (None, 1., .25, None):
            if dt == .25:
                model.update_K_fields(kx_field=1.1*case.kx, ky_field=case.ky, kz_field=.8*case.kz)
            model.update_initial_head(case.initial.copy())
            storage = {} if dt is None else dict(transient=True, dt=dt, ss=.001, sy=0., head_prev=case.initial)
            _, info = model.solve(**storage, npf_layout="packed", npf_preconditioner="kcycle",
                                  npf_krylov_method="fgmres", krylov_restart=4, acceptance_mode="independent")
            assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
            assert info["krylov_restarts"] > 0 and info["sparse_recovery_solves"] == 0
            w = model._session._npf662_workspace_holder["workspace"]
            mg = w.multigrid
            assert info['controls']['reuse_trial_state']
            if dt is None:
                np.testing.assert_array_equal(w.storage_tangent.numpy(), 0.)
            else:
                assert np.any(w.storage_tangent.numpy() > 0.)
                budget = info["storage_budget"]
                rates = w.storage_rate.numpy()[w.free.numpy() != 0]
                np.testing.assert_allclose(
                    [budget["inflow"], budget["outflow"], budget["net"]],
                    [np.maximum(-rates, 0.).sum(), np.maximum(rates, 0.).sum(),
                     -info["independent_acceptance"]["storage_accumulation_m3_day"]],
                    rtol=1.e-10, atol=1.e-9)
            if dt is None:
                assert "storage_budget" not in info
            np.testing.assert_array_equal(w.zero.numpy(), 0.)
            assert mg.action_links is None and mg.rows.size % 256
            values = np.random.default_rng(584).normal(size=mg.rows.size)
            x = wp.array(values, device=device)
            out = wp.empty_like(x)
            reference = wp.empty_like(x)
            partials = wp.empty_like(w.flexible.partials)
            for mode in (0, 1, 2):
                w.mode.fill_(mode)
                w.compact_matvec(vector=x, out=reference, rows=mg.rows, slots=mg.slots)
                wp.launch(kernels.jacobian_action, dim=mg.rows.size, device=device,
                          inputs=[x, out, out, w.free, w.left, w.right, w.dl, w.dr, w.c, w.c0, w.scale,
                                  w.mode, w.jv_counter, 1., 0., w.linear_operator_tangent, mg.rows, mg.slots, True])
                np.testing.assert_array_equal(out.numpy(), reference.numpy())
                mg.arnoldi_product(w, x, out, x, partials)
                np.testing.assert_array_equal(out.numpy(), reference.numpy())
                np.testing.assert_allclose(partials.numpy().sum(), values @ reference.numpy(), rtol=1.e-13)

        # Create empty rows next to ordinary free rows. Compare the
        # early exit against the general zero-row guard before closing.
        c = w.c0.numpy()
        c[:w.n//2] = 0.
        w.c0.assign(c)
        w.dr.assign(-c)
        w.rhs.fill_(1.)
        w.linear_operator_tangent.zero_()
        counts = []
        for kernel, fields in (
            (kernels.impossible_linear_rows, [w.dl, w.dr, w.c, w.c0, 1, w.maximum, w.linear_operator_tangent]),
            (packed.confined_check_rows, [w.c0, w.linear_operator_tangent, w.maximum]),
        ):
            w.maximum.zero_()
            wp.launch(kernel, dim=w.n, device=device, inputs=[w.rhs, w.free, w.left, w.right, *fields])
            counts.append(w.maximum.numpy()[0])
        assert 0 < counts[0] == counts[1] < mg.rows.size


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("ghb", [False, True])
def test_cuda_transient_restart_diagonal(ghb):
    """The transition changes a storage binding, but leaves a combined GHB diagonal in place."""
    from working_tests.validate_npf662_confined import make_gpu_model

    case = _case("masked", nz=3, ny=11, nx=19)
    with make_gpu_model(case=case, device="cuda:0") as model:
        if ghb:
            free = (case.active != 0) & (case.fixed == 0)
            model.update_ghb(ghb_conductance=np.where(free, .02, 0.), ghb_head=case.initial)
        graphs = None
        for dt in (None, .25, .5):
            model.update_initial_head(case.initial.copy())
            step = {} if dt is None else dict(transient=True, dt=dt, ss=.01, sy=0., head_prev=case.initial)
            _, info = model.solve(**step, npf_layout="packed", npf_preconditioner="kcycle",
                                  npf_krylov_method="fgmres", krylov_restart=8, acceptance_mode="independent")
            assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
            if wp.is_conditional_graph_supported():
                w = model._session._npf662_workspace_holder["workspace"]
                current = w.flexible.restart_graphs
                assert current and info["fgmres_graph_solves"]
                if graphs is not None:
                    reused = all(current.get(key) is graph for key, graph in graphs.items())
                    assert reused == (ghb or dt == .5)
                graphs = current.copy()


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("convertible", [False, True])
def test_cuda_layered_defaults_and_eager_override(convertible):
    from working_tests.benchmark_npf_packed import build

    model, active, _, _, _, _, z = build((3, 81, 89), .35, "cuda:0")
    options = dict(npf_profile="strict", unconfined=convertible, npf_cell_type=(z == 0) * int(convertible),
                   acceptance_mode="independent")
    with model:
        head, info = model.solve(**options)
        assert info["npf_layout"] == "packed"
        assert info["independent_acceptance"]["independent_accepted"]
        if wp.is_conditional_graph_supported():
            assert info["fgmres_graph_solves"] > 0
        dense, check = model.solve(**options, npf_layout="dense",
            npf_kcycle_controls=NPF662KCycleControls(use_cuda_graph=False))
        assert check["npf_layout"] == "dense"
        assert check["fgmres_graph_solves"] == 0
        assert check["independent_acceptance"]["independent_accepted"]
        np.testing.assert_allclose(head[active], dense[active], atol=1.e-6, rtol=0.)


def test_steady_drain_layout_requires_full_free_row_coverage():
    from DARCY_WARP_PACKAGE.solvers.flow_profiles import packed_drain_plane

    shape = (1, 64, 128)
    ones = np.ones(shape)
    case = SimpleNamespace(active=ones, fixed=0.*ones, initial=5.*ones, bottoms=0.*ones, source=ones.copy(),
                           geometry="structured_dis_layered", cell_types=ones, sfr_packages=(),
                           riv_entries=None, riv_conductance=None, evt_entries=None, reducing_wel_entries=None,
                           drn_entries=None, drn_conductance=ones.copy(), drn_elevation=5.*ones)
    assert packed_drain_plane(case, False)
    assert not packed_drain_plane(case, True)
    case.drn_conductance[0, 0, 0] = 0.
    assert not packed_drain_plane(case, False)
    cells = np.arange(ones.size)
    case.drn_conductance = None
    case.drn_entries = SimpleNamespace(flat_cells=cells, first_level=5.*ones.ravel(), conductance=ones.ravel())
    assert packed_drain_plane(case, False)
    case.source[0, 0, 0] = -1.
    assert not packed_drain_plane(case, False)
    case.source[0, 0, 0] = 1.
    cells[0] = cells[1]
    assert not packed_drain_plane(case, False)


def test_cuda_native_history_profiles_and_explicit_overrides():
    from DARCY_WARP_PACKAGE.solvers.npf662_history import _cuda_history_defaults
    from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Case

    for rows, columns in ((161, 257), (385, 513)):
        shape = (3, rows, columns)
        grid = np.ones(shape)
        case = NPF662Case(kx=grid, ky=grid, kz=grid, active=grid, fixed=grid, values=grid,
                          source=grid, initial=grid, dx=2., dy=3., dz=1.,
                          cell_type=np.array([1, 0, 0])[:, None, None])
        options = {}
        _cuda_history_defaults("cuda:0", case, options)
        assert options == {"npf_layout": "packed"}
        for override in (dict(npf_layout="dense"), dict(npf_layout="packed"),
                         dict(npf_kcycle_controls=NPF662KCycleControls(use_cuda_graph=False))):
            actual = override.copy()
            _cuda_history_defaults("cuda:0", case, actual)
            assert actual == override
        cpu = {}
        _cuda_history_defaults("cpu", case, cpu)
        assert not cpu


def test_layered_rebind_preserves_links_barriers_and_owned_fields(monkeypatch):
    from DARCY_WARP_PACKAGE.physics import npf662_layers
    from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

    shape = (3, 1, 3)
    active = np.ones(shape, dtype=bool)
    active[1] = False
    fixed = np.zeros_like(active)
    fixed[:, :, 0] = active[:, :, 0]
    z = np.broadcast_to(np.array([10., 8., 6., 1.])[:, None, None], (4, 1, 3)).copy()
    controls = dict(nx=3, ny=1, nz=3, dx=2., dy=1., device="cpu",
                    formulation="mf6_6_6_2_npf", implementation="fast", solver="kcycle")
    grid = dict(z_interfaces=z, active=active, pass_through=~active, bc_mask=fixed,
                bc_values=np.ones(shape), hfb_entries=[((0, 0, 1), (0, 0, 2), .5)])
    ones = np.ones(shape)
    changed = np.arange(1., 10.).reshape(shape)
    with WarpDarcySolver3D(**controls) as model, WarpDarcySolver3D(**controls) as fresh:
        model.build_from_layers(**grid, kx_field=ones, ky_field=ones, kz_field=ones)
        fresh.build_from_layers(**grid, kx_field=changed, ky_field=changed, kz_field=changed)

        def unexpected_geometry(**kwargs):
            pytest.fail("Rebuilt fixed grid on a conductivity update")

        monkeypatch.setattr(npf662_layers, "layered_geometry", unexpected_geometry)
        monkeypatch.setattr(npf662_layers, "vertical_pass_through_links", unexpected_geometry)
        model.update_K_fields(kx_field=changed, ky_field=changed, kz_field=changed)
        changed.fill(0.)
        assert model._session.faces[4][0, 0, 1] > 0.
        assert model._session.faces[0][0, 0, 1] < model._session.hfb_base_faces[0][0, 0, 1]
        np.testing.assert_array_equal(model._kx_field, fresh._kx_field)
        revision = model._session.face_revision
        with pytest.raises(ValueError, match="positive"):
            model.update_K_fields(kx_field=ones, ky_field=ones, kz_field=changed)
        assert model._session.face_revision == revision
        for actual, expected in zip(model._session.faces, fresh._session.faces, strict=True):
            np.testing.assert_allclose(actual, expected)


def test_packed_dry_null_inverse_requires_exact_null_row(solver_device):
    """Keep a wet neighbour on current faces and reject every uncertified zero."""
    device = solver_device
    shape = (1, 1, 2)
    left = np.array([[-1, -1, -1], [0, -1, -1]], dtype=np.int32)
    right = np.array([[1, -1, -1], [-1, -1, -1]], dtype=np.int32)
    faces = np.zeros((2, 3))
    faces[0, 0] = 2.
    w = SimpleNamespace(shape=shape, device=device, active_snapshot=np.ones(shape, dtype=bool),
                        fixed_snapshot=np.zeros(shape, dtype=bool),
                        left=wp.array(left, device=device), right=wp.array(right, device=device),
                        c0=wp.array(faces, device=device), previous_operator_tangent=wp.array(
                            np.array([3., 0.]), device=device),
                        types=wp.array(np.array([0, 1], dtype=np.int32), device=device))
    for name in ("dl", "dr", "c"):
        setattr(w, name, wp.zeros_like(w.c0))
    for name in ("bottom", "head", "source", "residual"):
        setattr(w, name, wp.zeros_like(w.previous_operator_tangent))
    w.linear_operator_tangent = w.previous_operator_tangent
    w.confined = False
    controls = NPF662KCycleControls(coefficient_state="current", cycle_kind="v")
    mg = PackedHierarchy(w, controls)
    try:
        mg.refresh_current_operator(workspace=w, mode=1)
        assert not mg.invalid_count
        np.testing.assert_array_equal(mg.levels[0].anchor.numpy(), [3., 1.])
        assert not np.any(mg.levels[0].weights.numpy())
        for name in ("source", "residual", "head", "dr"):
            field = getattr(w, name)
            field.fill_(1.e-20)
            mg.refresh(w, w.linear_operator_tangent, coefficients=w.c, newton=True)
            assert mg.invalid_count
            field.zero_()
        w.types.zero_()
        mg.refresh(w, w.linear_operator_tangent, coefficients=w.c, newton=True)
        assert mg.invalid_count
    finally:
        mg.close()


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("mode", ["jrel", "strict"])
def test_cuda_confined_contrast_preserves_requested_profile(mode):
    """Changing layout or smoother must preserve Newton and Krylov controls."""
    from working_tests.validate_npf662_confined import make_gpu_model
    from DARCY_WARP_PACKAGE.solvers.flow_profiles import forward_controls

    expected = forward_controls(mode)
    case = _case("masked", nz=3, ny=24, nx=40)
    options = dict(npf_profile=mode, acceptance_mode="independent", return_info=True)
    with make_gpu_model(case=case, device="cuda:0") as model:
        for layout in ("dense", "packed"):
            settings = dict(options, npf_layout=layout)
            if layout == "packed":
                settings["npf_kcycle_controls"] = NPF662KCycleControls(
                    levels=9, coefficient_state="current", cycle_kind="v")
            _, info = model.solve(**settings)
            assert info["converged"] and info["independent_acceptance"]["independent_accepted"]
            assert info["npf_layout"] == layout
            assert info["krylov_method"] == "FGMRES"
            actual = info["effective_solver_settings"]
            assert actual["npf_profile"] == mode
            assert actual["restart"] == expected.restart
            assert actual["nonlinear"]["inner_forcing"] == expected.steady_linear
            hierarchy = info["multigrid"]
            if layout == "packed":
                assert hierarchy["cycle_kind"] == "v"
                assert hierarchy["smoother"] == "vertical_line_red_black"
            else:
                assert hierarchy["controls"]["cycle_kind"] == "v"


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
def test_supervised_cuda_restart_history(monkeypatch):
    """Cooling boundaries preserve the true residual and restart decisions."""
    from working_tests.validate_npf662_confined import make_gpu_model

    if not wp.is_conditional_graph_supported():
        pytest.skip("Requires CUDA conditional graphs")
    case = _case("masked")
    results = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("DARCY_CUDA_SUPERVISED_RESTARTS", enabled)
        with make_gpu_model(case=case, device="cuda:0") as model:
            h, info = model.solve(
                npf_layout="packed", npf_krylov_method="fgmres", krylov_restart=4,
                npf_kcycle_controls=NPF662KCycleControls(use_cuda_graph=True),
                acceptance_mode="independent",
            )
            rows = info["linear_history"]
            assert info["converged"] and info["fgmres_graph_solves"] == len(rows) > 0
            assert any(row["restarts"] for row in rows)
            for row in rows:
                checks = row.get("supervised_restart_checks", 0)
                assert checks == (row["blocks"] + 1 if enabled == "1" else 0)
                assert row["scalar_readbacks"] == 1 + checks
            results.append((h.copy(), [row["history"] for row in rows]))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    for first, second in zip(results[0][1], results[1][1], strict=True):
        for a, b in zip(first, second, strict=True):
            assert a["iterations"] == b["iterations"]
            # Parallel reductions can change the last bits of a norm.
            scale = max(1.0, first[0]["true_residual"])
            assert abs(a["true_residual"] - b["true_residual"]) <= 32 * np.finfo(float).eps * scale
