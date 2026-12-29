# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exact compact Arnoldi projections, including partial blocks and restarts."""
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from DARCY_WARP_PACKAGE.solvers import npf662_fgmres as gm
from DARCY_WARP_PACKAGE.solvers import npf662_packed as pk


def _stripe(values):
    """Reference permutation of complete groups of independent partials."""
    result = values.copy()
    width = gm.STRIPE * gm.BLOCK_SIZE_3D
    count = values.size // width * width
    result[:count] = values[:count].reshape(-1, gm.STRIPE, gm.BLOCK_SIZE_3D).transpose(0, 2, 1).ravel()
    return result


def _solver(n):
    active = np.ones(n+2, dtype=bool)
    active[2] = False
    fixed = np.zeros_like(active)
    fixed[-2] = True
    owner = SimpleNamespace(
        device="cpu", n=n+2, shape=(1, 1, n+2), active_snapshot=active, fixed_snapshot=fixed,
        free=wp.array((active & ~fixed).astype(np.int32), device="cpu"),
        delta=wp.zeros(n+2, dtype=wp.float64, device="cpu"),
    )
    solver = gm.RestartedFGMRES3D(workspace=owner, restart=4, packed_forward=True)
    solver._set_layout(compact=True)
    solver._prepare_state(max_iterations=8)
    solver.state.report.zero_()
    return solver


@pytest.mark.parametrize("n", [2047, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055, 2304, 4095, 4096, 8193, 32436])
def test_striped_restart_matches_ordered_groups(n):
    if not gm.using_warp_cpu():
        pytest.skip("Warp CPU graphs only")
    rng = np.random.default_rng(741 + n)
    test, ref = _solver(n), _solver(n)
    if n < gm.STRIPE*gm.BLOCK_SIZE_3D:
        assert test.w8 is None and test.stripe_count == 0
        return
    # Replay the same graph with new residuals, coefficients and branch decisions.
    scale = wp.zeros(n+2, dtype=wp.float64, device="cpu")
    rhs, out = wp.empty_like(test.w), wp.empty_like(test.w)
    expected, other = wp.empty_like(rhs), wp.empty_like(out)
    with wp.ScopedCapture(device="cpu") as prepare:
        gm._launch_kernel(gm._start_stripes, dim=test.partials.size, device="cpu",
                          inputs=[test.r, test.w, test.rows, scale, test.Ax])
        gm._launch_kernel(pk._normalize_stripes, dim=test.stripe_count, device="cpu",
                          inputs=[test.w8, test.state.report, 3, test.V8[0], test.Ax, rhs, out, True])
        gm._launch_kernel(pk._normalize_rhs, dim=1, device="cpu",
                          inputs=[test.r, test.state.report, 3, ref.V[0], ref.rows, scale, expected, other, n, True, False])
    for selective, restart in ((False, False), (True, False), (True, True)):
        with wp.ScopedCapture(device="cpu") as project:
            ref._enqueue_orthogonalize(column=3, selective=selective)
            test._enqueue_orthogonalize(column=3, selective=selective, striped=True)
        for dependent in (False, True):
            basis = np.linalg.qr(rng.normal(size=(n, 4)))[0].T.copy()
            for solver in (test, ref):
                solver.state.report.zero_()
                solver.state.report.numpy()[1] = float(restart)
                solver.state.report.numpy()[3] = 2.25
            scale.assign(rng.uniform(.1, 4., n+2))
            test.r.assign(basis[0]*2.25)
            out.fill_(float("nan"))
            wp.capture_launch(prepare.graph)
            assert out.numpy().tobytes() == other.numpy().tobytes()
            assert rhs.numpy().tobytes() == expected.numpy().tobytes()
            assert test.V[0].numpy().tobytes() == _stripe(ref.V[0].numpy()).tobytes()
            for i in range(1, 4):
                ref.V[i].assign(basis[i])
                test.V[i].assign(_stripe(basis[i]))
            work = rng.normal(size=n)
            if dependent:
                work += 10*np.sqrt(n)*basis[0]
            test.r.assign(work)
            ref.w.assign(work)
            wp.capture_launch(project.graph)
            assert test.state.report.numpy()[-1] == ref.state.report.numpy()[-1] == int(
                selective and not restart and not dependent
            )
            assert test.column_state.numpy().tobytes() == ref.column_state.numpy().tobytes()
            assert test.partials.numpy().tobytes() == ref.partials.numpy().tobytes()
            assert test.w.numpy().tobytes() == _stripe(ref.w.numpy()).tobytes()
            for v in (test.w8, *test.V8):
                assert not v.numpy().ravel()[n:].any()


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")),
])
def test_direction_major_arnoldi(device):
    """Check CUDA against the separate kernels, including the short last tile."""
    if device == "cpu" and not gm.using_warp_cpu():
        pytest.skip("Warp tiles only")
    rng = np.random.default_rng(714)
    block = gm.BLOCK_SIZE_3D
    blocks = 259 if device != "cpu" else 3
    n = (blocks-1)*block + 17
    size = blocks*block

    def data(x):
        return wp.array(np.ascontiguousarray(x), device=device)

    def launch(kernel, *args, dim=size):
        gm._launch_kernel(kernel, dim=dim, block_dim=block, inputs=list(args), device=device)

    links = data(rng.integers(0, n, size=(6, n), dtype=np.int32)).transpose()
    coeffs = rng.normal(size=(14, n))
    coeffs[13] = rng.uniform(.1, 2., n)
    slopes = data(coeffs).transpose()
    mode, counter = data(np.ones(1, np.int32)), data(np.zeros(1, np.int64))
    x, v, following = [data(rng.normal(size=n)) for _ in range(3)]
    w, ref = wp.empty_like(x), wp.empty_like(x)
    partials, old = data(np.zeros(blocks)), data(np.zeros(blocks))
    warps = data(np.zeros(blocks*8))
    mask = wp.empty(0, dtype=wp.int32, device=device)
    launch(pk._packed_action, x, ref, links, slopes, mode, counter, dim=n)
    launch(gm.masked_dot_tiles, ref, v, mask, old, block, dim=n)
    launch(pk._packed_product, x, w, links, slopes, mode, counter, v, partials)
    assert w.numpy().tobytes() == ref.numpy().tobytes()
    assert counter.numpy()[0] == 2
    if device != "cpu":
        assert partials.numpy().tobytes() == old.numpy().tobytes()
    # On CPU a Warp tile has one lane. Compare the per-row updates and
    # Hessenberg coefficients there, and compare complete tile sums on CUDA.
    value = data(np.array([.875]))
    col, ref_col = data(np.array([-2.])), data(np.array([-2.]))
    for norm in (False, True):
        launch(gm.project_and_dot, ref, v, following, mask, value, ref_col, 0, norm, norm, old, block, block)
        gm._launch_kernel(gm._project_tiles, dim=size, block_dim=32, device=device,
                          inputs=[w, v, following, value, col, 0, norm, norm, warps])
        assert w.numpy().tobytes() == ref.numpy().tobytes()
        assert col.numpy().tobytes() == ref_col.numpy().tobytes()
        if device != "cpu":
            sums = warps.numpy().reshape(blocks, 8)
            np.testing.assert_array_equal(np.add.accumulate(sums, axis=1)[:, -1], old.numpy())
            scalar, expected = wp.empty_like(value), wp.empty_like(value)
            launch(gm._combine_warps, warps, scalar, blocks, dim=block)
            launch(gm.combine_scalar_tiled, old, expected, blocks, dim=block)
            assert scalar.numpy().tobytes() == expected.numpy().tobytes()

    # Exercise the actual cached diagonal selection.
    rows = data(np.arange(n, dtype=np.int32)[::-1])
    level = SimpleNamespace(n=n, b=wp.empty_like(w), column_x=None, stencil=mask)
    mg = SimpleNamespace(device=device, levels=[level], rows=rows, action_slopes=slopes,
                         serial_warp=False, _cycle=lambda *args, **kwargs: None)
    pk.PackedHierarchy.enqueue_normalized(mg, src=v, norm=value, index=0, vector=w, out=x, diagonal=None)
    first = level.b.numpy().copy()
    pk.PackedHierarchy.enqueue_normalized(mg, src=v, norm=value, index=0, vector=ref, out=x,
                                          diagonal=data(coeffs[13, ::-1]))
    assert first.tobytes() == level.b.numpy().tobytes()


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
def test_plane_product_matches_separate_correction_jacobian_and_first_dot():
    """Exercise both layouts, fixed neighbours, all three modes and a partial tile."""
    from DARCY_WARP_PACKAGE.solvers import npf662_kernels as physical

    device = "cuda:0"
    block = gm.BLOCK_SIZE_3D
    n = 2 * block + 17
    rng = np.random.default_rng(938)

    def data(values):
        return wp.array(np.ascontiguousarray(values), device=device)

    def launch(kernel, size, *args):
        gm._launch_kernel(kernel, dim=size, block_dim=block, inputs=list(args), device=device)

    free = rng.integers(0, 2, size=n, dtype=np.int32)
    ids = np.flatnonzero(free).astype(np.int32)
    slots = np.full(n, -1, dtype=np.int32)
    slots[ids] = np.arange(ids.size)
    # A physical face always has distinct endpoints. The packed format
    # reserves a self index for a fixed or absent neighbour.
    left = np.full((n, 3), -1, dtype=np.int32)
    right = left.copy()
    for axis, stride in enumerate((1, 23)):
        source_ids = np.arange(n - stride)
        if axis == 0:
            source_ids = source_ids[source_ids % 23 != 22]
        right[source_ids, axis] = source_ids + stride
        left[source_ids + stride, axis] = source_ids
    fields = [data(free), data(left), data(right)]
    fields.extend(data(rng.normal(size=(n, 3))) for _ in range(4))
    fields.append(data(rng.uniform(.2, 5., n)))
    tangent = data(rng.normal(size=n))
    grid = rng.normal(size=n).astype(np.float32)
    source = data(grid)
    rows, mapping = data(ids), data(slots)
    for compact in (True, False):
        mask = data(np.empty(0, np.int32)) if compact else fields[0]
        correction = grid[ids] if compact else grid
        x = data(correction.astype(np.float64))
        saved = data(np.zeros_like(correction))
        v = data(rng.normal(size=x.size))
        expected, actual = wp.empty_like(x), wp.empty_like(x)
        partials = data(np.zeros((x.size + block - 1) // block))
        reference = wp.empty_like(partials)
        for kind in (0, 1, 2):
            mode, counter = data(np.array([kind], np.int32)), data(np.zeros(1, np.int64))
            launch(physical.jacobian_action, x.size, x, expected, expected, *fields, mode,
                   counter, 1., 0., tangent, rows, mapping, compact)
            launch(gm.masked_dot_tiles, x.size, expected, v, mask, reference, block)
            launch(gm._plane_product, partials.size * block, source, saved, actual, v, partials,
                   *fields, mode, counter, tangent, rows, compact)
            np.testing.assert_array_equal(saved.numpy(), correction)
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())
            np.testing.assert_array_equal(partials.numpy(), reference.numpy())
            assert counter.numpy()[0] == (2 if kind == 1 else 0)
            if compact:
                # The FP64 point V-cycle can cache the same four horizontal
                # links without reserving either vertical direction.
                links = data(np.empty((4, x.size), np.int32)).transpose()
                slopes = data(np.empty((10, x.size), np.float64)).transpose()
                impossible = data(np.zeros(1))
                launch(pk._jacobian_links, x.size, rows, mapping, fields[1], fields[2], links)
                launch(pk._pack_jacobian, x.size, rows, fields[1], *fields[3:7], mode, tangent,
                       fields[7], links, slopes, tangent, impossible, 1)
                launch(pk._packed_product, partials.size * block, x, actual, links, slopes, mode,
                       counter, v, partials)
                np.testing.assert_array_equal(actual.numpy(), expected.numpy())
                np.testing.assert_array_equal(partials.numpy(), reference.numpy())
                assert impossible.numpy()[0] == 0.
