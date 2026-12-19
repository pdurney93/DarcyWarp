# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ordered compact operations compared with the original scalar kernels."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import warp as wp

from DARCY_WARP_PACKAGE.solvers import npf662_fgmres as gm


@pytest.mark.parametrize("n", [1, 2, 3, 4, 255, 256, 257, 258, 259, 260, 511, 512, 516, 1025, 1301])
def test_cpu_groups_preserve_scalar_order(n):
    if not gm.using_warp_cpu():
        pytest.skip("Grouped execution is specific to the Warp CPU backend")
    rng = np.random.default_rng(497 + n)
    active = np.ones(n + 2, dtype=bool)
    active[1] = False
    fixed = np.zeros_like(active)
    fixed[-1] = True
    workspace = SimpleNamespace(
        device="cpu",
        shape=(1, 1, active.size),
        n=active.size,
        active_snapshot=active,
        fixed_snapshot=fixed,
        free=wp.array((active & ~fixed).astype(np.int32), device="cpu"),
        delta=wp.zeros(active.size, device="cpu", dtype=wp.float64),
    )
    basis = rng.normal(size=(3, n))
    residual, work, delta = rng.normal(size=(3, n))
    corrections = rng.normal(size=(3, n))

    def run(groups):
        solver = gm.RestartedFGMRES3D(workspace=workspace, restart=3)
        with patch.object(gm, "using_warp_cpu", return_value=groups):
            solver._set_layout(compact=True)
        assert solver.grouped == groups
        solver._prepare_state(max_iterations=4)
        solver._set_corrections(SimpleNamespace())
        assert (solver.corrections4 is not None) == (groups and n % 4 == 0)
        solver.w.assign(work)
        solver.r.assign(residual)
        solver.state.report.fill_(2.75)
        solver.state.length.fill_(0.375)
        solver._normalize(0)
        solver._normalize(1)
        values = [v.numpy().tobytes() for v in solver.V[:2]]
        for i in range(3):
            solver.V[i].assign(basis[i])
        solver._enqueue_orthogonalize(column=2)
        solver.delta.assign(delta)
        solver.correction_basis.assign(corrections)
        solver.eager_columns.fill_(3)
        solver._accumulate(solver.column_state, solver.eager_columns)
        for vector in (solver.w, solver.column_state[:4], solver.delta):
            values.append(vector.numpy().tobytes())
        if groups:
            # No padded lane may contribute to the next product or norm.
            for v in (solver.w4, solver.r4, *solver.V4):
                assert not np.any(v.numpy().ravel()[n:])
        solver._set_layout(compact=False)
        assert not solver.grouped and solver.V4 is None
        solver.close()
        return values

    assert run(True) == run(False)
