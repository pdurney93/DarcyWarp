# SPDX-License-Identifier: AGPL-3.0-or-later
"""Solve a confined aquifer between two fixed heads. Units are metres and days."""

import os

import numpy as np

from darcywarp import create_solver

os.environ["DARCY_FLOAT"] = "float64"
ny, nx = 5, 11
shape = (ny, nx)
fixed = np.zeros(shape, dtype=np.int32)
fixed[:, [0, -1]] = 1
boundary = np.zeros(shape)
boundary[:, 0] = 12.0
boundary[:, -1] = 10.0

with create_solver(
    dim=2, solver="confined_pcg", nx=nx, ny=ny, dx=25.0, device="cpu"
) as model:
    model.build_from_fields(
        T_field=np.full(shape, 100.0),
        R_field=np.zeros(shape),
        active=np.ones(shape, dtype=np.int32),
        bc_mask=fixed,
        bc_values=boundary,
    )
    heads, info = model.solve(initial_head=np.full(shape, 10.0), rel_tol=1e-10)
    if not info["converged"]:
        raise RuntimeError(f"Solver did not converge: {info}")
    profile = heads[ny // 2].copy()

np.testing.assert_allclose(profile, np.linspace(12.0, 10.0, nx), rtol=0, atol=1e-6)
print(f"Centre head: {profile[nx // 2]:.6f} m")
