# SPDX-License-Identifier: AGPL-3.0-or-later
"""Groundwater flow solvers and model inputs."""

from __future__ import annotations

__version__ = "0.5.1.dev0"

# Import solver runtimes only when a caller requests them.
__all__ = [
    "GroundwaterConvergenceError",
    "create_solver",
    "WarpDarcySolver",
    "WarpDarcySolver3D",
    "Model3DInputs",
    "NPF662NewtonControls",
    "NPF662KCycleControls",
]


def __getattr__(name: str):
    if name == "GroundwaterConvergenceError":
        from DARCY_WARP_PACKAGE.solvers.acceptance import GroundwaterConvergenceError

        return GroundwaterConvergenceError
    if name == "create_solver":
        from DARCY_WARP_PACKAGE.factory import create_solver

        return create_solver
    if name == "WarpDarcySolver":
        from DARCY_WARP_PACKAGE.model import WarpDarcySolver

        return WarpDarcySolver
    if name == "WarpDarcySolver3D":
        from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

        return WarpDarcySolver3D
    if name == "Model3DInputs":
        from DARCY_WARP_PACKAGE.model_3d_inputs import Model3DInputs

        return Model3DInputs
    if name == "NPF662NewtonControls":
        from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

        return NPF662NewtonControls
    if name == "NPF662KCycleControls":
        from DARCY_WARP_PACKAGE.solvers.npf662_kcycle import NPF662KCycleControls

        return NPF662KCycleControls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
