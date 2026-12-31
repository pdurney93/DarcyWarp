# SPDX-License-Identifier: AGPL-3.0-or-later
"""Groundwater flow solvers and model inputs."""

from __future__ import annotations

__version__ = "0.6.0.dev0"

# Import solver runtimes only when a caller requests them.
__all__ = [
    "ChannelParticleTracker",
    "DarcyTransport",
    "GridBuilder",
    "GroundwaterConvergenceError",
    "LakeBudget",
    "LocalFlowSolver",
    "LocalParticleTracker",
    "Model3DInputs",
    "NPF662KCycleControls",
    "NPF662NewtonControls",
    "Uzf6Static", "Uzf6Forcing", "Uzf6State", "Uzf6Package", "evaluate_uzf", "initial_uzf6_state",
    "Lak6Static", "Lak6Forcing", "Lak6State", "Lak6Package", "evaluate_lak", "initial_lak6_state",
    "ParticleTracker",
    "RandomWalkTransportSolver",
    "RectilinearGrid",
    "RustDarcySolver3D",
    "RefinedHeat",
    "SFR2Lake",
    "SFR2Step",
    "StreamTransport",
    "TransientTransportSolver",
    "TransportSolver",
    "UZFBudget",
    "WarpDarcySolver",
    "WarpDarcySolver3D",
    "create_solver",
    "run_sfr2",
    "rust_cpu",
]


def __getattr__(name: str):
    if name in ("Uzf6Static", "Uzf6Forcing", "Uzf6State", "Uzf6Package", "evaluate_uzf", "initial_uzf6_state"):
        from .physics import uzf6
        return getattr(uzf6, name)
    if name in ("Lak6Static", "Lak6Forcing", "Lak6State", "Lak6Package", "evaluate_lak", "initial_lak6_state"):
        from .physics import lak6
        return getattr(lak6, name)
    if name == "RustDarcySolver3D":
        from .solvers.rust_cpu import RustDarcySolver3D
        return RustDarcySolver3D
    if name == "rust_cpu":
        from ._rust.dispatch import rust_cpu
        return rust_cpu
    if name in ("LakeBudget", "SFR2Lake"):
        from . import sfr2_lakes
        return getattr(sfr2_lakes, name)
    if name == "UZFBudget":
        from .uzf import UZFBudget
        return UZFBudget
    if name in ("run_sfr2", "SFR2Step"):
        from . import sfr2
        return getattr(sfr2, name)
    if name == "RefinedHeat":
        from .heat import RefinedHeat
        return RefinedHeat
    if name == "LocalParticleTracker":
        from .refined_particles import LocalParticleTracker
        return LocalParticleTracker
    if name == "StreamTransport":
        from .refined_stream import StreamTransport
        return StreamTransport
    if name == "LocalFlowSolver":
        from .local_flow import LocalFlowSolver
        return LocalFlowSolver
    if name == "GridBuilder":
        from .refinement import GridBuilder
        return GridBuilder
    if name == "RectilinearGrid":
        from .grid import RectilinearGrid
        return RectilinearGrid
    if name in {
        "DarcyTransport", "TransportSolver", "TransientTransportSolver",
        "ParticleTracker", "RandomWalkTransportSolver", "ChannelParticleTracker",
    }:
        from importlib import import_module

        module = import_module("DARCY_WARP_PACKAGE.transport")
        return getattr(module, name)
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
