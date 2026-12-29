# SPDX-License-Identifier: AGPL-3.0-or-later
"""Construct structured 2D and 3D groundwater solvers."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any


def resolve_backend(backend=None, device=None, *, threads=None, allow_dev=False):
    """Resolve public groundwater requests without importing a numerical runtime."""
    if backend is None:
        device = "cpu" if device is None else str(device)
        backend = os.environ.get("DARCYWARP_CPU_BACKEND", "rust") if device == "cpu" else "warp"
        if backend not in ("rust", "warp"):
            raise ValueError("DARCYWARP_CPU_BACKEND must be 'warp' or 'rust'")
    if backend not in ("warp", "rust") and not (allow_dev and backend == "rust-dev"):
        raise ValueError("Unknown solver backend")
    if device is None:
        device = "cuda:0" if backend == "warp" else "cpu"
    if backend != "warp" and str(device) != "cpu":
        raise ValueError("Rust requires device='cpu'")
    if backend == "warp" and threads is not None:
        raise ValueError("threads is only available for a Rust CPU backend")
    return backend, str(device)


def prefer_packed_cuda(*, active, pass_through, transient, switching):
    """Use the measured FP64 V-cycle range for steady layered CUDA flow."""
    if transient or switching or active.shape[0] > 4 or active.size < 16384:
        return False
    if pass_through is not None and pass_through.any():
        return False
    # Small footprints benefit most from operating on the free rows.
    # Keep the cached dense line solver for nearly full grids.
    import numpy as np
    return np.count_nonzero(active) <= .85 * active.size


def create_solver(
    *,
    dim: int,
    solver: str = "kcycle",
    nx: int,
    ny: int,
    dx: float | Sequence[float],
    dy: float | Sequence[float] | None = None,
    device: str | None = None,
    backend: str | None = None,
    threads: int | None = None,
    **kwargs: Any,
):
    """
    Create a structured Darcy solver. The default is Rust on CPU.

    Parameters
    ----------
    dim
        Spatial dimension, either ``2`` or ``3``.
    solver
        Solver preference. Accepts canonical backend names
        ``'confined_pcg'``, ``'confined_kcycle'``, and
        ``'unconfined_picard_kcycle'``. The experimental
        ``'unconfined_semismooth_newton_kcycle'`` and ``'unconfined_fas'``
        backends are explicit-only. Legacy aliases ``'pcg'``, ``'kcycle'``,
        ``'multigrid'``, and ``'mg'`` remain available. An explicitly
        requested unconfined backend is preserved and becomes the default
        backend for later ``solve()`` calls; formulation is still selected
        at ``solve`` time. For 3D use ``'kcycle'`` or ``'chebyshev'``.
    nx, ny
        Number of columns and rows.
    dx
        Cell size in the x direction. Layered NPF also accepts nx column widths.
    dy
        Cell size in the y direction. The current 2D solver uses square
        cells, so omit this argument or pass the same value as ``dx``. In 3D
        this defaults to scalar ``dx``. Layered NPF accepts ny row widths.
    device
        Defaults to CPU. An explicit CUDA device selects Warp. Explicit
        ``backend="warp"`` retains its original CUDA device default.
    backend
        Defaults to ``'rust'`` for the standalone layered FP64 solver or a 2D or
        legacy CPU solve. Use ``'rust-dev'`` to retain the full dev API
        and execute its numerical kernels with Rust, including layered NPF.
    threads
        Rust CPU workers. Explicit settings, rust_cpu scopes and
        DARCYWARP_CPU_THREADS take precedence, in that order. Otherwise
        Rust uses one worker regardless of grid size.
    **kwargs
        Extra arguments forwarded to the solver constructor. For 3D supply
        ``nz``. Supply ``dz`` for uniform grids and the development API.

    Returns
    -------
    RustDarcySolver3D, WarpDarcySolver or WarpDarcySolver3D
        A solver instance exposing ``build_*`` and ``solve`` methods.
    """
    backend, device = resolve_backend(backend, device, threads=threads, allow_dev=True)
    # Use the same spelling for native dispatch and 3D validation.
    if dim == 3:
        solver = str(solver).strip().lower()
        if kwargs.get("nz") is None:
            raise ValueError("nz is required for the 3D solver")
    if (backend == "rust" and dim == 3 and solver == "kcycle"
            and kwargs.get("formulation", "mf6_6_6_2_npf") == "mf6_6_6_2_npf"
            and kwargs.get("implementation", "fast") == "fast"):
        from .solvers.rust_cpu import RustDarcySolver3D
        return RustDarcySolver3D(nx=nx, ny=ny, dx=dx, dy=dy, device=device, solver=solver, threads=threads, **kwargs)
    from ._rust.dispatch import cpu_class
    from ._rust.executor import width

    if dim == 3:
        if solver not in {"kcycle", "chebyshev"}:
            raise ValueError("3D solver must be 'kcycle' or 'chebyshev'")
        if kwargs.get("dz") is None:
            raise ValueError("dz is required for the 3D solver")

        from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D

        if device.startswith("vulkan:") and solver == "kcycle" and "implementation" not in kwargs:
            kwargs.setdefault("formulation", "mf6_6_6_2_npf")
            if kwargs["formulation"] == "mf6_6_6_2_npf":
                kwargs["implementation"] = "fast"
        cls = WarpDarcySolver3D if backend == "warp" else cpu_class(
            WarpDarcySolver3D, width(threads)
        )
        return cls(
            nx=nx, ny=ny, dx=dx, dy=dy, device=device, solver=solver, **kwargs
        )
    if dim != 2:
        raise ValueError("dim must be 2 or 3")
    if "nz" in kwargs or "dz" in kwargs:
        raise ValueError("nz/dz are 3D-only arguments.")
    if dy is not None and float(dy) != float(dx):
        raise ValueError(
            "DarcyWarp's 2D solver currently requires square cells: "
            "omit dy or pass dy equal to dx."
        )

    # Validate the backend name before importing any solver module, so
    # callers get clear ValueError messages even if warp is not installed.
    from DARCY_WARP_PACKAGE.solver_capabilities import ALIASES, CAPABILITIES

    solver_norm = str(solver).strip().lower()
    solver_norm = ALIASES.get(solver_norm, solver_norm)
    if solver_norm not in CAPABILITIES:
        raise ValueError(
            "2D solver must be a supported backend: " + ", ".join(CAPABILITIES)
        )

    from DARCY_WARP_PACKAGE.model import WarpDarcySolver

    # Preserve explicitly requested unconfined backends (Picard, semismooth
    # Newton, FAS) as the solve-time default. Legacy aliases and the confined
    # default keep the generic 'pcg'/'kcycle' constructor options, so a
    # 'kcycle' solver can still solve unconfined problems through the
    # formulation-aware default in canonical_solver_name.
    if solver_norm.startswith("unconfined_"):
        solver_type = solver_norm
    elif solver_norm == "confined_pcg":
        solver_type = "pcg"
    else:
        solver_type = "kcycle"

    cls = WarpDarcySolver if backend == "warp" else cpu_class(
        WarpDarcySolver, width(threads)
    )
    return cls(
        nx=nx,
        ny=ny,
        dx=dx,
        device=device,
        solver_type=solver_type,
        **kwargs,
    )
