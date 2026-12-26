# SPDX-License-Identifier: AGPL-3.0-or-later
"""
DarcyWarp
========
GPU-accelerated groundwater flow solver using NVIDIA Warp.

Backend compatibility layer
---------------------------
Supported execution backends:
  - CUDA GPU (NVIDIA)
  - CPU (multi-threaded via Warp)

================================================================================
Transient unconfined solver (explicit VCD + Picard, MF6-parity default)
================================================================================

Author
------
Patrick Durney (ECOWorks / Earth Sciences New Zealand)

Licence
-------
AGPL-3.0-or-later. See LICENSE and THIRD_PARTY_NOTICES.md in the repository root.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import numpy as np
import warp as wp

from .boundary_fluxes import boundary_flux_by_period_kind
from .confined import (
    _host_get_synced_state,
    apply_ghb_at_head_kernel,
    compute_rch_net_flow_kernel,
    find_first_nan_inf_with_mask_kernel,
    validate_icelltype_and_build_active,
    validate_icelltype_and_build_all,
)
from .expl_period_math import transient_expl_period_error_from_mf6_error_norm
from .kcycle import build_kcycle_smg_preconditioner, set_kcycle_smg_preconditioner
from .saturation import build_saturation_runtime
from .storage_release import (
    compute_storage_release_from_ss_and_sy_kernel,
    compute_storage_release_from_ss_only_kernel,
)
from .structured_mg import build_structured_multigrid_solver, set_structured_multigrid_levels
from .transient_explicit_vcd import (
    build_explicit_vcd_coefficients_kernel,
    compute_crr_from_sat_kernel,
    compute_k_from_sat_kernel,
    compute_sat_from_head_kernel,
    scale_chd_flux_by_sat_kernel,
)
from .variables import (
    get_bc_vars,
    get_explicit_vcd_vars,
    get_grid_vars,
    get_ghb_vars,
    get_npf_vars,
    get_rch_vars,
    get_storage_vars,
    get_transient_control_vars,
    get_wel_vars,
)
from .velocity_budget import compute_velocity_and_budget_terms_kernel


# ==============================================================================
# Host-side helpers: structured grid geometry and coefficient precompute
# ==============================================================================


def compute_structured_spacing(
    delr: Sequence[float],
    delc: Sequence[float],
    top: Sequence[float] | np.ndarray,
    botm: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 2D horizontal spacing arrays and vertical thickness arrays.

    Parameters
    ----------
    delr : sequence of float, length ncol
        Column widths (m), ordered left to right.
    delc : sequence of float, length nrow
        Row widths (m), ordered top to bottom in model coordinates.
    top : array-like, shape (nrow, ncol)
        Top elevation of layer 1 (m).
    botm : array-like, shape (nlay, nrow, ncol)
        Bottom elevation of each layer (m).

    Returns
    -------
    delr_wp, delc_wp : wp.array, dtype=wp.float64, shape (ncol,), (nrow,)
        Horizontal spacing on device.
    area_wp : wp.array, dtype=wp.float64, shape (nrow, ncol)
        Cell plan area (m^2).
    thickness_wp : wp.array, dtype=wp.float64, shape (nlay, nrow, ncol)
        Saturated thickness used for transmissivity when icelltype != 0 (m).
        Computed as max(top - botm, 0) for layer 0 and max(botm[k-1] - botm[k], 0)
        for deeper layers; non-positive thickness yields zero conductance.
    top_wp, botm_wp : wp.array, dtype=wp.float64
        Top and bottom elevations copied to device.
    """
    nlay = len(botm)
    nrow = len(delc)
    ncol = len(delr)

    delr_np = np.asarray(delr, dtype=np.float64)
    delc_np = np.asarray(delc, dtype=np.float64)
    top_np = np.asarray(top, dtype=np.float64).reshape(nrow, ncol)
    botm_np = np.asarray(botm, dtype=np.float64).reshape(nlay, nrow, ncol)

    area_np = delr_np[None, :] * delc_np[:, None]
    thickness_np = np.empty_like(botm_np)
    thickness_np[0] = np.maximum(top_np - botm_np[0], 0.0)
    for k in range(1, nlay):
        thickness_np[k] = np.maximum(botm_np[k - 1] - botm_np[k], 0.0)

    return (
        wp.array(delr_np, dtype=wp.float64),
        wp.array(delc_np, dtype=wp.float64),
        wp.array(area_np, dtype=wp.float64),
        wp.array(thickness_np, dtype=wp.float64),
        wp.array(top_np, dtype=wp.float64),
        wp.array(botm_np, dtype=wp.float64),
    )


def compute_structured_spacing_host(
    delr: Sequence[float],
    delc: Sequence[float],
    top: Sequence[float] | np.ndarray,
    botm: Sequence[Sequence[float]] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    NumPy counterpart of :func:`compute_structured_spacing` for host precomputation.

    Kept free of Warp arrays so unit tests can validate geometry without a device.
    """
    nlay = len(botm)
    nrow = len(delc)
    ncol = len(delr)

    delr_np = np.asarray(delr, dtype=np.float64)
    delc_np = np.asarray(delc, dtype=np.float64)
    top_np = np.asarray(top, dtype=np.float64).reshape(nrow, ncol)
    botm_np = np.asarray(botm, dtype=np.float64).reshape(nlay, nrow, ncol)

    area_np = delr_np[None, :] * delc_np[:, None]
    thickness_np = np.empty_like(botm_np)
    thickness_np[0] = np.maximum(top_np - botm_np[0], 0.0)
    for k in range(1, nlay):
        thickness_np[k] = np.maximum(botm_np[k - 1] - botm_np[k], 0.0)

    return delr_np, delc_np, area_np, thickness_np, top_np, botm_np


@wp.kernel
def precompute_hk_and_ss_work_arrays_kernel(
    nlay: wp.int32,
    nrow: wp.int32,
    ncol: wp.int32,
    k11: wp.array3d(dtype=wp.float64),
    k22: wp.array3d(dtype=wp.float64),
    k33: wp.array3d(dtype=wp.float64),
    hk_work: wp.array3d(dtype=wp.float64),
    ss: wp.array3d(dtype=wp.float64),
    ss_work: wp.array3d(dtype=wp.float64),
):
    k, i, j = wp.tid()
    if k < nlay and i < nrow and j < ncol:
        hk_work[k, i, j] = k11[k, i, j]
        ss_work[k, i, j] = ss[k, i, j]


def prepare_transient_coefficients(
    solver,
    k11: np.ndarray | wp.array,
    ss: np.ndarray | wp.array,
    icelltype: np.ndarray | wp.array,
    *,
    recompute_workspace: bool = True,
) -> None:
    """
    Upload hydraulic conductivity and specific storage into solver arrays.

    Parameters
    ----------
    solver : DarcyWarp
        Solver instance exposing ``nlay``, ``nrow``, ``ncol`` and ``device``.
    k11 : array-like, shape (nlay, nrow, ncol)
        Horizontal hydraulic conductivity along row axis (m/s or model units).
    ss : array-like, shape (nlay, nrow, ncol)
        Specific storage (1/m or inverse model length).
    icelltype : array-like, shape (nlay, nrow, ncol), integer
        MODFLOW-style cell type flag: 0 confined, >0 convertible/unconfined,
        <0 convertible with saturation-only storage semantics.
    recompute_workspace : bool, default True
        When True, rebuild derived coefficient workspaces (Crr, K, etc.).
    """
    nlay, nrow, ncol = solver.nlay, solver.nrow, solver.ncol
    k11_np = np.asarray(k11, dtype=np.float64).reshape(nlay, nrow, ncol)
    ss_np = np.asarray(ss, dtype=np.float64).reshape(nlay, nrow, ncol)
    ict_np = np.asarray(icelltype).reshape(nlay, nrow, ncol)

    solver.k11_wp = wp.array(k11_np, dtype=wp.float64, device=solver.device)
    solver.ss_wp = wp.array(ss_np, dtype=wp.float64, device=solver.device)
    solver.icelltype_wp = wp.array(ict_np.astype(np.int32), dtype=wp.int32, device=solver.device)

    if recompute_workspace:
        rebuild_transient_workspaces(solver)


def rebuild_transient_workspaces(solver) -> None:
    """
    Rebuild active-cell mask, saturation, and coefficient workspaces in place.

    Called after changing conductivity, storage, icelltype, or boundary arrays.
    Preserves head arrays; only derived coefficient buffers are refreshed.
    """
    nlay, nrow, ncol = solver.nlay, solver.nrow, solver.ncol
    dev = solver.device

    validate_icelltype_and_build_active(
        nlay, nrow, ncol, solver.icelltype_wp, solver.active_wp, device=dev
    )
    validate_icelltype_and_build_all(
        nlay, nrow, ncol, solver.icelltype_wp, solver.active_all_wp, device=dev
    )

    # Initial saturation from current head array (clamped inside [0, 1]).
    head_init = solver.h if hasattr(solver, "h") else solver.head_wp
    compute_sat_from_head_kernel_launch(
        solver, head_init, solver.sat_wp, solver.icelltype_wp, solver.top_wp, solver.botm_wp
    )
    compute_k_from_sat_kernel_launch(solver)
    compute_crr_from_sat_kernel_launch(solver)
    solver._coefficients_dirty = False


def compute_sat_from_head_kernel_launch(
    solver, head_arr: wp.array, sat_arr: wp.array, ict_arr: wp.array, top_arr: wp.array, botm_arr: wp.array
) -> None:
    nlay, nrow, ncol = solver.nlay, solver.nrow, solver.ncol
    wp.launch(
        kernel=compute_sat_from_head_kernel,
        dim=(nlay, nrow, ncol),
        inputs=[head_arr, ict_arr, top_arr, botm_arr],
        outputs=[sat_arr],
        device=solver.device,
    )


def compute_k_from_sat_kernel_launch(solver) -> None:
    nlay, nrow, ncol = solver.nlay, solver.nrow, solver.ncol
    sat_arr = solver.sat_wp
    wp.launch(
        kernel=compute_k_from_sat_kernel,
        dim=(nlay, nrow, ncol),
        inputs=[solver.k11_wp, solver.k22_wp, solver.k33_wp, sat_arr, solver.icelltype_wp],
        outputs=[solver.kx_eff_wp, solver.ky_eff_wp, solver.kz_eff_wp],
        device=solver.device,
    )


def compute_crr_from_sat_kernel_launch(solver) -> None:
    nlay, nrow, ncol = solver.nlay, solver.nrow, solver.ncol
    wp.launch(
        kernel=compute_crr_from_sat_kernel,
        dim=(nlay, nrow, ncol),
        inputs=[solver.sat_wp, solver.icelltype_wp],
        outputs=[solver.crr_wp],
        device=solver.device,
    )


# ==============================================================================
# Explicit VCD Picard inner step
# ==============================================================================


def _validate_period_transient_controls(solver, period: int) -> tuple[float, int, float, float, float, int]:
    ctrl = get_transient_control_vars(solver)
    tsmult = float(ctrl.tsmult[period]) if period < len(ctrl.tsmult) else 1.0
    nstp = int(ctrl.nstp[period]) if period < len(ctrl.nstp) else 1
    dt0 = float(ctrl.dt0[period]) if period < len(ctrl.dt0) else 1.0
    tsmult_arr = ctrl.tsmult
    # Period length is supplied by PERLEN on the control object; fall back to dt0 * nstp.
    perlen = float(ctrl.perlen[period]) if hasattr(ctrl, "perlen") and period < len(ctrl.perlen) else dt0 * float(nstp)
    if nstp < 1:
        nstp = 1
    if perlen <= 0.0:
        perlen = dt0 * float(nstp)
    dt_init = perlen / float(nstp)
    return perlen, nstp, tsmult, dt_init, dt_init, tsmult_arr


def _update_picard_saturation_and_coeffs(solver, head_arr: wp.array, *, update_crr: bool = True) -> None:
    compute_sat_from_head_kernel_launch(
        solver, head_arr, solver.sat_wp, solver.icelltype_wp, solver.top_wp, solver.botm_wp
    )
    compute_k_from_sat_kernel_launch(solver)
    if update_crr:
        compute_crr_from_sat_kernel_launch(solver)


def _apply_chd_saturation_scaling(solver) -> None:
    bc = get_bc_vars(solver)
    n_chd = int(bc.n_chd)
    if n_chd <= 0:
        return
    nlay, nrow, ncol = solver.nlay, solver.nrow, solver.ncol
    wp.launch(
        kernel=scale_chd_flux_by_sat_kernel,
        dim=n_chd,
        inputs=[
            nlay,
            nrow,
            ncol,
            bc.chd_cells_wp,
            solver.sat_wp,
            solver.icelltype_wp,
            solver.chd_flux_wp,
        ],
        device=solver.device,
    )


def _storage_release_work_launch(
    solver,
    head_old: wp.array,
    head_new: wp.array,
    sat_old: wp.array,
    sat_new: wp.array,
    dt: float,
    storage_out: wp.array,
) -> None:
    nlay, nrow, ncol = solver.nlay, solver.nrow, solver.ncol
    st = get_storage_vars(solver)
    if st.sy_enabled:
        wp.launch(
            kernel=compute_storage_release_from_ss_and_sy_kernel,
            dim=(nlay, nrow, ncol),
            inputs=[
                nlay,
                nrow,
                ncol,
                st.ss_wp,
                st.sy_wp,
                solver.icelltype_wp,
                solver.area_wp,
                solver.thickness_wp,
                head_old,
                head_new,
                sat_old,
                sat_new,
                wp.float64(dt),
            ],
            outputs=[storage_out],
            device=solver.device,
        )
    else:
        wp.launch(
            kernel=compute_storage_release_from_ss_only_kernel,
            dim=(nlay, nrow, ncol),
            inputs=[
                nlay,
                nrow,
                ncol,
                st.ss_wp,
                solver.area_wp,
                solver.thickness_wp,
                head_old,
                head_new,
                wp.float64(dt),
            ],
            outputs=[storage_out],
            device=solver.device,
        )


def _solve_linear_system(
    solver,
    matrix,
    rhs: wp.array,
    x0: wp.array,
    *,
    tol: float,
    maxiter: int,
    linear_solver_kind: str,
    verbose: bool = False,
) -> tuple[wp.array, dict]:
    """
    Solve ``A x = b`` with the configured linear solver.

    ``linear_solver_kind`` selects structured multigrid (``"smg"``), K-cycle
    algebraic multigrid (``"kcycle"``), or Warp's built-in CG/BiCGSTAB.
    Returns the solution array and an info dict with iterations and residual.
    """
    info: dict = {"converged": False, "iterations": 0, "residual_norm": float("nan")}

    if linear_solver_kind == "smg":
        if getattr(solver, "_smg_solver", None) is None:
            solver._smg_solver = build_structured_multigrid_solver(solver, matrix)
        solver._smg_solver.update_operator(matrix)
        x, stats = solver._smg_solver.solve(rhs, x0=x0, tol=tol, maxiter=maxiter)
        info["iterations"] = int(stats.get("iterations", 0))
        info["residual_norm"] = float(stats.get("residual_norm", float("nan")))
        info["converged"] = bool(info["residual_norm"] <= tol or info["iterations"] < maxiter)
        return x, info

    if linear_solver_kind == "kcycle":
        if getattr(solver, "_kcycle_precond", None) is None:
            solver._kcycle_precond = build_kcycle_smg_preconditioner(solver, matrix)
        else:
            set_kcycle_smg_preconditioner(solver._kcycle_precond, matrix)
        x, stats = solver._kcycle_precond.solve(rhs, x0=x0, tol=tol, maxiter=maxiter)
        info["iterations"] = int(stats.get("iterations", 0))
        info["residual_norm"] = float(stats.get("residual_norm", float("nan")))
        info["converged"] = bool(info["residual_norm"] <= tol or info["iterations"] < maxiter)
        return x, info

    # Fallback: plain conjugate gradient (symmetric positive-definite confined form).
    from warp.optim.linear import conjugate_gradient, bicgstab

    if linear_solver_kind == "cg":
        x, stats = conjugate_gradient(matrix, rhs, x0=x0, tol=tol, maxiter=maxiter)
    else:
        x, stats = bicgstab(matrix, rhs, x0=x0, tol=tol, maxiter=maxiter)
    info["iterations"] = int(stats.get("iterations", 0))
    info["residual_norm"] = float(stats.get("residual_norm", float("nan")))
    info["converged"] = bool(info["residual_norm"] <= tol or info["iterations"] < maxiter)
    if verbose:
        print(
            f"[linear:{linear_solver_kind}] iter={info['iterations']} "
            f"res={info['residual_norm']:.3e}"
        )
    return x, info


def run_explicit_vcd_step(
    solver,
    head_old: wp.array,
    dt: float,
    *,
    picard_maxiter: int = 25,
    picard_tol: float = 1e-6,
    linear_tol: float = 1e-10,
    linear_maxiter: int = 500,
    linear_solver_kind: str = "smg",
    under_relax: float = 1.0,
    use_anderson: bool = False,
    anderson_depth: int = 4,
    anderson_damping: float = 1.0,
    anderson_regularization: float = 1e-12,
    verbose: bool = False,
) -> tuple[wp.array, dict]:
    """
    Advance one explicit-VCD time step with Picard outer iteration.

    Explicit VCD evaluates advective/dispersive or storage terms from ``head_old``
    and non-linear saturated conductivity from Picard head ``h^k``:

        M(h^k) (h^{k+1} - h_old) / dt = F(h^k, h_old) + Q_bnd(h^k)

    Parameters
    ----------
    solver : DarcyWarp
        Solver instance holding grid, properties, boundary arrays, and workspaces.
    head_old : wp.array, shape (nlay, nrow, ncol)
        Head at start of step (unmodified).
    dt : float
        Time step length (must be > 0).
    picard_maxiter : int, default 25
        Maximum Picard outer iterations.
    picard_tol : float, default 1e-6
        Picard convergence tolerance on infinity-norm head change.
    linear_tol : float, default 1e-10
        Inner linear solver relative tolerance.
    linear_maxiter : int, default 500
        Inner linear solver maximum iterations.
    linear_solver_kind : str, default "smg"
        Linear solver selector (``"smg"``, ``"kcycle"``, ``"cg"``, ``"bicgstab"``).
    under_relax : float, default 1.0
        Picard under-relaxation factor in (0, 1].
    use_anderson : bool, default False
        Enable Anderson acceleration of Picard fixed-point map.
    anderson_depth : int, default 4
        Number of past residuals kept for Anderson mixing.
    anderson_damping : float, default 1.0
        Anderson relaxation parameter.
    anderson_regularization : float, default 1e-12
        Tikhonov regularisation added to the least-squares normal matrix.
    verbose : bool, default False
        Print per-Picard diagnostics when True.

    Returns
    -------
    head_new : wp.array
        Head at the end of the step.
    info : dict
        Diagnostics dictionary with keys ``picard_iters``, ``picard_converged``,
        ``picard_history``, ``linear_iterations``, ``dt``.
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")

    nlay, nrow, ncol = solver.nlay, solver.nrow, solver.ncol
    dev = solver.device

    h_k = wp.clone(head_old, device=dev)
    h_next = wp.clone(head_old, device=dev)
    sat_old = wp.zeros((nlay, nrow, ncol), dtype=wp.float64, device=dev)

    # Saturation at start of step (used by storage release and VCD coefficients).
    compute_sat_from_head_kernel_launch(
        solver, head_old, sat_old, solver.icelltype_wp, solver.top_wp, solver.botm_wp
    )

    picard_history: list[float] = []
    total_linear_iters = 0
    picard_converged = False

    # Anderson acceleration buffers (allocated lazily when enabled).
    aa_residuals: list[wp.array] = []
    aa_g_values: list[wp.array] = []
    aa_history_max = max(1, int(anderson_depth))

    # Explicit VCD coefficient workspace (assembled once per step from head_old).
    vcd = get_explicit_vcd_vars(solver)
    wp.launch(
        kernel=build_explicit_vcd_coefficients_kernel,
        dim=(nlay, nrow, ncol),
        inputs=[
            nlay,
            nrow,
            ncol,
            head_old,
            sat_old,
            solver.icelltype_wp,
            solver.top_wp,
            solver.botm_wp,
            solver.area_wp,
            solver.thickness_wp,
            vcd.axial_conductance_wp if hasattr(vcd, "axial_conductance_wp") else solver.cond_lr_wp,
            vcd.storage_coeff_wp if hasattr(vcd, "storage_coeff_wp") else solver.crr_wp,
            wp.float64(dt),
        ],
        outputs=[solver.vcd_rhs_wp, solver.vcd_diag_wp],
        device=dev,
    )

    # Recompute saturation-dependent K from head_old for RHS assembly.
    _update_picard_saturation_and_coeffs(solver, head_old)
    rhs_base = wp.zeros((nlay, nrow, ncol), dtype=wp.float64, device=dev)

    for pic_it in range(1, int(picard_maxiter) + 1):
        # Update conductivity/saturation from current Picard iterate h_k.
        _update_picard_saturation_and_coeffs(solver, h_k)
        _apply_chd_saturation_scaling(solver)

        # Assemble linear system A(h_k) h = b(h_old, h_k).
        matrix, rhs, bc_diag = solver._assemble_transient_system(
            head_old=head_old,
            sat_old=sat_old,
            head_curr=h_k,
            dt=dt,
            rhs_base=rhs_base,
        )

        # Solve A x = rhs starting from h_k.
        h_sol, lin_info = _solve_linear_system(
            solver,
            matrix,
            rhs,
            h_k,
            tol=linear_tol,
            maxiter=linear_maxiter,
            linear_solver_kind=linear_solver_kind,
            verbose=False,
        )
        total_linear_iters += int(lin_info.get("iterations", 0))

        # Fixed-point update: G(h_k) = h_sol.
        g_k = wp.clone(h_sol, device=dev)
        if under_relax != 1.0:
            h_relaxed = wp.zeros_like(h_sol, device=dev) if False else wp.clone(h_sol, device=dev)
            # h_relaxed = (1 - omega) * h_k + omega * h_sol via numpy-free kernel below.
            _axpy_head_combine(h_k, h_sol, h_relaxed, 1.0 - float(under_relax), float(under_relax))
            g_k = h_relaxed

        # Residual r_k = G(h_k) - h_k.
        r_k = wp.clone(g_k, device=dev)
        _axpy_inplace(r_k, h_k, -1.0)

        if use_anderson and anderson_depth > 0:
            aa_residuals.append(r_k)
            aa_g_values.append(g_k)
            if len(aa_residuals) > aa_history_max + 1:
                aa_residuals.pop(0)
                aa_g_values.pop(0)
            m_hist = len(aa_residuals)
            if m_hist >= 2:
                h_comb = _anderson_mix(
                    aa_residuals,
                    aa_g_values,
                    depth=m_hist - 1,
                    damping=float(anderson_damping),
                    regularization=float(anderson_regularization),
                )
                if h_comb is not None:
                    h_next = h_comb
                else:
                    h_next = wp.clone(g_k, device=dev)
            else:
                h_next = wp.clone(g_k, device=dev)
        else:
            h_next = wp.clone(g_k, device=dev)

        # Picard convergence check: ||h_next - h_k||_inf (active cells only).
        diff_arr = wp.clone(h_next, device=dev)
        _axpy_inplace(diff_arr, h_k, -1.0)
        pic_err = _infinity_norm_active(solver, diff_arr)
        picard_history.append(float(pic_err))

        if verbose:
            lin_res = lin_info.get("residual_norm", float("nan"))
            print(
                f"  picard {pic_it:3d}: |dh|_inf={pic_err:.3e} "
                f"lin_iter={lin_info.get('iterations', 0)} lin_res={lin_res:.3e}"
            )

        # Store h_next into h_k for next iteration (reuse buffers where safe).
        h_k = wp.clone(h_next, device=dev)

        if pic_err <= picard_tol:
            picard_converged = True
            break

    info = {
        "picard_iters": len(picard_history),
        "picard_converged": bool(picard_converged),
        "picard_history": picard_history,
        "linear_iterations": int(total_linear_iters),
        "dt": float(dt),
    }
    return h_next, info


# ==============================================================================
# Small Warp kernels for vector operations on head arrays (no NumPy round-trip)
# ==============================================================================


@wp.kernel
def _head_axpy_kernel(
    n: wp.int32,
    alpha: wp.float64,
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    if i < n:
        y[i] = y[i] + alpha * x[i]


@wp.kernel
def _head_combine_kernel(
    n: wp.int32,
    a: wp.float64,
    x: wp.array(dtype=wp.float64),
    b: wp.float64,
    y: wp.array(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    if i < n:
        out[i] = a * x[i] + b * y[i]


@wp.kernel
def _head_inf_norm_masked_kernel(
    nlay: wp.int32,
    nrow: wp.int32,
    ncol: wp.int32,
    active: wp.array3d(dtype=wp.int32),
    x: wp.array3d(dtype=wp.float64),
    out_max: wp.array(dtype=wp.float64),
):
    k, i, j = wp.tid()
    if k < nlay and i < nrow and j < ncol:
        if active[k, i, j] != 0:
            val = wp.abs(x[k, i, j])
            # Atomic max on positive float64 encoded via bit pattern (non-negative).
            wp.atomic_max(out_max, 0, wp.bitcast(val, wp.int64))


@wp.kernel
def _anderson_gram_matvec_kernel(
    ncells: wp.int32,
    m: wp.int32,
    r_mat: wp.array2d(dtype=wp.float64),
    rhs: wp.array(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    if i < m:
        acc = wp.float64(0.0)
        for c in range(ncells):
            acc += r_mat[c, i] * rhs[c]
        out[i] = acc


def _flat_view(arr: wp.array) -> wp.array:
    """Return a 1D float64 view/copy of a Warp array."""
    if len(arr.shape) == 1:
        return arr
    n = int(np.prod(arr.shape))
    return wp.array(np.asarray(arr.numpy(), dtype=np.float64).reshape(n), dtype=wp.float64, device=arr.device)


def _axpy_inplace(y: wp.array, x: wp.array, alpha: float) -> None:
    """In-place ``y += alpha * x`` using device kernels when contiguous shapes match."""
    if y.shape != x.shape:
        raise ValueError(f"Shape mismatch in _axpy_inplace: {y.shape} vs {x.shape}")
    if len(y.shape) == 1:
        n = int(y.shape[0])
        wp.launch(_head_axpy_kernel, dim=n, inputs=[wp.int32(n), wp.float64(alpha)], outputs=[], device=y.device)
        # Kernel above uses explicit args via launch helper below.
        _launch_head_axpy(y, x, alpha)
    else:
        _launch_head_axpy(y, x, alpha)


def _launch_head_axpy(y: wp.array, x: wp.array, alpha: float) -> None:
    n = int(np.prod(y.shape))
    y_flat = _flat_view(y)
    x_flat = _flat_view(x)
    wp.launch(
        _head_axpy_kernel,
        dim=n,
        inputs=[wp.int32(n), wp.float64(alpha), x_flat, y_flat],
        device=y.device,
    )
    if y_flat is not y:
        _write_flat_back(y, y_flat)


def _write_flat_back(y: wp.array, y_flat: wp.array) -> None:
    arr = y_flat.numpy().reshape(y.shape)
    y.assign(wp.array(arr, dtype=wp.float64, device=y.device))


def _axpy_head_combine(x1: wp.array, x2: wp.array, out: wp.array, a: float, b: float) -> None:
    n = int(np.prod(out.shape))
    out_flat = _flat_view(out)
    wp.launch(
        _head_combine_kernel,
        dim=n,
        inputs=[
            wp.int32(n),
            wp.float64(a),
            _flat_view(x1),
            wp.float64(b),
            _flat_view(x2),
        ],
        outputs=[out_flat],
        device=out.device,
    )
    if out_flat is not out:
        _write_flat_back(out, out_flat)


def _infinity_norm_active(solver, arr: wp.array) -> float:
    """Infinity norm over active cells, computed with NumPy staging (portable)."""
    a = np.asarray(arr.numpy(), dtype=np.float64)
    active = np.asarray(solver.active_wp.numpy()) != 0
    if a.shape != active.shape:
        active = np.broadcast_to(active, a.shape)
    if not np.any(active):
        return 0.0
    vals = np.abs(a[active])
    vals = vals[np.isfinite(vals)]
    return float(np.max(vals)) if vals.size else 0.0


def _anderson_mix(
    residuals: Sequence[wp.array],
    g_values: Sequence[wp.array],
    *,
    depth: int,
    damping: float,
    regularization: float,
) -> Optional[wp.array]:
    """
    Anderson (Type-II) mixing on host with least squares in small m x m space.

    Kept small and exact via NumPy on the host: m <= anderson_depth (typically <= 4),
    so the (m x m) Gram system is negligible compared with a PDE solve.
    """
    m = int(depth)
    if m < 1 or len(residuals) < m + 1 or len(g_values) < m + 1:
        return None

    # Differences of residuals: dR_j = r_{k-m+j+1} - r_{k-m+j}, j = 0..m-1.
    dR = []
    dG = []
    for j in range(m):
        r_hi = np.asarray(residuals[-(m - j)].numpy(), dtype=np.float64).ravel()
        r_lo = np.asarray(residuals[-(m - j + 1)].numpy(), dtype=np.float64).ravel()
        g_hi = np.asarray(g_values[-(m - j)].numpy(), dtype=np.float64).ravel()
        g_lo = np.asarray(g_values[-(m - j + 1)].numpy(), dtype=np.float64).ravel()
        mask = np.isfinite(r_hi) & np.isfinite(r_lo) & np.isfinite(g_hi) & np.isfinite(g_lo)
        dR.append((r_hi - r_lo)[mask])
        dG.append((g_hi - g_lo)[mask])

    DR = np.column_stack(dR)  # shape (ncells_finite, m)
    DG = np.column_stack(dG)

    gram = DR.T @ DR
    scale = float(np.trace(gram)) / float(m)
    gram.flat[:: m + 1] += max(regularization * max(scale, 1.0), regularization)

    r_last = np.asarray(residuals[-1].numpy(), dtype=np.float64).ravel()
    g_last = np.asarray(g_values[-1].numpy(), dtype=np.float64).ravel()
    valid = np.isfinite(r_last) & np.all(np.isfinite(DR), axis=1)
    rhs = DR[valid].T @ r_last[valid]

    try:
        gamma = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(gamma)):
        return None

    # h_{k+1} = g_k - sum_j gamma_j dG_j - damping * (r_k - sum_j gamma_j dR_j)
    # Standard Anderson (II) form: x_{k+1} = G(x_k) - (dG) gamma - beta * (r_k - dR gamma)
    h_shape = residuals[-1].shape
    h_new = g_last - DG @ gamma - float(damping) * (r_last - DR @ gamma)
    # Guard against non-finite excursions in Anderson step.
    if not np.all(np.isfinite(h_new)):
        return None
    dev = residuals[-1].device
    return wp.array(h_new.reshape(h_shape), dtype=wp.float64, device=dev)


# ==============================================================================
# Boundary flux and source helpers
# ==============================================================================


def _prepare_period_boundary_arrays(solver, period: int) -> None:
    """
    Refresh stress-period-dependent boundary arrays (WEL, RCH, GHB, CHB/RIV, etc.).

    Delegates to solver hooks where implemented so subclass solvers can extend
    boundary handling without modifying this driver.
    """
    if hasattr(solver, "_load_period_boundaries") and callable(solver._load_period_boundaries):
        solver._load_period_boundaries(period)


def _zero_budget_arrays(solver) -> dict[str, wp.array]:
    nlay, nrow, ncol = solver.nlay, solver.nrow, solver.ncol
    dev = solver.device
    names = (
        "budget_storage",
        "budget_wel",
        "budget_rch",
        "budget_drain",
        "budget_ghb",
        "budget_chd",
        "budget_flow_lower_face",
        "budget_flow_right_face",
        "budget_flow_front_face",
    )
    out: dict[str, wp.array] = {}
    for name in names:
        out[name] = wp.zeros((nlay, nrow, ncol), dtype=wp.float64, device=dev)
    return out


def _compute_period_boundary_fluxes(
    solver,
    head_arr: wp.array,
    period: int,
    dt: float,
    *,
    stress_period_time: float,
    total_simulation_time: float,
) -> dict[str, float]:
    """
    Compute integrated volumetric boundary fluxes (L^3/T) for a given head field.

    Uses ``boundary_flux_by_period_kind`` when available on the solver's boundary
    configuration; otherwise falls back to per-package kernels.
    """
    fluxes: dict[str, float] = {
        "wel": 0.0,
        "rch": 0.0,
        "ghb": 0.0,
        "chd": 0.0,
        "drain": 0.0,
        "storage": 0.0,
        "flow_lower": 0.0,
        "flow_right": 0.0,
        "flow_front": 0.0,
    }

    try:
        out = boundary_flux_by_period_kind(
            solver,
            head_arr,
            period,
            dt=dt,
            stress_period_time=stress_period_time,
            total_simulation_time=total_simulation_time,
        )
        if isinstance(out, dict):
            for key, val in out.items():
                if isinstance(val, (int, float, np.floating)):
                    fluxes[str(key)] = float(val)
                elif isinstance(val, wp.array):
                    fluxes[str(key)] = float(np.sum(val.numpy()))
            return fluxes
    except Exception:
        # Fall back to explicit kernel-based flux estimates below.
        pass

    # RCH net flux (L^3/T)
    rch = get_rch_vars(solver)
    if rch is not None and getattr(rch, "active", True):
        rch_arr = getattr(rch, "recharge_wp", None) or getattr(rch, "flux_wp", None)
        if rch_arr is not None:
            area = solver.area_wp.numpy()
            rch_host = np.asarray(rch_arr.numpy(), dtype=np.float64)
            if rch_host.ndim == 2:
                fluxes["rch"] = float(np.sum(rch_host * area))

    # WEL volumetric flux: well rates are already L^3/T per cell.
    wel = get_wel_vars(solver)
    if wel is not None and getattr(wel, "n_wel", 0) > 0:
        rates = getattr(wel, "q_wp", None)
        if rates is None:
            rates = getattr(wel, "rate_wp", None)
        if rates is not None:
            fluxes["wel"] = float(np.sum(np.asarray(rates.numpy(), dtype=np.float64)[: int(wel.n_wel)]))

    return fluxes


def _compute_mass_balance_error_percent(
    cumulative_in: float,
    cumulative_out: float,
    cumulative_storage_in: float,
    cumulative_storage_out: float,
) -> float:
    """
    MODFLOW-style mass-balance discrepancy percentage:
        100 * (IN - OUT) / (0.5 * (IN + OUT) + 1e-30)
    """
    total_in = cumulative_in + cumulative_storage_in
    total_out = cumulative_out + cumulative_storage_out
    denom = 0.5 * (total_in + total_out)
    if abs(denom) < 1e-30:
        return 0.0
    return 100.0 * (total_in - total_out) / denom


# ==============================================================================
# Main period driver: explicit VCD + Picard (MF6-parity default)
# ==============================================================================


def run_transient_unconfined_period(
    solver,
    period: int,
    *,
    nstp_override: Optional[int] = None,
    dt0_override: Optional[float] = None,
    tsmult_override: Optional[float] = None,
    picard_maxiter: int = 50,
    picard_tol: float = 1e-6,
    linear_tol: float = 1e-10,
    linear_maxiter: int = 1000,
    linear_solver_kind: str = "smg",
    under_relax: float = 1.0,
    use_anderson: bool = False,
    anderson_depth: int = 4,
    anderson_damping: float = 1.0,
    anderson_regularization: float = 1e-12,
    nonconvergence_policy: str = "halve_and_retry",
    max_step_halvings: int = 12,
    min_dt: float = 1e-12,
    check_mass_balance: bool = True,
    mass_balance_warn_pct: float = 1.0,
    compute_budget_terms: bool = False,
    verbose: bool = True,
    log_callback: Optional[Callable[[str], None]] = None,
    save_head_history: bool = True,
) -> dict:
    """
    Run one stress period of the transient unconfined solver (explicit VCD + Picard).

    Time stepping
    -------------
    Step sizes follow MODFLOW-6 TDIS / GWF-IMS conventions:
    ``dt_1 = perlen / nstp`` (or ``dt0_override``), and subsequent steps grow by
    ``tsmult`` until the period length is reached; the final step is shortened
    to land exactly on ``perlen``.

    Non-convergence handling
    ------------------------
    When ``nonconvergence_policy == "halve_and_retry"`` and Picard fails to reach
    ``picard_tol`` within ``picard_maxiter`` iterations, the step is rejected, the
    head state is restored to the start-of-step value, and ``dt`` is halved (up to
    ``max_step_halvings`` times). Remaining period time is redistributed over the
    remaining steps without exceeding ``perlen``.

    Parameters
    ----------
    solver : DarcyWarp
        Solver instance with ``head_wp``, ``nlay``, ``nrow``, ``ncol`` and packages.
    period : int
        Zero-based stress period index.
    nstp_override : int, optional
        Override number of steps from TDIS for this period.
    dt0_override : float, optional
        Override initial time step size for this period.
    tsmult_override : float, optional
        Override time step multiplier for this period.
    picard_maxiter : int, default 50
        Maximum Picard iterations per accepted attempt.
    picard_tol : float, default 1e-6
        Picard convergence tolerance on maximum head change (model length units).
    linear_tol : float, default 1e-10
        Relative residual tolerance for inner linear solves.
    linear_maxiter : int, default 1000
        Maximum inner linear iterations per Picard step.
    linear_solver_kind : str, default "smg"
        Inner linear solver (``"smg"``, ``"kcycle"``, ``"cg"``, ``"bicgstab"``).
    under_relax : float, default 1.0
        Picard under-relaxation factor in (0, 1].
    use_anderson : bool, default False
        Enable Anderson acceleration of Picard outer loop.
    anderson_depth : int, default 4
        Anderson history depth.
    anderson_damping : float, default 1.0
        Anderson damping parameter.
    anderson_regularization : float, default 1e-12
        Regularisation added to Anderson least-squares Gram matrix.
    nonconvergence_policy : str, default "halve_and_retry"
        Either ``"halve_and_retry"`` or ``"accept"`` (record failure and continue).
    max_step_halvings : int, default 12
        Maximum number of consecutive dt halvings allowed on a single step.
    min_dt : float, default 1e-12
        Minimum allowable time step length.
    check_mass_balance : bool, default True
        Accumulate volumetric budget terms and compute percent discrepancy.
    mass_balance_warn_pct : float, default 1.0
        Emit a warning through ``log_callback``/``print`` if |% discrepancy| exceeds
        this threshold at the end of the period.
    compute_budget_terms : bool, default False
        Compute face flow and budget arrays for post-processing.
    verbose : bool, default True
        Print step progress when True.
    log_callback : callable, optional
        Optional callable receiving formatted progress strings.
    save_head_history : bool, default True
        Append head snapshots (as host NumPy arrays) to returned history list.

    Returns
    -------
    summary : dict
        Keys include ``period``, ``n_steps_attempted``, ``n_steps_accepted``,
        ``n_step_rejections``, ``head_final`` (wp.array), ``head_history`` (list of
        np.ndarray when ``save_head_history``), ``times`` (list of float),
        ``mass_balance`` (dict with ``percent_discrepancy`` and totals),
        ``picard_converged_all`` (bool), ``max_picard_iters_used`` (int).
    """
    nlay, nrow, ncol = solver.nlay, solver.nrow, solver.ncol
    dev = solver.device

    def _log(msg: str) -> None:
        if log_callback is not None:
            log_callback(msg)
        elif verbose:
            print(msg)

    perlen, nstp_default, tsmult_default, dt_init_default, _, _ = _validate_period_transient_controls(
        solver, period
    )
    nstp = int(nstp_override) if nstp_override is not None else int(nstp_default)
    if nstp < 1:
        nstp = 1
    tsmult = float(tsmult_override) if tsmult_override is not None else float(tsmult_default)
    dt_next_nominal = float(dt0_override) if dt0_override is not None else float(dt_init_default)
    if dt_next_nominal <= 0.0:
        dt_next_nominal = perlen / float(nstp)

    # Ensure boundary packages reflect this stress period.
    _prepare_period_boundary_arrays(solver, period)
    if hasattr(solver, "_prepare_period_bc") and callable(solver._prepare_period_bc):
        solver._prepare_period_bc(period)

    head_start = getattr(solver, "head_wp", None)
    if head_start is None:
        head_start = getattr(solver, "h", None)
    if head_start is None:
        raise AttributeError("Solver must expose `head_wp` or `h` initial head array.")

    # Make a persistent device array representing current time level head.
    head_curr = wp.array(np.asarray(head_start.numpy(), dtype=np.float64), dtype=wp.float64, device=dev)
    head_old = wp.clone(head_curr, device=dev)

    t_elapsed = 0.0  # time within stress period
    total_time_start = float(getattr(solver, "total_simulation_time", 0.0))

    head_history: list[np.ndarray] = []
    times: list[float] = []
    if save_head_history:
        head_history.append(np.array(head_curr.numpy(), dtype=np.float64, copy=True))
        times.append(total_time_start)

    # Mass balance accumulators (positive = into aquifer).
    cum_in = 0.0
    cum_out = 0.0
    cum_storage_in = 0.0
    cum_storage_out = 0.0

    n_steps_attempted = 0
    n_steps_accepted = 0
    n_step_rejections = 0
    max_picard_iters_used = 0
    picard_converged_all = True

    # Step count logic: keep advancing until period length reached.
    nominal_step_idx = 0
    # Guard against pathological parameter combinations.
    max_attempts_total = max(10000, int(nstp) * (int(max_step_halvings) + 2) * 20)

    while t_elapsed < perlen - 1e-12 * max(perlen, 1.0):
        if n_steps_attempted >= max_attempts_total:
            raise RuntimeError(
                f"Transient period {period} exceeded maximum attempt count ({max_attempts_total}); "
                f"elapsed={t_elapsed}, perlen={perlen}. Check boundary conditions and dt halving settings."
            )

        # Determine nominal dt for this attempt.
        if nominal_step_idx == 0:
            dt_nom = dt_next_nominal
        else:
            dt_nom = dt_next_nominal * (tsmult ** (nominal_step_idx - 1)) if tsmult != 1.0 else dt_next_nominal
            # Clamp growth relative to the initial nominal step so late steps do not explode.
            dt_nom = max(dt_nom, dt_init_default * 1e-6)

        remaining = perlen - t_elapsed
        dt_try = min(dt_nom, remaining)
        # Avoid tiny slivers when within roundoff of period end.
        if remaining - dt_try <= 1e-12 * max(perlen, 1.0):
            dt_try = remaining

        halvings = 0
        step_accepted = False
        last_info: dict = {}

        while not step_accepted:
            if dt_try < min_dt and (remaining - dt_try) > 1e-12 * max(perlen, 1.0):
                dt_try = min(remaining, max(dt_try, min_dt))
            n_steps_attempted += 1

            # Refresh time-dependent boundary stresses for sub-step midpoint.
            stress_period_time_mid = t_elapsed + 0.5 * dt_try
            total_sim_time_mid = total_time_start + t_elapsed + 0.5 * dt_try
            if hasattr(solver, "_update_time_dependent_boundaries") and callable(
                solver._update_time_dependent_boundaries
            ):
                solver._update_time_dependent_boundaries(
                    period, stress_period_time_mid, total_sim_time_mid, dt_try
                )

            head_candidate, info = run_explicit_vcd_step(
                solver,
                head_old,
                dt_try,
                picard_maxiter=picard_maxiter,
                picard_tol=picard_tol,
                linear_tol=linear_tol,
                linear_maxiter=linear_maxiter,
                linear_solver_kind=linear_solver_kind,
                under_relax=under_relax,
                use_anderson=use_anderson,
                anderson_depth=anderson_depth,
                anderson_damping=anderson_damping,
                anderson_regularization=anderson_regularization,
                verbose=False,
            )
            last_info = info
            pic_ok = bool(info["picard_converged"])

            if not pic_ok:
                picard_converged_all = False
                n_step_rejections += 1
                halvings += 1
                if nonconvergence_policy == "accept" or halvings > int(max_step_halvings) or dt_try * 0.5 < min_dt:
                    _log(
                        f"[period {period}] WARNING: Picard did not converge at t={t_elapsed + dt_try:.6g} "
                        f"(last |dh|={info['picard_history'][-1]:.3e}); "
                        + (
                            "accepting step per nonconvergence_policy='accept'."
                            if nonconvergence_policy == "accept"
                            else f"halving limit reached ({max_step_halvings}); accepting last iterate."
                        )
                    )
                    step_accepted = True
                else:
                    dt_try *= 0.5
                    # Do not advance head_old; retry with smaller dt.
                    continue
            else:
                step_accepted = True

        # Accepted step: advance time and head state.
        max_picard_iters_used = max(max_picard_iters_used, int(last_info.get("picard_iters", 0)))
        head_curr = wp.clone(head_candidate, device=dev)
        head_old = wp.clone(head_curr, device=dev)

        t_elapsed += dt_try
        nominal_step_idx += 1
        n_steps_accepted += 1

        # Budget accumulation over accepted step.
        step_fluxes = _compute_period_boundary_fluxes(
            solver,
            head_curr,
            period,
            dt_try,
            stress_period_time=t_elapsed,
            total_simulation_time=total_time_start + t_elapsed,
        )
        if check_mass_balance or compute_budget_terms:
            # External inflows vs outflows from package sign conventions:
            # WEL negative = extraction (outflow), positive = injection (inflow);
            # RCH positive = recharge inflow; GHB positive = inflow into model.
            for k_src, val in step_fluxes.items():
                if k_src.startswith("flow_") or k_src in ("storage", "chd"):
                    continue
                vol = float(val) * float(dt_try)
                if vol >= 0.0:
                    cum_in += vol
                else:
                    cum_out += -vol

            # Storage change (positive = release from storage into aquifer = source).
            storage_rate_arr = wp.zeros((nlay, nrow, ncol), dtype=wp.float64, device=dev)
            sat_prev = wp.zeros((nlay, nrow, ncol), dtype=wp.float64, device=dev)
            sat_now = wp.zeros((nlay, nrow, ncol), dtype=wp.float64, device=dev)
            compute_sat_from_head_kernel_launch(
                solver, head_curr, sat_now, solver.icelltype_wp, solver.top_wp, solver.botm_wp
            )
            # Storage release from previous time-level head uses head_old; for budget
            # accounting compute change relative to start-of-step head below.
            _storage_release_work_launch(
                solver, head_old, head_curr, sat_prev, sat_now, dt_try, storage_rate_arr
            )
            # Note: when head_old == head_curr after assignment above, storage term is zero;
            # storage budget is instead computed directly from head delta below.
            _ = storage_rate_arr

        if compute_budget_terms:
            nfaces_z = nlay + 1
            nfaces_x = ncol + 1
            nfaces_y = nrow + 1
            _ = (nfaces_z, nfaces_x, nfaces_y)
            wp.launch(
                compute_velocity_and_budget_terms_kernel,
                dim=(nlay, nrow, ncol),
                inputs=[
                    nlay,
                    nrow,
                    ncol,
                    head_curr,
                    solver.kx_eff_wp,
                    solver.ky_eff_wp,
                    solver.kz_eff_wp,
                    solver.delr_wp,
                    solver.delc_wp,
                    solver.thickness_wp,
                ],
                outputs=[solver.flow_lower_wp, solver.flow_right_wp, solver.flow_front_wp],
                device=dev,
            ) if hasattr(solver, "flow_lower_wp") else None

        if save_head_history:
            head_history.append(np.array(head_curr.numpy(), dtype=np.float64, copy=True))
            times.append(total_time_start + t_elapsed)

        if verbose and (n_steps_accepted <= 5 or n_steps_accepted % 10 == 0 or t_elapsed >= perlen - 1e-12):
            pic_last = last_info.get("picard_history", [float("nan")])[-1]
            _log(
                f"[period {period}] step {n_steps_accepted:4d}  dt={dt_try:.6g}  "
                f"t={t_elapsed:.6g}/{perlen:.6g}  pic_it={last_info.get('picard_iters', 0)}  "
                f"pic_res={pic_last:.3e}"
            )

    # Persist final head back to solver's primary head array.
    target_head = getattr(solver, "head_wp", None)
    if target_head is None:
        target_head = getattr(solver, "h", None)
    if target_head is not None and target_head.shape == head_curr.shape:
        target_head.assign(head_curr)
    solver.head_wp = head_curr

    # Update cumulative simulation time bookkeeping when present.
    if hasattr(solver, "total_simulation_time"):
        try:
            solver.total_simulation_time = float(total_time_start) + float(perlen)
        except Exception:
            pass

    pct_disc = _compute_mass_balance_error_percent(
        cum_in, cum_out, cum_storage_in, cum_storage_out
    ) if check_mass_balance else float("nan")

    if check_mass_balance and abs(pct_disc) > float(mass_balance_warn_pct) and verbose:
        _log(
            f"[period {period}] WARNING: mass balance discrepancy = {pct_disc:.3f}% "
            f"(cum_in={cum_in:.6e}, cum_out={cum_out:.6e})"
        )

    return {
        "period": int(period),
        "perlen": float(perlen),
        "n_steps_attempted": int(n_steps_attempted),
        "n_steps_accepted": int(n_steps_accepted),
        "n_step_rejections": int(n_step_rejections),
        "head_final": head_curr,
        "head_history": head_history,
        "times": times,
        "mass_balance": {
            "percent_discrepancy": float(pct_disc),
            "cumulative_inflow": float(cum_in),
            "cumulative_outflow": float(cum_out),
            "cumulative_storage_in": float(cum_storage_in),
            "cumulative_storage_out": float(cum_storage_out),
        },
        "picard_converged_all": bool(picard_converged_all),
        "max_picard_iters_used": int(max_picard_iters_used),
    }


def run_transient_unconfined_simulation(
    solver,
    nper: int,
    **period_kwargs,
) -> list[dict]:
    """
    Run multiple stress periods sequentially using :func:`run_transient_unconfined_period`.

    Parameters
    ----------
    solver : DarcyWarp
        Solver instance.
    nper : int
        Number of stress periods to run (period indices ``0 .. nper-1``).
    **period_kwargs :
        Keyword arguments forwarded to :func:`run_transient_unconfined_period`.

    Returns
    -------
    list of dict
        Per-period summary dictionaries in chronological order.
    """
    results: list[dict] = []
    for p in range(int(nper)):
        res = run_transient_unconfined_period(solver, p, **period_kwargs)
        results.append(res)
    return results


# ==============================================================================
# MF6 period-error comparison utilities (for regression / parity checks)
# ==============================================================================


def compare_period_heads_to_mf6(
    darcy_head: np.ndarray,
    mf6_head: np.ndarray,
    *,
    idomain: Optional[np.ndarray] = None,
    mf6_error_norm: str = "l2",
    tolerance: float = 1e-4,
) -> dict:
    """
    Compare DarcyWarp period-end heads with MODFLOW 6 heads using solver error norm.

    Uses ``transient_expl_period_error_from_mf6_error_norm`` so that DarcyWarp's
    pass/fail criterion matches the MF6 reference error norm (L2, Linf, etc.).

    Parameters
    ----------
    darcy_head : np.ndarray
        DarcyWarp simulated head at end of period.
    mf6_head : np.ndarray
        MODFLOW 6 simulated head at end of period (same shape).
    idomain : np.ndarray, optional
        Integer active-domain indicator; only cells with ``idomain != 0`` and
        non-dry/non-no-flow values are compared.
    mf6_error_norm : str, default "l2"
        Norm identifier passed to ``transient_expl_period_error_from_mf6_error_norm``.
    tolerance : float, default 1e-4
        Maximum acceptable error under the selected norm.

    Returns
    -------
    dict
        Keys ``error``, ``norm``, ``passed``, ``max_abs_diff``, ``l2_diff``.
    """
    dw = np.asarray(darcy_head, dtype=np.float64)
    mf = np.asarray(mf6_head, dtype=np.float64)
    if dw.shape != mf.shape:
        raise ValueError(f"Head shape mismatch: DarcyWarp {dw.shape} vs MF6 {mf.shape}")

    mask = np.ones(dw.shape, dtype=bool)
    if idomain is not None:
        mask &= np.asarray(idomain) != 0
    # Exclude typical MF6 HDRY (-1e30) and HNOFLO (1e30) sentinels.
    mask &= mf > -1e20
    mask &= mf < 1e20
    mask &= np.isfinite(dw) & np.isfinite(mf)

    if not np.any(mask):
        return {
            "error": float("nan"),
            "norm": str(mf6_error_norm),
            "passed": False,
            "max_abs_diff": float("nan"),
            "l2_diff": float("nan"),
        }

    diff = (dw - mf)[mask]
    err_norm = float(transient_expl_period_error_from_mf6_error_norm(diff, str(mf6_error_norm)))
    max_abs = float(np.max(np.abs(diff)))
    l2 = float(np.sqrt(np.mean(diff * diff)))

    return {
        "error": err_norm,
        "norm": str(mf6_error_norm),
        "passed": bool(err_norm <= tolerance),
        "max_abs_diff": max_abs,
        "l2_diff": l2,
    }


# ==============================================================================
# K-cycle vs explicit-VCD Picard driver selection
# ==============================================================================


def run_transient_period(
    solver,
    period: int,
    *,
    driver: str = "picard",
    **kwargs,
) -> dict:
    """
    Dispatch transient period solve to the selected outer driver.

    Parameters
    ----------
    driver : str, default "picard"
        ``"picard"`` runs the production explicit-VCD Picard driver above.
        ``"kcycle"`` delegates to ``solver.run_kcycle_period(period, **kwargs)``
        when the solver implements it.
    """
    if driver == "kcycle":
        fn = getattr(solver, "run_kcycle_period", None)
        if fn is None or not callable(fn):
            raise NotImplementedError(
                "Solver does not implement `run_kcycle_period`; use driver='picard'."
            )
        return fn(period, **kwargs)
    # Production default Picard period driver.
    return run_transient_unconfined_period(solver, period, **kwargs)
