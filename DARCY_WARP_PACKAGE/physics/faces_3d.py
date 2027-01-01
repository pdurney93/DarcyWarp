# SPDX-License-Identifier: AGPL-3.0-or-later
"""Validation and canonical representation of reciprocal Cartesian faces."""
from __future__ import annotations

import numpy as np
from DARCY_WARP_PACKAGE.config import NP_FLOAT
from DARCY_WARP_PACKAGE.physics.inputs_3d import binary_mask


def validate_reciprocal_faces(*, faces, active, canonicalize=False, copy_arrays=True):
    """Validate nonnegative finite internal faces, with no absolute cutoff.

    Reciprocal values may differ by at most 32 machine epsilons relative to
    their magnitude (using the least precise input dtype). Accepted roundoff
    is canonicalized to the positive-direction value when requested. Exterior
    slots are unused by the stencil; connections touching inactive cells must
    be exactly zero. Substantial asymmetry is never averaged.
    """
    act = binary_mask(value=active, name="active") != 0
    arrays = tuple(np.asarray(face) for face in faces)
    if len(arrays) != 6 or any(a.shape != act.shape for a in arrays):
        raise ValueError("Six face arrays must match active shape (nz, ny, nx).")
    for index, a in enumerate(arrays):
        if np.any(~np.isfinite(a)) or np.any(a < 0.0):
            bad = ~np.isfinite(a) | (a < 0.0)
            location = tuple(np.argwhere(bad)[0])
            raise ValueError(f"Face {index} at {location} must be nonnegative finite; got {a[location]}.")
    # Diagnostic callers may borrow exact inputs; canonicalization copies a
    # negative-direction array only if accepted roundoff actually differs.
    result = [a.copy() for a in arrays] if canonicalize and copy_arrays else list(arrays)
    for axis, p, m in ((2, 0, 1), (1, 2, 3), (0, 4, 5)):
        here = [slice(None)] * 3
        there = [slice(None)] * 3
        here[axis], there[axis] = slice(None, -1), slice(1, None)
        here, there = tuple(here), tuple(there)
        left, right = arrays[p][here], arrays[m][there]
        eps = max(np.finfo(a.dtype).eps if a.dtype.kind == "f" else np.finfo(np.float64).eps
                  for a in (arrays[p], arrays[m]))
        connected = act[here] & act[there]
        invalid = (~connected & ((left != 0.0) | (right != 0.0)))
        # Physical builders store the same value in each orientation.
        # Exact pairs need only the inactive-endpoint check above.
        if np.array_equal(left, right) and not np.any(invalid):
            continue
        invalid |= np.abs(left - right) > 32.0 * eps * np.maximum(left, right)
        # A roundoff tolerance must never turn a positive connection into zero.
        invalid |= (left == 0.0) != (right == 0.0)
        if np.any(invalid):
            location = tuple(np.argwhere(invalid)[0])
            raise ValueError(f"Nonreciprocal or inactive internal face axis={axis} at {location}: "
                             f"positive={left[location]}, neighbour negative={right[location]}, "
                             f"difference={left[location] - right[location]}.")
        if canonicalize and (copy_arrays or np.any(left != right)):
            if not copy_arrays:
                result[m] = arrays[m].copy()
            result[m][there] = left
    return tuple(result)


def _stable_harmonic_mean(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Harmonic mean without products or sums of extreme conductivities.

    A connection exists for every pair of strictly positive values, regardless
    of units or absolute magnitude. Zero conductivity is impermeable.
    """
    small = np.minimum(left, right)
    large = np.maximum(left, right)
    ratio = np.zeros_like(small, dtype=np.float64)
    np.divide(small, large, out=ratio, where=large > 0.0)
    return small * (2.0 / (1.0 + ratio))


def _representable_face_conductance(*, values, connected, dtype, axis):
    """A positive physical connection must survive destination conversion."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        result = np.asarray(values, dtype=dtype)
    if np.any(~np.isfinite(result[connected])) or np.any(result[connected] <= 0.):
        raise ValueError(f"Unrepresentable positive {axis} face conductance in the selected precision")
    return result


def build_7point_face_conductance_from_k(
    kx_field: np.ndarray,
    ky_field: np.ndarray,
    kz_field: np.ndarray,
    active: np.ndarray,
    dx: float,
    dy: float | None = None,
    dz: float = 1.0,
    *,
    dtype=NP_FLOAT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build 3D 7-point face conductances from cell-centered K fields.

    Returns (tx_p, tx_m, ty_p, ty_m, tz_p, tz_m), each shape (nz, ny, nx),
    where e.g. tx_p[k,j,i] couples cell (k,j,i) to (k,j,i+1).
    """
    if not np.isfinite(float(dx)) or float(dx) <= 0.0:
        raise ValueError("dx must be finite and > 0.")
    dy_f = float(dx) if dy is None else float(dy)
    dz_f = float(dz)
    if not np.isfinite(dy_f) or not np.isfinite(dz_f) or dy_f <= 0.0 or dz_f <= 0.0:
        raise ValueError("dy and dz must be finite and > 0.")

    Kx = np.asarray(kx_field, dtype=np.float64)
    Ky = np.asarray(ky_field, dtype=np.float64)
    Kz = np.asarray(kz_field, dtype=np.float64)
    act = binary_mask(value=active, name="active") != 0

    if Kx.ndim != 3 or Ky.ndim != 3 or Kz.ndim != 3:
        raise ValueError("kx_field, ky_field, kz_field must all be 3D arrays (nz, ny, nx).")
    if Ky.shape != Kx.shape or Kz.shape != Kx.shape:
        raise ValueError("kx_field, ky_field, kz_field must have matching shapes.")
    if act.shape != Kx.shape:
        raise ValueError(f"active shape {act.shape} must match K shape {Kx.shape}.")
    if not np.all(np.isfinite(Kx)) or not np.all(np.isfinite(Ky)) or not np.all(np.isfinite(Kz)):
        raise ValueError("K fields must be finite.")
    if np.any(Kx < 0.0) or np.any(Ky < 0.0) or np.any(Kz < 0.0):
        raise ValueError("K fields must be >= 0.")

    nz, ny, nx = Kx.shape

    tx_p = np.zeros((nz, ny, nx), dtype=np.float64)
    tx_m = np.zeros((nz, ny, nx), dtype=np.float64)
    ty_p = np.zeros((nz, ny, nx), dtype=np.float64)
    ty_m = np.zeros((nz, ny, nx), dtype=np.float64)
    tz_p = np.zeros((nz, ny, nx), dtype=np.float64)
    tz_m = np.zeros((nz, ny, nx), dtype=np.float64)

    fac_x = dy_f * dz_f / float(dx)
    fac_y = float(dx) * dz_f / dy_f
    fac_z = float(dx) * dy_f / dz_f

    if nx > 1:
        KL = Kx[:, :, :-1]
        KR = Kx[:, :, 1:]
        conn = act[:, :, :-1] & act[:, :, 1:] & (KL > 0.0) & (KR > 0.0)
        cond = np.zeros_like(KL, dtype=np.float64)
        cond[conn] = _stable_harmonic_mean(left=KL[conn], right=KR[conn]) * fac_x
        cond = _representable_face_conductance(values=cond, connected=conn, dtype=dtype, axis="x")
        tx_p[:, :, :-1] = cond
        tx_m[:, :, 1:] = cond

    if ny > 1:
        KT = Ky[:, :-1, :]
        KB = Ky[:, 1:, :]
        conn = act[:, :-1, :] & act[:, 1:, :] & (KT > 0.0) & (KB > 0.0)
        cond = np.zeros_like(KT, dtype=np.float64)
        cond[conn] = _stable_harmonic_mean(left=KT[conn], right=KB[conn]) * fac_y
        cond = _representable_face_conductance(values=cond, connected=conn, dtype=dtype, axis="y")
        ty_p[:, :-1, :] = cond
        ty_m[:, 1:, :] = cond

    if nz > 1:
        KU = Kz[:-1, :, :]
        KD = Kz[1:, :, :]
        conn = act[:-1, :, :] & act[1:, :, :] & (KU > 0.0) & (KD > 0.0)
        cond = np.zeros_like(KU, dtype=np.float64)
        cond[conn] = _stable_harmonic_mean(left=KU[conn], right=KD[conn]) * fac_z
        cond = _representable_face_conductance(values=cond, connected=conn, dtype=dtype, axis="z")
        tz_p[:-1, :, :] = cond
        tz_m[1:, :, :] = cond

    return (
        tx_p.astype(dtype, copy=False),
        tx_m.astype(dtype, copy=False),
        ty_p.astype(dtype, copy=False),
        ty_m.astype(dtype, copy=False),
        tz_p.astype(dtype, copy=False),
        tz_m.astype(dtype, copy=False),
    )
