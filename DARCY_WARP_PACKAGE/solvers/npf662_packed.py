# SPDX-License-Identifier: AGPL-3.0-or-later
"""Free-cell Galerkin hierarchy for the native NPF Newton and derivative actions.

Only corrections live on the reduced grid. Physical state, CHD fluxes, boundary
packages, storage, observations and independent acceptance retain DIS indexing.
"""
from DARCY_WARP_PACKAGE._rust.dispatch import capture_launch as _replay_graph
from DARCY_WARP_PACKAGE._rust.dispatch import launch as _launch_kernel
from DARCY_WARP_PACKAGE._rust.dispatch import using_warp_cpu
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import warp as wp

from . import npf662_columns as columns
from .npf662_kernels import disconnected_dry_row
from .npf662_fgmres import scatter_vector, BLOCK_SIZE_3D, STRIPE, _Stripe, _Stripes
from DARCY_WARP_PACKAGE._rust import prepare as _prepare


# Warp 1.17 invokes Clang directly. Enable loop and straight-line
# vectorization for these FP64 kernels without fast math or reassociation.
# Preserve explicit host compiler settings and leave CUDA options alone.
if wp.config.cpu_compiler_flags is None:
    wp.set_module_options({"cpu_compiler_flags": "-march=native -vectorize-loops -vectorize-slp"})


I = wp.array(dtype=wp.int32)
F = wp.array(dtype=wp.float64)
Links = wp.array2d(dtype=wp.int32)
Weights = wp.array2d(dtype=wp.float64)
_RowLinks = wp.types.vector(length=6, dtype=wp.int32)
_RowWeights = columns.RowWeights
_RowSlopes = wp.types.vector(length=14, dtype=wp.float64)
_LineFactors = wp.types.vector(length=7, dtype=wp.float64)

# The sign bit marks a missing face. The other 31 bits are always
# a valid compact index, even when the off-diagonal slope is zero.
_ROW_MASK = wp.constant(0x7fffffff)
_MISSING = wp.constant(-2147483648)


@wp.kernel(enable_backward=False)
def _jacobian_links(rows: I, slots: I, left: Links, right: Links, adjacent: Links):
    """Map both ends of every physical face once per fixed grid and free mask."""
    row = wp.tid()
    i = rows[row]
    for a in range(3):
        if a < 2 or adjacent.shape[1] == 6:
            for side in range(2):
                j = right[i, a] if side == 0 else left[i, a]
                # Missing and fixed neighbours read the row itself. Only
                # fixed heads retain the derivative with respect to this row.
                neighbour = row ^ _MISSING
                if j >= 0:
                    neighbour = wp.where(slots[j] >= 0, slots[j], row)
                adjacent[row, 2*a+side] = neighbour


@wp.kernel(enable_backward=False)
def _pack_jacobian(rows: I, left: Links, dl: Weights, dr: Weights,
                   c: Weights, c0: Weights, mode: I, tangent: F, scale: F,
                   adjacent: Links, slopes: Weights, rhs: F, impossible: F, span: int):
    """Gather the exact signed face slopes once per Newton linear solve."""
    start = wp.tid()*span
    kind = mode[0]
    zero = wp.float64(0.)
    for p in range(start, start+span):
        row = wp.max(p, 0)
        i = wp.max(rows[row], 0)
        diagonal = wp.float64(0.)
        off = wp.float64(0.)
        for a in range(3):
            if a < 2 or adjacent.shape[1] == 6:
                for side in range(2):
                    k = 2*a + side
                    link = adjacent[row, k]
                    # Give every lane a valid face address. Select zero for
                    # missing faces, and only the centre term at fixed heads.
                    face = i if side == 0 else wp.max(left[i, a], 0)
                    l = dl[face, a]
                    r = dr[face, a]
                    if kind == 0:
                        l = c[face, a]
                        r = -l
                    elif kind == 2:
                        l = c0[face, a]
                        r = -l
                    centre = wp.where(link >= 0, l if side == 0 else -r, zero)
                    other = wp.where((link & _ROW_MASK) != row, r if side == 0 else -l, zero)
                    slopes[row, 2*k] = centre
                    slopes[row, 2*k+1] = other
                    diagonal += centre
                    off += wp.abs(other)
        # Keep the signed face order and final tangent of impossible_linear_rows.
        # The action uses the same divisor without a rounded reciprocal.
        local = tangent[i]
        slopes[row, 2*adjacent.shape[1]] = local
        slopes[row, 2*adjacent.shape[1]+1] = scale[i]
        if rhs[i] != zero and wp.abs(diagonal + local) + off == zero:
            wp.atomic_add(impossible, 0, wp.float64(1.))


@wp.func
def _packed_value(x: F, row: int, adjacent: Links, slopes: Weights):
    # Direction-major storage coalesces reads across CUDA lanes.
    centre = x[row]
    value = wp.float64(0.)
    # Match jacobian_action's FP64 face order, without forming a summed diagonal.
    for k in range(6):
        if k < 4 or adjacent.shape[1] == 6:
            value += slopes[row, 2*k]*centre
            value += slopes[row, 2*k+1]*x[adjacent[row, k] & _ROW_MASK]
    tail = 2*adjacent.shape[1]
    return (value + slopes[row, tail]*centre)/slopes[row, tail+1]


@wp.kernel(enable_backward=False)
def _packed_action(x: F, out: F, adjacent: Links, slopes: Weights,
                   mode: I, counter: wp.array(dtype=wp.int64)):
    row = wp.tid()
    out[row] = _packed_value(x, row, adjacent, slopes)
    if row == 0 and mode[0] == 1:
        wp.atomic_add(counter, 0, wp.int64(1))


@wp.kernel(enable_backward=False)
def confined_check_rows(rhs: F, free: I, left: Links, right: Links, c0: Weights, tangent: F, count: F):
    """Check the original zero-row condition before every confined direction."""
    i = wp.tid()
    if free[i] == 0 or rhs[i] == wp.float64(0.):
        return
    diagonal = wp.float64(0.)
    for a in range(3):
        j = right[i, a]
        if j >= 0:
            c = c0[i, a]
            # A nonzero off-diagonal proves the row is nonzero regardless
            # of cancellation in the diagonal. CHDs contribute only there.
            if free[j] != 0 and c != wp.float64(0.):
                return
            diagonal += c
        k = left[i, a]
        if k >= 0:
            c = c0[k, a]
            if free[k] != 0 and c != wp.float64(0.):
                return
            diagonal += c
    if diagonal + tangent[i] == wp.float64(0.):
        wp.atomic_add(count, 0, wp.float64(1.))


@wp.kernel(enable_backward=False)
def confined_action(x: F, out: F, rows: I, slots: I, free: I, left: Links, right: Links,
                    dl: Weights, dr: Weights, tangent: F, scale: F, mode: I, counter: wp.array(dtype=wp.int64)):
    """Verify against both signed physical derivatives independently of the Arnoldi product."""
    row = wp.tid()
    i = rows[row]
    centre = x[row]
    value = wp.float64(0.)
    for a in range(3):
        j = right[i, a]
        if j >= 0:
            value += dl[i, a]*centre
            if free[j] != 0:
                value += dr[i, a]*x[slots[j]]
        k = left[i, a]
        if k >= 0:
            value -= dr[k, a]*centre
            if free[k] != 0:
                value -= dl[k, a]*x[slots[k]]
    out[row] = (value + tangent[i]*centre)/scale[i]
    if row == 0 and mode[0] == 1:
        wp.atomic_add(counter, 0, wp.int64(1))


@wp.kernel(enable_backward=False)
def _confined_product(x: F, out: F, rows: I, slots: I, left: Links, right: Links,
                      c0: Weights, tangent: F, scale: F, mode: I, counter: wp.array(dtype=wp.int64),
                      v: F, partials: F):
    """Direct invariant faces with the original FP64 CHD and summation order."""
    row = wp.tid()
    product = wp.float64(0.)
    if row < out.shape[0]:
        i = rows[row]
        centre = x[row]
        value = wp.float64(0.)
        for a in range(3):
            j = right[i, a]
            if j >= 0:
                c = c0[i, a]
                value += c*centre
                other = slots[j]
                if other >= 0:
                    value -= c*x[other]
            k = left[i, a]
            if k >= 0:
                c = c0[k, a]
                value += c*centre
                other = slots[k]
                if other >= 0:
                    value -= c*x[other]
        result = (value + tangent[i]*centre)/scale[i]
        out[row] = result
        product = result*v[row]
    wp.tile_store(partials, wp.tile_sum(wp.tile(product)), offset=row//BLOCK_SIZE_3D)
    if row == 0 and mode[0] == 1:
        wp.atomic_add(counter, 0, wp.int64(1))


@wp.kernel(enable_backward=False)
def _packed_product(x: F, out: F, adjacent: Links, slopes: Weights,
                    mode: I, counter: wp.array(dtype=wp.int64), v: F, partials: F):
    row = wp.tid()
    product = wp.float64(0.)
    if row < out.shape[0]:
        value = _packed_value(x, row, adjacent, slopes)
        out[row] = value
        product = value*v[row]
    wp.tile_store(partials, wp.tile_sum(wp.tile(product)), offset=row//BLOCK_SIZE_3D)
    if row == 0 and mode[0] == 1:
        wp.atomic_add(counter, 0, wp.int64(1))


@wp.kernel(enable_backward=False)
def _row_action(x: F, out: F, adjacent: wp.array(dtype=_RowLinks),
                slopes: wp.array(dtype=_RowSlopes), mode: I, counter: wp.array(dtype=wp.int64)):
    # In row-major memory the entire stencil is contiguous. Use one address
    # per vector instead of carrying two runtime strides for every face.
    # Keep indices nonnegative to elide Warp negative-index handling.
    for p in range(out.shape[0]):
        row = wp.max(p, 0)
        links = adjacent[row]
        factors = slopes[row]
        centre = x[row]
        value = wp.float64(0.)
        for k in range(6):
            value += factors[2*k]*centre
            value += factors[2*k+1]*x[links[k] & _ROW_MASK]
        out[row] = (value + factors[12]*centre)/factors[13]
    if mode[0] == 1:
        wp.atomic_add(counter, 0, wp.int64(1))


@wp.kernel(enable_backward=False)
def _fine(rows: I, slots: I, left: Links, right: Links, c: Weights, restraint: F, stencil: I,
          adj: Links, weights: Weights, anchor: F, diag: F, inv: F, invalid: I,
          newton: bool, dl: Weights, dr: Weights, span: int,
          head: F, bottom: F, types: I, source: F, residual: F):
    """Retain CHD terms and both ends of long vertical links on the diagonal.

    Pass-through edges can join equal colours. Drop only their off-diagonal
    part from the smoother. The physical forward and transpose actions retain
    the full long edge and use FGMRES on such grids.
    """
    start = wp.tid()*span
    for p in range(start, start+span):
        i = rows[p]
        t = stencil[p] if stencil.shape[0] else p
        value = restraint[i]
        if newton:
            # Same donor correction as add_newton_diagonal, on free rows only.
            extra = wp.float64(0.)
            for axis in range(3):
                extra += dl[i, axis] - c[i, axis]
                other = left[i, axis]
                if other >= 0:
                    extra -= dr[other, axis] + c[other, axis]
            value += wp.max(extra, wp.float64(0.))
        axes = weights.shape[1] // 2
        for a in range(axes):
            j = right[i, a]
            outgoing = wp.float64(0.)
            if j >= 0:
                if slots[j] == adj[t, a]:
                    outgoing = c[i, a]
                else:
                    value += c[i, a]
            k = left[i, a]
            incoming = wp.float64(0.)
            if k >= 0:
                if slots[k] == adj[t, a + axes]:
                    incoming = c[k, a]
                else:
                    value += c[k, a]
            weights[t, a] = outgoing
            weights[t, a + axes] = incoming
        anchor[p] = value
        # Finish the diagonal after summing all restraint terms, in the
        # original axis order. Every slot above is written on every refresh.
        for a in range(axes):
            value += weights[t, a] + weights[t, a + axes]
        # A certified dry null row needs no correction. Give the inverse
        # alone a unit diagonal, as in the native solver. Keeping the other
        # rows on their current faces avoids a whole-grid saturated retry.
        if newton and value == wp.float64(0.) and disconnected_dry_row(
                i, head, bottom, types, source, residual, restraint, left, dl, dr):
            value = wp.float64(1.)
            anchor[p] = value
        diag[t] = value
        if value <= wp.float64(0.) or not wp.isfinite(value):
            wp.atomic_add(invalid, 0, 1)
        else:
            inv[t] = wp.float64(1.) / value


@wp.kernel(enable_backward=False)
def _aggregate(parent: I, stencil: I, adj: Links, weights: Weights, anchor: F,
               coarse_weights: Weights, coarse_anchor: F, horizontal_scale: wp.float64, span: int):
    """Sum the anchor and each crossing face once. Only horizontal spacing can change."""
    start = wp.tid()*span
    for i in range(start, start+span):
        p = parent[i]
        t = stencil[i] if stencil.shape[0] else i
        wp.atomic_add(coarse_anchor, p, anchor[i])
        for a in range(weights.shape[1] // 2):
            q = parent[adj[t, a]]
            if p != q:
                value = weights[t, a]
                if a < 2:
                    value *= horizontal_scale
                wp.atomic_add(coarse_weights, p, a, value)


@wp.kernel(enable_backward=False)
def _finish_coefficients(adj: Links, weights: Weights, anchor: F, diag: F, inv: F, invalid: I, span: int):
    start = wp.tid()*span
    for i in range(start, start+span):
        axes = weights.shape[1] // 2
        value = anchor[i]
        for a in range(axes):
            j = adj[i, a + axes]
            incoming = wp.float64(0.)
            if j != i:
                incoming = weights[j, a]
            weights[i, a + axes] = incoming
            value += weights[i, a] + incoming
        diag[i] = value
        if value <= wp.float64(0.) or not wp.isfinite(value):
            wp.atomic_add(invalid, 0, 1)
        else:
            inv[i] = wp.float64(1.) / value


@wp.func
def _neighbours(i: int, x: F, adj: Links, w: Weights):
    value = (w[i, 0]*x[adj[i, 0]] + w[i, 1]*x[adj[i, 1]]
             + w[i, 2]*x[adj[i, 2]] + w[i, 3]*x[adj[i, 3]])
    if w.shape[1] == 6:
        value += w[i, 4]*x[adj[i, 4]] + w[i, 5]*x[adj[i, 5]]
    return value


@wp.kernel(enable_backward=False)
def _start(x: F, inv: F, b: F, ids: I, ordered: bool):
    i = ids[wp.tid()]
    t = wp.tid() if ordered else i
    x[i] = b[t]*inv[t]


@wp.kernel(enable_backward=False)
def _relax(x: F, adj: Links, w: Weights, inv: F, b: F, ids: I, offset: int):
    i = ids[wp.tid()]
    t = wp.tid() + offset if offset >= 0 else i
    x[i] = (b[t] + _neighbours(t, x, adj, w))*inv[t]


@wp.kernel(enable_backward=False)
def _restrict(x: F, adj: Links, w: Weights, diag: F, b: F, ids: I, parent: I, out: F, ordered: bool):
    # The most recently relaxed colour has zero residual in exact arithmetic.
    i = ids[wp.tid()]
    t = wp.tid() if ordered else i
    wp.atomic_add(out, parent[i], b[t] + _neighbours(t, x, adj, w) - diag[t]*x[i])


@wp.func
def _horizontal(i: int, x: F, adj: Links, w: Weights):
    return (w[i, 0]*x[adj[i, 0]] + w[i, 1]*x[adj[i, 1]]
            + w[i, 3]*x[adj[i, 3]] + w[i, 4]*x[adj[i, 4]])


@wp.kernel(enable_backward=False)
def _restrict_lines(x: F, adj: Links, w: Weights, children: Links, out: F):
    # Red lines were solved with zero black neighbours. Their residual after
    # the black sweep is just the newly introduced horizontal coupling.
    # Each coarse row owns its sum, including empty and partial aggregates.
    p = wp.tid()
    value = wp.float64(0.)
    for slot in range(2):
        i = children[slot, p]
        if i >= 0:
            value += _horizontal(i, x, adj, w)
    out[p] = value


@wp.kernel(enable_backward=False)
def _prolong(x: F, parent: I, correction: F, gain: wp.float64, red: I, span: int):
    # The reverse sweep replaces every black value before it is needed.
    start = wp.tid()*span
    for k in range(start, wp.min(start+span, red.shape[0])):
        i = red[k]
        x[i] += gain*correction[parent[i]]


@wp.kernel(enable_backward=False)
def _unscale(vector: F, rows: I, diagonal: F, b: F, out: F, clear: bool, stencil: I):
    i = wp.tid()
    t = stencil[i] if stencil.shape[0] else i
    b[t] = vector[i]*diagonal[rows[i]]
    # Clear self links before reading a fresh Krylov vector. The column
    # cache owns its scratch and writes out only after the final sweep.
    if clear:
        out[i] = wp.float64(0.)


@wp.kernel(enable_backward=False)
def _normalize_point(src: F, norm: F, index: int, vector: F, rows: I, diagonal: F, b: F, out: F,
                     stencil: I, red: int, inv: F, compact_scale: bool):
    """Initialize the first point sweep from zero while forming the RHS."""
    i = wp.tid()
    value = wp.float64(0.)
    if norm[index] > wp.float64(0.):
        value = src[i] * (wp.float64(1.) / norm[index])
    vector[i] = value
    j = i if compact_scale else rows[i]
    rhs = value * diagonal[j]
    t = stencil[i]
    b[t] = rhs
    out[i] = rhs * inv[t] if t < red else wp.float64(0.)


@wp.kernel(enable_backward=False)
def _normalize_rhs(src: F, norm: F, index: int, vector: F, rows: I, diagonal: F, b: F, out: F,
                   span: int, clear: bool, compact_scale: bool):
    # Materialize the Arnoldi vector and the fine-grid RHS together. Do
    # the reciprocal and both products in the same order as the two passes.
    positive = norm[index] > wp.float64(0.)
    inverse = wp.float64(0.)
    if positive:
        inverse = wp.float64(1.) / norm[index]
    start = wp.tid()*span
    for i in range(start, wp.min(start+span, rows.shape[0])):
        value = wp.float64(0.)
        if positive:
            value = src[i] * inverse
        vector[i] = value
        if compact_scale:
            b[i] = value * diagonal[i]
        else:
            b[i] = value * diagonal[rows[i]]
        if clear:
            out[i] = wp.float64(0.)


@wp.kernel(enable_backward=False)
def _normalize_stripes(work: _Stripes, norm: F, index: int, vector: _Stripes,
                       diagonal: F, b: F, out: F, clear: bool):
    # Only the Arnoldi basis and work vector are striped. The V-cycle and
    # correction basis keep their original compact row order.
    positive = norm[index] > wp.float64(0.)
    inverse = wp.float64(0.)
    if positive:
        inverse = wp.float64(1.) / norm[index]
    start = wp.tid()*BLOCK_SIZE_3D
    first = start*STRIPE
    if first + STRIPE*BLOCK_SIZE_3D <= b.shape[0]:
        for i in range(start, start + BLOCK_SIZE_3D):
            value = _Stripe()
            if positive:
                value = work[i]*inverse
            vector[i] = value
            for lane in range(STRIPE):
                row = first + i - start + lane*BLOCK_SIZE_3D
                b[row] = value[lane]*diagonal[row]
                if clear:
                    out[row] = wp.float64(0.)
    else:
        for i in range(start, work.shape[0]):
            value = _Stripe()
            if positive:
                value = work[i]*inverse
            for lane in range(STRIPE):
                row = i*STRIPE + lane
                if row < b.shape[0]:
                    b[row] = value[lane]*diagonal[row]
                    if clear:
                        out[row] = wp.float64(0.)
                else:
                    # Do not carry nonfinite padding across a failed restart.
                    value[lane] = wp.float64(0.)
            vector[i] = value


@wp.kernel(enable_backward=False)
def _factor_lines(starts: I, ids: I, w: Weights, diag: F, inv: F, below: F, invalid: I):
    # One thread owns a free segment. Factors change with the conductances,
    # whereas its start and ordered row IDs survive numerical refreshes.
    segment = wp.tid()
    prior = wp.float64(0.)
    for k in range(starts[segment], starts[segment + 1]):
        i = ids[k]
        pivot = diag[i] - w[i, 5]*prior
        if pivot <= wp.float64(0.) or not wp.isfinite(pivot):
            wp.atomic_add(invalid, 0, 1)
            break
        inv[i] = wp.float64(1.)/pivot
        prior = w[i, 2]*inv[i]
        below[i] = prior


@wp.kernel(enable_backward=False)
def _solve_lines(starts: I, ids: I, adj: Links, w: Weights, inv: F, below: F,
                 b: F, x: F, zero: int):
    # Red/black Gauss-Seidel across columns, Thomas within a segment.
    # Keep the original FP64 operation order in both sweeps.
    segment = wp.tid()
    first = starts[segment]
    end = starts[segment + 1]
    prior = wp.float64(0.)
    for k in range(first, end):
        i = ids[k]
        rhs = b[i] + w[i, 5]*prior
        if zero == 0:
            rhs += _horizontal(i, x, adj, w)
        prior = rhs*inv[i]
        x[i] = prior
    for k in range(end - 2, first - 1, -1):
        i = ids[k]
        prior = x[i] + below[i]*prior
        x[i] = prior


@wp.kernel(enable_backward=False)
def _pack_factors(ids: I, w: wp.array(dtype=_RowWeights), inv: F, below: F,
                  factors: wp.array(dtype=_LineFactors), invalid: I):
    # The four horizontal couplings and three Thomas coefficients are
    # consumed together, in vertical segment order, throughout FGMRES.
    if invalid[0] != 0:
        # An incomplete factorization is rejected before applying the cycle.
        return
    for k in range(ids.shape[0]):
        i = ids[k]
        c = w[i]
        factors[k] = _LineFactors(c[0], c[1], c[3], c[4], c[5], inv[i], below[i])


@wp.func
def _line_horizontal(x: F, a: wp.vec4i, c: _LineFactors):
    return c[0]*x[a[0]] + c[1]*x[a[1]] + c[2]*x[a[2]] + c[3]*x[a[3]]


@wp.kernel(enable_backward=False)
def _restrict_short(x: F, adj: wp.array(dtype=wp.vec4i), factors: wp.array(dtype=_LineFactors),
                    children: Links, out: F):
    # Reuse the short red stencils. The two child slots retain the original
    # order within each coarse aggregate.
    for p in range(out.shape[0]):
        value = wp.float64(0.)
        for slot in range(2):
            i = children[slot, p]
            if i >= 0:
                value += _line_horizontal(x, adj[i], factors[i])
        out[p] = value


@wp.kernel(enable_backward=False)
def _short_lines(starts: I, ids: I, adj: wp.array(dtype=wp.vec4i),
                 factors: wp.array(dtype=_LineFactors), b: F, x: F, zero: int):
    # One lane owns one segment of length 1..3. The intermediates stay
    # local until back substitution, including segments split by a CHD.
    for segment in range(starts.shape[0]-1):
        k = starts[segment]
        end = starts[segment+1]
        i = ids[k]
        top = factors[k]
        u = b[i] + top[4]*wp.float64(0.)
        if zero == 0:
            u += _line_horizontal(x, adj[k], top)
        u *= top[5]
        if k+1 < end:
            j = ids[k+1]
            middle = factors[k+1]
            v = b[j] + middle[4]*u
            if zero == 0:
                v += _line_horizontal(x, adj[k+1], middle)
            v *= middle[5]
            if k+2 < end:
                m = ids[k+2]
                bottom = factors[k+2]
                t = b[m] + bottom[4]*v
                if zero == 0:
                    t += _line_horizontal(x, adj[k+2], bottom)
                t *= bottom[5]
                x[m] = t
                v += middle[6]*t
            x[j] = v
            u += top[6]*v
        x[i] = u


@wp.kernel(enable_backward=False)
def _sweep_rows(ids: I, adj: wp.array(dtype=_RowLinks), w: wp.array(dtype=_RowWeights),
                inv: F, below: F, b: F, x: F, zero: int):
    # The serial Warp CPU executor can traverse a whole colour in two loops.
    # At a segment boundary the incoming and backward factors are exactly
    # zero. Each restarts the recurrence without chasing vertical links.
    prior = wp.float64(0.)
    for k in range(ids.shape[0]):
        i = ids[k]
        c = w[i]
        rhs = b[i] + c[5]*prior
        if zero == 0:
            a = adj[i]
            rhs += (c[0]*x[a[0]] + c[1]*x[a[1]] + c[3]*x[a[3]] + c[4]*x[a[4]])
        prior = rhs*inv[i]
        x[i] = prior
    prior = wp.float64(0.)
    for k in range(ids.shape[0]-1, -1, -1):
        i = ids[k]
        prior = x[i] + below[i]*prior
        x[i] = prior


@dataclass
class Level:
    shape: tuple
    adj: wp.array
    red: wp.array
    black: wp.array
    weights: wp.array
    anchor: wp.array
    diag: wp.array
    inv: wp.array
    x: wp.array | None
    b: wp.array
    stencil: wp.array
    parent: wp.array | None = None
    red_children: wp.array | None = None
    red_starts: wp.array | None = None
    black_starts: wp.array | None = None
    below: wp.array | None = None
    row_views: tuple | None = None
    column_x: wp.array | None = None
    red_links: wp.array | None = None
    black_links: wp.array | None = None
    red_factors: wp.array | None = None
    black_factors: wp.array | None = None

    @property
    def n(self):
        return self.b.size


def _indices(values, device):
    return wp.array(np.ascontiguousarray(values, dtype=np.int32), dtype=wp.int32, device=device)


@wp.kernel(enable_backward=False)
def _point_links(rows: I, slots: I, red: I, black: I, nx: int, ny: int, nz: int, stencil: I,
                 adj: Links):
    # One thread owns a sweep row. Neighbour IDs remain in compact DIS
    # order. Missing neighbours point to self, never another thread's write.
    t = wp.tid()
    p = red[t] if t < red.shape[0] else black[t-red.shape[0]]
    stencil[p] = t
    cell = rows[p]
    axes = adj.shape[1] // 2
    stride = int(1)
    for axis in range(axes):
        length = nx
        if axis == 1:
            length = ny
        elif axis == 2:
            length = nz
        coordinate = (cell // stride) % length
        positive = int(-1)
        negative = int(-1)
        if coordinate + 1 < length:
            positive = slots[cell + stride]
        if coordinate > 0:
            negative = slots[cell - stride]
        adj[t, axis] = positive if positive >= 0 else p
        adj[t, axis+axes] = negative if negative >= 0 else p
        stride *= length


def _point_level(shape, rows, slots, device, colours):
    """Build the direction-major fine point stencil directly in its final order."""
    nz, ny, nx = shape
    width = 4 if nz == 1 else 6
    n = rows.size
    red, black = (_indices(ids, device) for ids in colours)
    stencil = wp.empty(n, dtype=wp.int32, device=device)
    adj = wp.empty((width, n), dtype=wp.int32, device=device).transpose()
    weights = wp.empty((width, n), dtype=wp.float64, device=device).transpose()
    _launch_kernel(_point_links, dim=n, device=device, record_tape=False,
                   inputs=[rows, slots, red, black, nx, ny, nz, stencil, adj])
    # Assembly writes the anchor first. The V-cycle then reuses it for
    # the RHS and writes the correction directly to the current Z column.
    b = wp.empty(n, dtype=wp.float64, device=device)
    return Level(shape, adj, red, black, weights, b, wp.empty_like(b), wp.empty_like(b), None, b, stencil)


def _level(shape, rows, slots, device, direction_major, lines=False, *, prepared=None,
           short_lines=False, three_layers=False, external_output=False):
    """Row-major, four or six neighbours. A missing face points at its own row.

    A common zero index would read another thread's update during relaxation,
    even with zero weight. Self links also never cross an aggregate boundary.
    """
    axes = 2 if shape[0] == 1 else 3
    n = rows.size
    if prepared is not None and not lines:
        adjacency, red, black, _, _ = prepared
        adj = adjacency.reshape(n, 2 * axes)
    else:
        local = np.arange(n, dtype=np.int32)
        adj = np.broadcast_to(local[:, None], (n, 2*axes)).copy()
        coords = np.unravel_index(rows, shape)
        stride = 1
        for a in range(axes):
            inside = coords[2-a] + 1 < shape[2-a]
            i = local[inside]
            j = slots[rows[inside] + stride]
            valid = j >= 0
            adj[i[valid], a] = j[valid]
            adj[j[valid], axes+a] = i[valid]
            stride *= shape[2-a]
        # A vertical block has one colour throughout the column.
        even = ((coords[1] + coords[2] + (0 if lines else coords[0])) & 1) == 0
        red, black = np.flatnonzero(even), np.flatnonzero(~even)
    if lines:
        # The input rows are in DIS order. Stable horizontal sorting groups
        # each colour by column, leaving rows within a column top to bottom.
        # The existing self links split it at CHDs, holes and long links.
        def segments(ids):
            ordered = ids[np.argsort(rows[ids] % (shape[1]*shape[2]), kind="stable")]
            top = np.flatnonzero(adj[ordered, 5] == ordered)
            return ordered, _indices(np.append(top, ordered.size), device)

        red, red_starts = segments(red)
        black, black_starts = segments(black)
    stencil = np.empty(0, dtype=np.int32)
    # The CUDA fine solve writes directly to the current Z column.
    # Coarse corrections and native PCG still need persistent x storage.
    b = wp.empty(n, dtype=wp.float64, device=device)
    x = None if external_output else wp.zeros_like(b)
    if direction_major:
        # Retain [cell, direction] semantics, with adjacent lanes reading
        # adjacent cells for each direction. Warp views carry their strides.
        indices = _indices(adj.T, device).transpose()
        weights = wp.zeros(adj.T.shape, dtype=wp.float64, device=device).transpose()
    else:
        indices = _indices(adj, device)
        weights = wp.zeros(adj.shape, dtype=wp.float64, device=device)
    # The last consumer of each anchor is the next coarser assembly.
    # Every V-cycle replaces the whole RHS before a sweep can read it.
    # CPU keeps distinct arrays for diagnostics and native PCG.
    anchor = b if wp.get_device(device).is_cuda else wp.empty_like(b)
    level = Level(shape, indices, _indices(red, device),
                 _indices(black, device), weights,
                 anchor, wp.empty_like(b), wp.empty_like(b), x, b, _indices(stencil, device))
    if lines:
        level.red_starts, level.black_starts = red_starts, black_starts
        level.below = wp.empty_like(b)
        if not direction_major and wp.get_device(device).is_cpu and using_warp_cpu():
            level.row_views = (level.adj.view(_RowLinks), level.weights.view(_RowWeights))
            if short_lines and three_layers:
                level.column_x = wp.zeros(n//3, device=device, dtype=wp.vec3d)
                level.red_links, level.red_factors = columns.buffers(adj, red, black, device)
                level.black_links, level.black_factors = columns.buffers(adj, black, red, device)
            elif short_lines and shape[0] <= 3:
                def buffers(order):
                    links = np.ascontiguousarray(adj[order][:, [0, 1, 3, 4]])
                    return (wp.array(links, device=device, dtype=wp.vec4i),
                            wp.empty(order.size, device=device, dtype=_LineFactors))
                level.red_links, level.red_factors = buffers(red)
                level.black_links, level.black_factors = buffers(black)
    return level


class PackedHierarchy:
    """Symmetric red/black V-cycle. Reuse topology across changes of coefficients."""

    compact_input = True
    packed = True
    device_seconds = 0.

    def __init__(self, w, controls, *, direction_major=None, short_lines=False):
        started = perf_counter()
        self.device = w.device
        self.controls = controls
        if direction_major is None:
            direction_major = wp.get_device(w.device).is_cuda
        self.direction_major = direction_major
        # Warp CPU generates a function call and thread-index computation
        # for every lane. A single loop amortizes both across the array.
        # CUDA and the development executor retain independent lanes.
        self.serial_warp = wp.get_device(w.device).is_cpu and using_warp_cpu()
        self.cache_arnoldi = False
        self.action_links = self.action_slopes = self.action_views = None
        self.closed = False
        self.levels = []
        self.value_refresh_count = self.applications = self.cycles = 0
        self.graph_replays = 0
        # Piecewise-constant aggregation under-corrects long wavelengths.
        # A fixed positive gain preserves symmetry and positivity of the
        # coarse term S P (gain B_c) P^T S^T, with S the post-smoother.
        self.lines = controls.coefficient_state == "current" and w.shape[0] > 1
        self.transient_lines = False
        self.coarse_gain = 1.5 if self.lines else 1.7
        self.factor_graph = None
        self.capture_factors = (controls.use_cuda_graph and
                                (not wp.get_device(w.device).is_cpu or using_warp_cpu()))
        self.invalid = wp.zeros(1, dtype=wp.int32, device=w.device)
        shape = w.shape
        free = (w.active_snapshot != 0) & (w.fixed_snapshot == 0)
        rows = np.flatnonzero(free).astype(np.int32)
        # Equal free masks imply the same packed offset between every
        # pair of layers. Horizontal coarsening preserves this property.
        self.three_layers = False
        if self.lines and shape[0] == 3:
            planes = free.reshape(3, -1)
            self.three_layers = bool(np.all(planes == planes[0]))
        for depth in range(controls.levels):
            slots = np.full(np.prod(shape), -1, dtype=np.int32)
            slots[rows] = np.arange(rows.size, dtype=np.int32)
            if not depth:
                if getattr(w, "dis_rows", None) is None:
                    self.rows = _indices(rows, w.device)
                    self.slots = _indices(slots, w.device)
                else:
                    self.rows = _indices(w.dis_slots[rows], w.device)
                    self.slots = _indices(slots[w.dis_rows], w.device)
            more = (rows.size >= 128 and depth + 1 < controls.levels
                    and not (self.lines and shape[1:] == (1, 1)))
            prepared = None
            native = None if self.lines else _prepare.backend()
            if native is not None:
                prepared = native.warp_packed(shape, rows, slots, more)
            cuda_fine = not depth and wp.get_device(w.device).is_cuda
            coordinates = None
            # Preserve compact DIS order on planes. Reordering the plane
            # sweep perturbed late nonlinear corrections in DEM qualification.
            if cuda_fine and shape[0] > 1 and not self.lines and direction_major:
                if prepared is None:
                    coordinates = np.unravel_index(rows, shape)
                    z, y, x = coordinates
                    even = ((z + y + x) & 1) == 0
                    colours = np.flatnonzero(even), np.flatnonzero(~even)
                else:
                    colours = prepared[1:3]
                level = _point_level(shape, self.rows, self.slots, w.device, colours)
            else:
                level = _level(shape, rows, slots, w.device, direction_major, lines=self.lines, prepared=prepared,
                               short_lines=short_lines, three_layers=self.three_layers, external_output=cuda_fine)
            self.levels.append(level)
            if not more:
                break
            factors = (1 if self.lines else 2, 2, 2)
            coarse = tuple((n + f - 1)//f for n, f in zip(shape, factors, strict=True))
            if prepared is not None:
                rows, parent = prepared[3:]
            else:
                if coordinates is None:
                    coordinates = np.unravel_index(rows, shape)
                labels = np.ravel_multi_index(tuple(axis//f for axis, f in zip(coordinates, factors, strict=True)), coarse)
                if cuda_fine and np.prod(coarse) <= rows.size:
                    # A bounded occupancy table gives the same sorted labels
                    # and inverse as unique, without a fine-grid argsort.
                    ids = np.zeros(np.prod(coarse), dtype=np.int32)
                    ids[labels] = 1
                    rows = np.flatnonzero(ids).astype(np.int32)
                    ids[rows] = np.arange(rows.size, dtype=np.int32)
                    parent = ids[labels]
                else:
                    rows, parent = np.unique(labels, return_inverse=True)
                    rows = rows.astype(np.int32)
                if self.lines:
                    # A 2x2 horizontal aggregate has at most two red children,
                    # at its (0,0) and (1,1) corners. Build once with the topology.
                    _, y, x = coordinates
                    n = rows.size//3 if level.column_x is not None else rows.size
                    children = np.full((2, n), -1, dtype=np.int32)
                    if level.red_factors is None:
                        red = np.flatnonzero(((y + x) & 1) == 0)
                        children[y[red] & 1, parent[red]] = red
                    else:
                        # CPU-only segment table, indexed in sweep order.
                        red = level.red.numpy()
                        if level.column_x is not None:
                            red = red[::3]
                        children[y[red] & 1, parent[red]] = np.arange(red.size)
                    level.red_children = _indices(children, w.device)
            shape = coarse
            level.parent = _indices(parent, w.device)
        self.refresh(w)
        self.construction_seconds = perf_counter() - started
        self.cg = None

    def prepare_arnoldi(self, w, *, impossible=None):
        """Refresh exact forward slopes even when the approximate inverse is reused."""
        if self.action_links is None:
            def table(width, dtype):
                if self.direction_major:
                    return wp.empty((width, self.rows.size), dtype=dtype, device=self.device).transpose()
                return wp.empty((self.rows.size, width), dtype=dtype, device=self.device)
            # Keep fixed-width CPU vector views. A single-layer CUDA
            # product has four links and eight slopes, then tangent and scale.
            width = 4 if self.direction_major and w.shape[0] == 1 else 6
            self.action_links = table(width, wp.int32)
            self.action_slopes = table(2*width + 2, wp.float64)
            # Build from the full face map. The smoother deliberately drops
            # some vertical pass-through connections from its adjacency.
            _launch_kernel(_jacobian_links, dim=self.rows.size, device=self.device, record_tape=False,
                           inputs=[self.rows, self.slots, w.left, w.right, self.action_links])
            if not self.direction_major and self.serial_warp:
                self.action_views = (self.action_links.view(_RowLinks), self.action_slopes.view(_RowSlopes))
        if impossible is None:
            impossible = wp.zeros(1, dtype=wp.float64, device=self.device)
        _launch_kernel(_pack_jacobian, dim=1 if self.serial_warp else self.rows.size,
                       device=self.device, record_tape=False,
                       inputs=[self.rows, w.left, w.dl, w.dr, w.c, w.c0,
                               w.mode, w.linear_operator_tangent, w.scale, self.action_links, self.action_slopes,
                               w.rhs, impossible, self.rows.size if self.serial_warp else 1])

    def arnoldi_action(self, w, x, out):
        tables = self.action_views or (self.action_links, self.action_slopes)
        _launch_kernel(_row_action if self.action_views else _packed_action,
                       dim=1 if self.action_views else self.rows.size, device=self.device, record_tape=False,
                       inputs=[x, out, *tables, w.mode, w.jv_counter])

    def arnoldi_product(self, w, x, out, v, partials):
        """Fuse the cached CUDA action with the first Arnoldi product."""
        if self.action_links is None:
            _launch_kernel(_confined_product, dim=partials.size*BLOCK_SIZE_3D, block_dim=BLOCK_SIZE_3D,
                           device=self.device, record_tape=False,
                           inputs=[x, out, self.rows, self.slots, w.left, w.right, w.c0,
                                   w.linear_operator_tangent, w.scale, w.mode, w.jv_counter, v, partials])
            return
        _launch_kernel(_packed_product, dim=partials.size*BLOCK_SIZE_3D, block_dim=BLOCK_SIZE_3D,
                       device=self.device, record_tape=False,
                       inputs=[x, out, self.action_links, self.action_slopes, w.mode, w.jv_counter, v, partials])

    def _enqueue_factors(self):
        # Only hierarchy-owned buffers are bound here. Current faces and
        # boundary tangents can be replaced between solves without recapture.
        for depth, level in enumerate(self.levels):
            if depth:
                level.weights.zero_()
                level.anchor.zero_()
                child = self.levels[depth-1]
                _launch_kernel(_aggregate, dim=1 if self.serial_warp else child.n, device=self.device,
                               inputs=[child.parent, child.stencil, child.adj, child.weights, child.anchor,
                                       level.weights, level.anchor, .5 if self.transient_lines else 1.,
                                       child.n if self.serial_warp else 1])
                _launch_kernel(_finish_coefficients, dim=1 if self.serial_warp else level.n, device=self.device,
                               inputs=[level.adj, level.weights, level.anchor, level.diag,
                                       level.inv, self.invalid, level.n if self.serial_warp else 1])
            if level.column_x is not None:
                for links, factors in ((level.red_links, level.red_factors), (level.black_links, level.black_factors)):
                    if links.size:
                        _launch_kernel(columns.factor_columns, dim=1, device=self.device,
                                       inputs=[links, level.row_views[1], level.diag, level.inv, level.below,
                                               factors, self.invalid, level.column_x.size])
            elif self.lines:
                for starts, ids in ((level.red_starts, level.red), (level.black_starts, level.black)):
                    if ids.size:
                        _launch_kernel(_factor_lines, dim=starts.size-1, device=self.device,
                                  inputs=[starts, ids, level.weights, level.diag,
                                          level.inv, level.below, self.invalid])
                        if level.red_factors is not None:
                            factors = level.red_factors if ids is level.red else level.black_factors
                            _launch_kernel(_pack_factors, dim=1, device=self.device,
                                           inputs=[ids, level.row_views[1], level.inv, level.below, factors, self.invalid])

    def refresh(self, w, restraint=None, *, coefficients=None, newton=False):
        """Recompute numerical factors from the current faces and local tangents."""
        # In a layered transient solve a 2x2 aggregate doubles the nominal
        # horizontal spacing. Halve those face sums at each level, retaining
        # the full vertical couplings and storage/boundary anchors. The
        # resulting coarse solve needs no extra gain. The fine J is unchanged.
        transient_lines = self.lines and getattr(w, "transient", False)
        if transient_lines != self.transient_lines:
            self.transient_lines = transient_lines
            self.coarse_gain = 1. if transient_lines else 1.5
            # Both captures bind these scalars by value. Retain the topology.
            self.factor_graph = None
            if getattr(w, "flexible", None) is not None:
                w.flexible.invalidate_graphs()
        self.invalid.zero_()
        if restraint is None:
            restraint = w.previous_operator_tangent
        self.restraint = restraint
        if coefficients is None:
            coefficients = w.c0
        fine = self.levels[0]
        _launch_kernel(_fine, dim=1 if self.serial_warp else fine.n, device=self.device,
                       inputs=[self.rows, self.slots, w.left, w.right, coefficients, restraint, fine.stencil,
                               fine.adj, fine.weights, fine.anchor, fine.diag, fine.inv, self.invalid,
                               newton, w.dl if newton else coefficients, w.dr if newton else coefficients,
                               fine.n if self.serial_warp else 1,
                               w.head if newton else restraint, w.bottom if newton else restraint,
                               w.types if newton else self.rows, w.source if newton else restraint,
                               w.residual if newton else restraint])
        if self.capture_factors and self.value_refresh_count and self.factor_graph is None:
            try:
                with wp.ScopedCapture(device=self.device) as capture:
                    self._enqueue_factors()
                self.factor_graph = capture.graph
            except RuntimeError:
                self.capture_factors = False
        if self.factor_graph is None:
            self._enqueue_factors()
        else:
            _replay_graph(self.factor_graph)
        self.invalid_count = int(self.invalid.numpy()[0])
        self.value_refresh_count += 1

    def refresh_current_operator(self, *, workspace, mode):
        """Keep the exact routed Jacobian in FGMRES and its local terms here."""
        w = workspace
        self.refresh(w, w.linear_operator_tangent, coefficients=w.c0 if mode == 2 else w.c,
                     newton=mode == 1 and not w.confined)
        if self.invalid_count:
            # An isolated dry row can have a zero current diagonal. Keep
            # the physical action, using saturated faces for this inverse.
            # Retain the current boundary and correction diagonal when
            # replacing dry faces. A separate drain-only component may have
            # activated since the seed, leaving its old tangent zero.
            self.refresh(w, w.linear_operator_tangent)
            if self.invalid_count:
                self.refresh(w)
            if self.invalid_count:
                raise ArithmeticError("Invalid packed multigrid diagonal")

    def _smooth(self, level, ids, x, *, zero=False):
        if not ids.size:
            return
        if self.lines:
            if level.red_factors is not None and (level.row_views is not None or level.column_x is not None):
                red = ids is level.red
                links = level.red_links if red else level.black_links
                factors = level.red_factors if red else level.black_factors
                if level.column_x is not None:
                    isolated = not level.red.size or not level.black.size
                    _launch_kernel(columns.sweep_columns, dim=1, device=self.device, record_tape=False,
                                   inputs=[links, factors, level.b, x, int(zero or isolated)])
                else:
                    starts = level.red_starts if red else level.black_starts
                    _launch_kernel(_short_lines, dim=1, device=self.device, record_tape=False,
                                   inputs=[starts, ids, links, factors, level.b, x, int(zero)])
            elif self.direction_major and self.three_layers:
                _launch_kernel(columns.solve_planes, dim=ids.size//3, device=self.device, record_tape=False,
                               inputs=[ids, level.adj, level.weights, level.inv, level.below,
                                       level.b, x, level.n//3, int(zero)])
            elif level.row_views is not None:
                _launch_kernel(_sweep_rows, dim=1, device=self.device, record_tape=False,
                               inputs=[ids, *level.row_views, level.inv, level.below, level.b, x, int(zero)])
            else:
                starts = level.red_starts if ids is level.red else level.black_starts
                _launch_kernel(_solve_lines, dim=starts.size-1, device=self.device, record_tape=False,
                          inputs=[starts, ids, level.adj, level.weights, level.inv,
                                  level.below, level.b, x, int(zero)])
        else:
            offset = -1
            if level.stencil.size:
                offset = 0 if ids is level.red else level.red.size
            _launch_kernel(_relax, dim=ids.size, device=self.device, record_tape=False,
                      inputs=[x, level.adj, level.weights, level.inv, level.b, ids, offset])

    def _cycle(self, depth, out=None, *, started=False):
        level = self.levels[depth]
        if out is None and level.x is None:
            # Standalone diagnostic cycles have no caller-supplied output.
            level.x = wp.zeros_like(level.b)
        x = level.x if out is None else out
        if level.column_x is not None:
            x = level.column_x
        if self.lines:
            self._smooth(level, level.red, x, zero=True)
        elif level.red.size and not started:
            _launch_kernel(_start, dim=level.red.size, device=self.device, record_tape=False,
                      inputs=[x, level.inv, level.b, level.red, bool(level.stencil.size)])
        self._smooth(level, level.black, x)
        if level.parent is not None:
            coarse = self.levels[depth+1]
            if level.red_factors is not None:
                restrict = columns.restrict_columns if level.column_x is not None else _restrict_short
                _launch_kernel(restrict, dim=1, device=self.device, record_tape=False,
                               inputs=[x, level.red_links, level.red_factors, level.red_children, coarse.b])
            elif self.lines:
                _launch_kernel(_restrict_lines, dim=coarse.n, device=self.device, record_tape=False,
                               inputs=[x, level.adj, level.weights, level.red_children, coarse.b])
            else:
                coarse.b.zero_()
                if level.red.size:
                    _launch_kernel(_restrict, dim=level.red.size, device=self.device, record_tape=False,
                                   inputs=[x, level.adj, level.weights, level.diag, level.b,
                                           level.red, level.parent, coarse.b, bool(level.stencil.size)])
            self._cycle(depth+1)
            if level.column_x is not None:
                _launch_kernel(columns.prolong_columns, dim=1, device=self.device, record_tape=False,
                               inputs=[x, level.parent, coarse.column_x, self.coarse_gain, level.red_links])
            elif level.red.size:
                _launch_kernel(_prolong, dim=1 if self.serial_warp else level.red.size, device=self.device, record_tape=False,
                               inputs=[x, level.parent, coarse.x, self.coarse_gain, level.red,
                                       level.red.size if self.serial_warp else 1])
            self._smooth(level, level.black, x)
        else:
            # Palindromic R,B,...,B,R also on the coarsest level.
            for _ in range(6):
                self._smooth(level, level.red, x)
                self._smooth(level, level.black, x)
        self._smooth(level, level.red, x)
        if depth == 0 and level.column_x is not None:
            _launch_kernel(columns.export_columns, dim=1, device=self.device, record_tape=False,
                           inputs=[x, level.x if out is None else out])

    def enqueue_stripes(self, work, norm, index, vector, out, diagonal):
        level = self.levels[0]
        width = BLOCK_SIZE_3D*STRIPE
        _launch_kernel(_normalize_stripes, dim=(level.n+width-1)//width, device=self.device, record_tape=False,
                       inputs=[work, norm, index, vector, diagonal, level.b, out,
                               level.column_x is None])
        self._cycle(0, out=out)

    def enqueue_normalized(self, *, src, norm, index, vector, out, diagonal):
        # On the cached CUDA path the last direction-major column is already
        # the compact current scale. Uncached paths gather the full diagonal.
        level = self.levels[0]
        compact = diagonal is None
        scale = self.action_slopes.transpose()[self.action_slopes.shape[1]-1] if compact else diagonal
        if level.stencil.size:
            _launch_kernel(_normalize_point, dim=level.n, device=self.device, record_tape=False,
                           inputs=[src, norm, index, vector, self.rows, scale, level.b, out,
                                   level.stencil, level.red.size, level.inv, compact])
            self._cycle(0, out=out, started=True)
            return
        _launch_kernel(_normalize_rhs, dim=1 if self.serial_warp else level.n, device=self.device, record_tape=False,
                       inputs=[src, norm, index, vector, self.rows, scale, level.b, out,
                               level.n if self.serial_warp else 1, level.column_x is None, compact])
        self._cycle(0, out=out)

    def enqueue_apply(self, *, vector, out, diagonal, free, rows, slots):
        level = self.levels[0]
        _launch_kernel(_unscale, dim=level.n, device=self.device, record_tape=False,
                  inputs=[vector, self.rows, diagonal, level.b, out, level.column_x is None, level.stencil])
        # As in the Rust V-cycle, the fine solve owns this Krylov column.
        self._cycle(0, out=out)

    def apply(self, **kwargs):
        self.enqueue_apply(**kwargs)
        self.record_applications(count=1)

    def record_applications(self, *, count):
        self.applications += count
        self.cycles += count * len(self.levels)

    def collect_timing(self):
        # FGMRES owns the complete restart graph and its timing.
        pass

    def allocated_bytes(self):
        buffers = [self.rows, self.slots, self.invalid,
                   self.action_links, self.action_slopes]
        for level in self.levels:
            buffers.extend(value for key, value in vars(level).items()
                           if key != "anchor" or value is not level.b)
        # A transposed view's capacity can be its first-axis span only.
        return sum(x.size*wp.types.type_size_in_bytes(x.dtype)
                   for x in buffers if isinstance(x, wp.array))

    def close(self):
        self.levels.clear()
        self.action_links = self.action_slopes = self.action_views = None
        self.rows = self.slots = self.invalid = self.cg = self.restraint = self.factor_graph = None
        self.closed = True


@wp.kernel(enable_backward=False)
def _direction(p: F, z: F, beta: wp.float64):
    i = wp.tid()
    p[i] = z[i] + beta*p[i]


@wp.kernel(enable_backward=False)
def _product(p: F, adj: Links, weights: Weights, diag: F, out: F):
    i = wp.tid()
    out[i] = diag[i]*p[i] - _neighbours(i, p, adj, weights)


@wp.kernel(enable_backward=False)
def _advance(x: F, p: F, r: F, ap: F, inverse_scale: F, alpha: wp.float64, scaled: F):
    i = wp.tid()
    x[i] += alpha*p[i]
    r[i] -= alpha*ap[i]
    scaled[i] = r[i]*inverse_scale[i]


@wp.kernel(enable_backward=False)
def _residual(rhs: F, rows: I, scale: F, action: F, r: F, scaled: F, inverse_scale: F):
    i = wp.tid()
    j = rows[i]
    value = rhs[j] - action[i]
    scaled[i] = value
    r[i] = value*scale[j]
    inverse_scale[i] = wp.float64(1.)/scale[j]


class PackedCG:
    """CPU PCG on A, never on nonsymmetric D^-1 A.

    Reuse the V-cycle's b and x as residual and preconditioned residual.
    Check the caller's *scaled* tolerance against the native Jacobian action
    at each estimated stop. Restart from that residual on recurrence drift.
    """

    def __init__(self, mg):
        self.mg = mg
        fine = mg.levels[0]
        self.x, self.p, self.ap, self.scaled, self.inverse_scale = (
            wp.empty_like(fine.b) for _ in range(5))
        self.scalar = wp.empty(1, dtype=wp.float64, device=mg.device)
        self.host_scalar = self.scalar.numpy()  # persistent CPU view, no transfer

    def dot(self, x, y):
        wp.utils.array_inner(x, y, out=self.scalar)
        return float(self.host_scalar[0])

    def solve(self, krylov, max_iterations, absolute_tolerance, progress_callback=None):
        mg, owner = self.mg, krylov.owner
        level = mg.levels[0]
        r, z = level.b, level.x
        n = level.n
        device = mg.device
        self.x.zero_()
        self.ap.zero_()
        self.p.zero_()
        used = blocks = 0
        history = []
        initial = None
        reason = "budget"
        pc_seconds = 0.
        while True:
            if used or reason == "nonpositive_curvature":
                owner.compact_matvec(vector=self.x, out=self.ap, rows=mg.rows, slots=mg.slots)
            _launch_kernel(_residual, dim=n, device=device, inputs=[owner.rhs, mg.rows, owner.scale,
                      self.ap, r, self.scaled, self.inverse_scale])
            error = np.sqrt(self.dot(self.scaled, self.scaled))
            history.append(dict(iterations=used, true_residual=error))
            if initial is None:
                initial = error
            if progress_callback is not None:
                progress_callback("Packed PCG true residual", iterations=used, residual=error,
                                  target=absolute_tolerance)
            if (not np.isfinite(error) or error <= absolute_tolerance or used >= max_iterations
                    or reason == "nonpositive_curvature"):
                break
            blocks += 1
            previous = None
            while used < max_iterations:
                start = perf_counter()
                mg._cycle(0)
                pc_seconds += perf_counter() - start
                mg.record_applications(count=1)
                rho = self.dot(r, z)
                if not np.isfinite(rho) or rho <= 0.:
                    reason = "nonpositive_curvature"
                    break
                beta = 0. if previous is None else rho/previous
                _launch_kernel(_direction, dim=n, device=device, inputs=[self.p, z, beta])
                _launch_kernel(_product, dim=n, device=device,
                          inputs=[self.p, level.adj, level.weights, level.diag, self.ap])
                curvature = self.dot(self.p, self.ap)
                if not np.isfinite(curvature) or curvature <= 0.:
                    reason = "nonpositive_curvature"
                    break
                _launch_kernel(_advance, dim=n, device=device, inputs=[self.x, self.p, r, self.ap,
                          self.inverse_scale, rho/curvature, self.scaled])
                used += 1
                previous = rho
                estimate = self.dot(self.scaled, self.scaled)
                if not np.isfinite(estimate) or estimate <= absolute_tolerance**2:
                    break
        owner.delta.zero_()
        _launch_kernel(scatter_vector, dim=n, device=device, inputs=[self.x, owner.delta, mg.rows])
        krylov.preconditioner_seconds = pc_seconds
        krylov._finish(used=used, beta=error, absolute_tolerance=absolute_tolerance,
                       blocks=blocks, reason=reason, history=history, initial_residual=initial,
                       mg_device_seconds=0., device_restart=False)
        krylov.last_info.update(method="PCG", compact_krylov=True, device_arnoldi=False)
        return used, error, absolute_tolerance


def _packed_saving(w, controls):
    """Bytes available for optional caches after reserving packed working storage."""
    # Estimate one parent per free cell and six face slots until
    # the hierarchy reaches a single layer. Each row stores five FP64
    # vectors, colour and parent indices, and one index/weight per face.
    nz, ny, nx = w.shape
    lines = w.has_head_dependent_boundary and nz > 1
    # Only multilayer CUDA point sweeps need the inverse stencil map.
    hierarchy_bytes = 4*w.free_count if not w.cpu and nz > 1 and not lines else 0
    for depth in range(controls.levels if controls is not None else 9):
        rows = min(w.free_count, nz*ny*nx)
        hierarchy_bytes += rows * (120 if nz > 1 else 96)
        if lines:
            hierarchy_bytes += 12*rows + 8  # segment offsets, two sentinels and backward factors
            if depth:  # two red child slots per coarse row
                hierarchy_bytes += 8*rows
        if rows < 128 or (lines and nx == 1 and ny == 1):
            break
        if not lines:
            nz = (nz+1)//2
        ny, nx = (ny+1)//2, (nx+1)//2
    # Count the flexible Arnoldi basis even when PCG might be available.
    # Both the multigrid and Krylov workspaces can own a row/slot map.
    basis = 8*(2*w.restart+4)
    compact_bytes = 8*w.n + (8+basis)*w.free_count + hierarchy_bytes
    if w.cpu:
        # Reserve up to three extra FP64 lanes per V column and for w and r.
        compact_bytes += 8*((-w.free_count) % 4)*(w.restart+3)
    dense_bytes = w.n*(200 + basis)
    return dense_bytes - compact_bytes


def can_pack_plane(model, case, reference, layout, preconditioner, controls):
    """Compact the physical grid only for importer-owned steady CUDA planes."""
    from types import SimpleNamespace
    if (layout != "packed" or not getattr(model, "_single_cuda_output", False)
            or not wp.get_device(model.device).is_cuda or case.active.shape[0] != 1
            or getattr(model, "_paired_ghb", False) or hasattr(reference, "previous")
            or case.sfr_packages or getattr(case, "uzf_packages", ()) or getattr(case, "lak_packages", ())
            or case.evt_entries is not None or case.reducing_wel_entries is not None
            or (case.drn_entries is None and case.drn_conductance is None)
            or not np.any(case.cell_types) or np.all(case.active)):
        return False
    grid = SimpleNamespace(free_count=np.count_nonzero((case.active != 0) & (case.fixed == 0)))
    return layout_reason(grid, layout, preconditioner, controls) is None


def layout_reason(w, layout, preconditioner, controls):
    """Return a documented reason for retaining the established solver."""
    if layout == "dense":
        return "dense selected"
    if preconditioner != "kcycle":
        return "explicit diagonal preconditioner"
    if not w.free_count:
        return "no free cells"
    if controls is not None:
        from .npf662_kcycle import NPF662KCycleControls
        if not isinstance(controls, NPF662KCycleControls):
            raise ValueError("npf_kcycle_controls must be NPF662KCycleControls")
        controls.validate()
        base = NPF662KCycleControls(levels=controls.levels, use_cuda_graph=controls.use_cuda_graph)
        # The packed hierarchy already supports the current Galerkin
        # operator with vertical lines. An explicit selection must use it
        # without switching to the separate dense hierarchy.
        packed_lines = replace(base, cycle_kind="v", coefficient_state="current")
        if controls != base and not (layout == "packed" and controls == packed_lines):
            return "explicit line, mixed precision or cycle tuning"
    if layout == "auto":
        if not w.cpu:
            return "automatic packed selection is CPU only"
        if _packed_saving(w, controls) <= 0:
            return "no estimated memory saving"
    # Nonlocal boundary terms and long vertical links stay in the
    # exact Jacobian. Only the multigrid inverse is approximate.
    return None


def prepare_hierarchy(w, controls, method):
    from .npf662_kcycle import NPF662KCycleControls

    if controls is None:
        controls = NPF662KCycleControls(levels=9)
    if w.has_head_dependent_boundary:
        controls = replace(controls, coefficient_state="current", cycle_kind="v")
    mg = w.multigrid
    reused = isinstance(mg, PackedHierarchy) and not mg.closed and mg.controls == controls
    if reused:
        mg.refresh(w)
    else:
        if mg is not None:
            w.flexible.invalidate_graphs()
            mg.close()
        # Reserve the exact action first (96 bytes on one CUDA layer,
        # 136 elsewhere). Short columns may cache four links and seven FP64
        # factors per row. Three-layer columns need 5 links, 19 FP64
        # coefficients and 3 corrections per column (196 < 3*72 bytes).
        # No coarse grid has more rows than the fine one.
        row_bytes = 96 if not w.cpu and w.shape[0] == 1 else 136
        spare = _packed_saving(w, controls) - row_bytes*w.free_count
        short_lines = w.cpu and spare > 72*w.free_count*controls.levels
        mg = w.multigrid = PackedHierarchy(w, controls, short_lines=short_lines)
        # Forward FGMRES needs the same physical faces for every smoother.
        # The cache is lazy, so PCG and adjoints still allocate nothing here.
        mg.cache_arnoldi = spare > 0
    w.device_arnoldi = True
    # CPU graph recording has a fixed cost. Amortize it only when the
    # hierarchy survives a forcing update. CUDA retains its first-solve graph.
    w.fgmres_graphs = controls.use_cuda_graph and (not w.cpu or reused)
    # FGMRES remains the CUDA method until a device PCG wins a hardware trial.
    # Only select PCG on the grounded symmetric physical equation.
    mg.use_cg = (method is None and w.cpu and w._component_layout_static and not w.has_vertical_links
                 and not w.has_head_dependent_boundary and w.linear_diagonal is None)
    return mg, reused
