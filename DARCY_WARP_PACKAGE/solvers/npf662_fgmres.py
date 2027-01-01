"""Persistent FP64 flexible GMRES on masked flat 3D NPF equations."""
from DARCY_WARP_PACKAGE._rust.dispatch import capture_launch as _replay_graph
from DARCY_WARP_PACKAGE._rust.dispatch import preload as _preload_kernels
from DARCY_WARP_PACKAGE._rust.dispatch import launch as _launch_kernel
from DARCY_WARP_PACKAGE._rust.dispatch import using_warp_cpu
from time import perf_counter
import os
import numpy as np
import warp as wp

from .face_kernels_3d_f64 import dot_partials_3d_f64_kernel, combine_partials_3d_f64_kernel, BLOCK_SIZE_3D
from .npf662_kernels import combine_scalar_tiled


# Warp 1.17 invokes Clang directly. Enable loop and straight-line
# vectorization for these FP64 kernels without fast math or reassociation.
# Preserve explicit host compiler settings and leave CUDA options alone.
if wp.config.cpu_compiler_flags is None:
    wp.set_module_options({"cpu_compiler_flags": "-march=native -vectorize-loops -vectorize-slp"})


_BUDGET = wp.constant(0)
_ESTIMATED = wp.constant(1)
_HAPPY = wp.constant(2)
_NONFINITE = wp.constant(3)
_BREAKDOWN = wp.constant(4)
_SINGULAR = wp.constant(5)
_STAGNATION = wp.constant(6)
_COLUMN_THRESHOLD = wp.constant(wp.float64(1.e-14))
_TINY = wp.constant(wp.float64(np.finfo(np.float64).tiny))
_REASONS = ('budget', 'estimated_target', 'happy_breakdown', 'nonfinite_arnoldi',
            'arnoldi_breakdown', 'singular_hessenberg', 'stagnation')


@wp.struct
class RestartState:
    """Device control and a packed report shared across conditional graph bodies."""

    reorth: wp.array(dtype=wp.int32)
    restart_pending: wp.array(dtype=wp.int32)
    column_pending: wp.array(dtype=wp.int32)
    report: wp.array(dtype=wp.float64)
    settings: wp.array(dtype=wp.float64)
    rotations: wp.array(dtype=wp.vec2d)
    hessenberg: wp.array2d(dtype=wp.float64)
    residual: wp.array(dtype=wp.float64)
    weights: wp.array(dtype=wp.float64)
    length: wp.array(dtype=wp.float64)
    columns: wp.array(dtype=wp.int32)


@wp.func
def checked_norm(square: wp.float64):
    result = wp.float64(wp.nan)
    if wp.isfinite(square) and square >= wp.float64(0.):
        result = wp.sqrt(square)
    return result


@wp.kernel
def start_flexible_solve(scalar: wp.array(dtype=wp.float64), state: RestartState):
    beta = checked_norm(scalar[0])
    state.report[0] = wp.float64(0.)  # Total Arnoldi columns attempted.
    state.report[1] = wp.float64(0.)  # Completed restart blocks.
    state.report[2] = wp.float64(_BUDGET)
    state.report[3] = beta  # Latest true residual.
    state.report[4] = beta  # Initial true residual.
    state.report[state.report.shape[0] - 1] = wp.float64(0.)  # Second MGS passes skipped.
    state.settings[4] = state.settings[0]  # Arnoldi estimate target for this solve.
    state.restart_pending[0] = int(wp.isfinite(beta) and beta > state.settings[0]
                                   and state.settings[1] > wp.float64(0.))


@wp.kernel
def start_restart(state: RestartState):
    state.columns[0] = 0
    state.report[2] = wp.float64(_BUDGET)
    state.column_pending[0] = 1
    state.residual[0] = state.report[3]


@wp.kernel
def normalize_vector(src: wp.array(dtype=wp.float64), dst: wp.array(dtype=wp.float64),
                     free: wp.array(dtype=wp.int32), norm: wp.array(dtype=wp.float64), index: int):
    i = wp.tid()
    dst[i] = wp.float64(0.)
    if (free.shape[0] == 0 or free[i] != 0) and norm[index] > wp.float64(0.):
        dst[i] = src[i] * (wp.float64(1.) / norm[index])


@wp.kernel(enable_backward=False)
def check_reorthogonalization(state: RestartState, values: wp.array(dtype=wp.float64),
                              square_norm: wp.array(dtype=wp.float64), column: int):
    """Use the first MGS pass to estimate how much of the input norm survived."""
    projected = wp.float64(0.)
    for i in range(column + 1):
        projected += values[i] * values[i]
    remaining = square_norm[0]
    # Pythagoras avoids an extra vector reduction. Repeat for a loss of two
    # bits or more in magnitude, for nonfinite data and on every restart.
    original = remaining + projected
    repeat = (state.report[1] > wp.float64(0.) or not wp.isfinite(original)
              or remaining <= wp.float64(.0625) * original)
    state.reorth[0] = int(repeat)
    if not repeat:
        last = state.report.shape[0] - 1
        state.report[last] = state.report[last] + wp.float64(1.)


@wp.kernel
def rotate_column(state: RestartState, values: wp.array(dtype=wp.float64),
                  square_norm: wp.array(dtype=wp.float64), column: int):
    length = checked_norm(square_norm[0])
    state.report[0] = state.report[0] + wp.float64(1.)
    state.length[0] = wp.float64(0.)
    finite = wp.isfinite(length)
    square = wp.float64(0.)
    for row in range(column + 1):
        value = values[row]
        state.hessenberg[row, column] = value
        finite = finite and wp.isfinite(value)
        square += value * value
    if not finite:
        state.report[2] = wp.float64(_NONFINITE)
        state.column_pending[0] = 0
        return
    state.hessenberg[column + 1, column] = length
    happy = length <= _COLUMN_THRESHOLD * wp.max(wp.sqrt(square), _TINY)
    for row in range(column):
        a = state.hessenberg[row, column]
        b = state.hessenberg[row + 1, column]
        cs = state.rotations[row][0]
        sn = state.rotations[row][1]
        state.hessenberg[row, column] = cs * a + sn * b
        state.hessenberg[row + 1, column] = -sn * a + cs * b
    a = state.hessenberg[column, column]
    larger = wp.max(wp.abs(a), length)
    denominator = larger
    if larger > wp.float64(0.):
        ratio = wp.min(wp.abs(a), length) / larger
        denominator = larger * wp.sqrt(wp.float64(1.) + ratio * ratio)
    if denominator == wp.float64(0.) or not wp.isfinite(denominator):
        state.report[2] = wp.float64(_BREAKDOWN)
        state.column_pending[0] = 0
        return
    cs = a / denominator
    sn = length / denominator
    state.rotations[column] = wp.vec2d(cs, sn)
    state.hessenberg[column, column] = denominator
    state.hessenberg[column + 1, column] = wp.float64(0.)
    state.residual[column + 1] = -sn * state.residual[column]
    state.residual[column] = state.residual[column] * cs
    state.columns[0] = column + 1
    if happy or wp.abs(state.residual[column + 1]) <= state.settings[4]:
        state.report[2] = wp.float64(_HAPPY if happy else _ESTIMATED)
        state.column_pending[0] = 0
    elif state.report[0] >= state.settings[1] or column + 1 == state.weights.shape[0]:
        state.column_pending[0] = 0
    else:
        state.length[0] = length


@wp.kernel
def back_substitute(state: RestartState):
    columns = state.columns[0]
    for offset in range(columns):
        row = columns - 1 - offset
        value = state.residual[row]
        for col in range(row + 1, columns):
            value -= state.hessenberg[row, col] * state.weights[col]
        diagonal = state.hessenberg[row, row]
        if diagonal == wp.float64(0.):
            state.report[2] = wp.float64(_SINGULAR)
            state.restart_pending[0] = 0
            return
        state.weights[row] = value / diagonal


@wp.kernel(enable_backward=False)
def ims_weights(state: RestartState):
    # R and the prefix of the rotated RHS are unchanged by the final
    # column. R * (y_k - y_{k-1}) has only one nonzero entry.
    # Keep Givens rotations intact until the restart has actually ended.
    k = state.columns[0]
    for offset in range(k):
        j = k - 1 - offset
        entry = wp.float64(0.)
        if j == k - 1:
            entry = state.residual[j]
        for col in range(j + 1, k):
            entry -= state.hessenberg[j, col] * state.weights[col]
        state.weights[j] = entry / state.hessenberg[j, j]
    state.report[state.report.shape[0] - 3] = wp.float64(0.)
    state.report[state.report.shape[0] - 2] = wp.float64(0.)


@wp.kernel(enable_backward=False)
def ims_increment(state: RestartState, basis: wp.array(ndim=2), mask: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if mask.shape[0] == 0 or mask[i] != 0:
        inc = wp.float64(0.)
        for col in range(state.columns[0]):
            inc += state.weights[col] * wp.float64(basis[col, i])
        if not wp.isfinite(inc):
            inc = wp.float64(wp.inf)
        wp.atomic_max(state.report, state.report.shape[0] - 3, wp.abs(inc))


@wp.kernel(enable_backward=False)
def ims_verify_column(state: RestartState, dv: wp.float64):
    # End this block to test the true residual as soon as the increment
    # qualifies. Any residual miss goes through the ordinary restart.
    if state.report[state.report.shape[0] - 3] <= dv:
        state.column_pending[0] = 0


@wp.kernel(enable_backward=False)
def ims_finish(state: RestartState, dv: wp.float64, rc: wp.float64, kind: int):
    length = state.report.shape[0]
    change = state.report[length - 3]
    residual = state.report[length - 2]
    if kind >= 2:
        residual = wp.sqrt(residual)
    if ((change <= dv and residual <= rc) or (kind == 2 and residual <= rc)
            or ((kind == 2 or kind == 3) and change <= dv)):
        state.restart_pending[0] = 0


@wp.kernel(enable_backward=False)
def ims_reduce(state: RestartState, residual: wp.array(dtype=wp.float64),
               scale: wp.array(dtype=wp.float64), index: wp.array(dtype=wp.int32),
               compact: bool, l2: bool):
    i = wp.tid()
    if compact or index.shape[0] == 0 or index[i] != 0:
        row = i
        if compact:
            row = index[i]
        value = residual[i] * scale[row]
        last = state.report.shape[0] - 1
        if not wp.isfinite(value):
            value = wp.float64(wp.inf)
        if l2:
            wp.atomic_add(state.report, last - 1, value * value)
        else:
            wp.atomic_max(state.report, last - 1, wp.abs(value))


@wp.kernel
def accumulate_correction(delta: wp.array(dtype=wp.float64), basis: wp.array(ndim=2),
                          free: wp.array(dtype=wp.int32), weights: wp.array(dtype=wp.float64),
                          columns: wp.array(dtype=wp.int32)):
    i = wp.tid()
    if free.shape[0] == 0 or free[i] != 0:
        value = delta[i]
        for col in range(columns[0]):
            value += weights[col] * wp.float64(basis[col, i])
        delta[i] = value


@wp.kernel
def gather_vector(grid: wp.array(dtype=wp.float64), packed: wp.array(dtype=wp.float64),
                  rows: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    packed[slot] = grid[rows[slot]]


@wp.kernel
def scatter_vector(packed: wp.array(dtype=wp.float64), grid: wp.array(dtype=wp.float64),
                   rows: wp.array(dtype=wp.int32)):
    slot = wp.tid()
    grid[rows[slot]] = packed[slot]


@wp.kernel
def finish_restart(scalar: wp.array(dtype=wp.float64), state: RestartState):
    beta = checked_norm(scalar[0])
    block = int(state.report[1])
    state.report[5 + 2 * block] = state.report[0]
    state.report[6 + 2 * block] = beta
    state.report[1] = wp.float64(block + 1)
    state.report[3] = beta
    reason = int(state.report[2])
    keep_going = (wp.isfinite(beta) and beta > state.settings[0] and reason != _NONFINITE
                  and reason != _BREAKDOWN and state.columns[0] > 0)
    # An optimistic estimate can otherwise end every block after one
    # vector. As on the host, only tighten the estimate, never the true test.
    if keep_going and reason == _ESTIMATED:
        state.settings[4] = state.settings[4] * wp.float64(0.5)
    window = int(state.settings[2])
    if keep_going and window > 0 and block + 1 >= window:
        previous = state.report[4]
        if block >= window:
            previous = state.report[6 + 2 * (block - window)]
        if beta >= previous * (wp.float64(1.) - state.settings[3]):
            state.report[2] = wp.float64(_STAGNATION)
            keep_going = False
    state.restart_pending[0] = int(keep_going and state.report[0] < state.settings[1])


class DiagonalFGMRESPreconditioner:
    """The existing frozen diagonal action, without another operator copy."""
    compact_input = False
    def __init__(self, *, workspace):
        self.owner = workspace
        self.applications = 0
        self.device_seconds = 0.

    def enqueue_apply(self, *, vector, out, diagonal, free):
        self.owner.precondition(x=vector, y=out, z=out, alpha=1., beta=0.)

    def record_applications(self, *, count):
        self.applications += count

    def apply(self, *, vector, out, diagonal, free):
        self.enqueue_apply(vector=vector, out=out, diagonal=diagonal, free=free)
        self.record_applications(count=1)

    def collect_timing(self):
        pass

    def close(self):
        self.owner = None


@wp.kernel
def masked_copy(src: wp.array(dtype=wp.float64), free: wp.array(dtype=wp.int32),
                dst: wp.array(dtype=wp.float64), scale: wp.float64):
    i = wp.tid()
    dst[i] = wp.float64(0.)
    if free.shape[0] == 0 or free[i] != 0:
        dst[i] = scale * src[i]


@wp.kernel
def masked_axpy(y: wp.array(dtype=wp.float64), x: wp.array(ndim=1),
                free: wp.array(dtype=wp.int32), alpha: wp.float64):
    i = wp.tid()
    if free.shape[0] == 0 or free[i] != 0:
        y[i] += alpha * wp.float64(x[i])
    else:
        y[i] = wp.float64(0.)


# Instantiate both correction formats before any CUDA graph capture.
for _dtype in (wp.float32, wp.float64):
    wp.overload(accumulate_correction, {"basis": wp.array2d(dtype=_dtype)})
    wp.overload(masked_axpy, {"x": wp.array(dtype=_dtype)})


@wp.kernel
def masked_axpy_device_scalar(y: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32), scalar: wp.array(dtype=wp.float64),
    column: wp.array(dtype=wp.float64), row: int):
    i = wp.tid()
    if free.shape[0] == 0 or free[i] != 0:
        y[i] -= scalar[0]*x[i]
    else:
        y[i] = wp.float64(0.)
    if i == 0:
        column[row] += scalar[0]


@wp.func
def _plane_slopes(i: int, axis: int, mode: int, dl: wp.array2d(dtype=wp.float64),
                  dr: wp.array2d(dtype=wp.float64), c: wp.array2d(dtype=wp.float64),
                  c0: wp.array2d(dtype=wp.float64)):
    if mode == 0:
        return wp.vec2d(c[i, axis], -c[i, axis])
    if mode == 2:
        return wp.vec2d(c0[i, axis], -c0[i, axis])
    return wp.vec2d(dl[i, axis], dr[i, axis])


@wp.kernel(enable_backward=False)
def _plane_product(grid: wp.array(dtype=wp.float32), saved: wp.array(dtype=wp.float32),
                   out: wp.array(dtype=wp.float64), v: wp.array(dtype=wp.float64),
                   partials: wp.array(dtype=wp.float64), free: wp.array(dtype=wp.int32),
                   left: wp.array2d(dtype=wp.int32), right: wp.array2d(dtype=wp.int32),
                   dl: wp.array2d(dtype=wp.float64), dr: wp.array2d(dtype=wp.float64),
                   c: wp.array2d(dtype=wp.float64), c0: wp.array2d(dtype=wp.float64),
                   scale: wp.array(dtype=wp.float64), mode: wp.array(dtype=wp.int32),
                   counter: wp.array(dtype=wp.int64), tangent: wp.array(dtype=wp.float64),
                   rows: wp.array(dtype=wp.int32), compact: bool):
    """Save Z and apply jacobian_action directly to a single-layer K-cycle result.

    Read neighbours in grid order, widening each before arithmetic. Use
    the original right/left accumulation order and first FP64 dot tree.
    """
    slot = wp.tid()
    product = wp.float64(0.)
    if slot < out.shape[0]:
        i = slot
        if compact:
            i = rows[slot]
        kind = mode[0]
        if slot == 0 and kind == 1:
            wp.atomic_add(counter, 0, wp.int64(1))
        saved[slot] = grid[i]
        centre = wp.float64(grid[i])
        value = centre
        if free[i] != 0:
            value = wp.float64(0.)
            for axis in range(2):
                j = right[i, axis]
                if j >= 0:
                    pair = _plane_slopes(i, axis, kind, dl, dr, c, c0)
                    value += pair[0] * centre
                    if free[j] != 0:
                        value += pair[1] * wp.float64(grid[j])
                j = left[i, axis]
                if j >= 0:
                    pair = _plane_slopes(j, axis, kind, dl, dr, c, c0)
                    value -= pair[1] * centre
                    if free[j] != 0:
                        value -= pair[0] * wp.float64(grid[j])
            value = (value + tangent[i] * centre) / scale[i]
            product = value * v[slot]
        out[slot] = value
    wp.tile_store(partials, wp.tile_sum(wp.tile(product)), offset=slot // BLOCK_SIZE_3D)


# One warp per block avoids two CTA barriers per projection. Compile it
# separately so the 32-lane launch does not rebuild the solver module.
@wp.kernel(enable_backward=False, module="unique")
def _project_tiles(w: wp.array(dtype=wp.float64), basis: wp.array(dtype=wp.float64),
                   following: wp.array(dtype=wp.float64), scalar: wp.array(dtype=wp.float64),
                   column: wp.array(dtype=wp.float64), row: int, norm: bool, accumulate: bool,
                   partials: wp.array(dtype=wp.float64)):
    """One compact row per CUDA lane. Padding participates with a zero product."""
    i = wp.tid()
    coefficient = scalar[0]
    product = wp.float64(0.)
    if i < w.shape[0]:
        value = w[i] - coefficient*basis[i]
        w[i] = value
        if norm:
            product = value*value
        else:
            product = value*following[i]
    wp.tile_store(partials, wp.tile_sum(wp.tile(product)), offset=i//32)
    if i == 0:
        if accumulate:
            column[row] += coefficient
        else:
            column[row] = coefficient


@wp.kernel(enable_backward=False)
def _combine_warps(partials: wp.array(dtype=wp.float64), scalar: wp.array(dtype=wp.float64), count: int):
    # Match Warp 1.17 tile_sum on a 256-thread tile. Its eight warp
    # results are added serially, then combine_scalar_tiled sums the
    # resulting blocks. Keep that order even for a padded final tile.
    lane = wp.tid()
    value = wp.float64(0.)
    for block in range(lane, count, 256):
        total = partials[8*block]
        for i in range(1, 8):
            total += partials[8*block+i]
        value += total
    wp.tile_store(scalar, wp.tile_sum(wp.tile(value)), offset=0)


@wp.kernel(enable_backward=False)
def project_and_dot(w: wp.array(dtype=wp.float64), basis: wp.array(dtype=wp.float64),
                    following: wp.array(dtype=wp.float64), free: wp.array(dtype=wp.int32),
                    scalar: wp.array(dtype=wp.float64), column: wp.array(dtype=wp.float64),
                    row: int, norm: bool, accumulate: bool,
                    partials: wp.array(dtype=wp.float64), span: int, lanes: int):
    """Apply one MGS projection and form partials for the next dot in the same pass."""
    thread = wp.tid()
    block = thread // lanes
    first = block * span
    coefficient = scalar[0]
    total = wp.float64(0.)
    for i in range(first + thread % lanes, wp.min(first + span, w.shape[0]), lanes):
        value = wp.float64(0.)
        if free.shape[0] == 0 or free[i] != 0:
            value = w[i] - coefficient * basis[i]
            if norm:
                total += value * value
            else:
                total += value * following[i]
        w[i] = value
    if lanes == 1:
        partials[block] = total
    else:
        wp.tile_store(partials, wp.tile_sum(wp.tile(total)), offset=block)
    if thread == 0:
        if accumulate:
            column[row] += coefficient
        else:
            column[row] = coefficient


# Four adjacent FP64 values share one address calculation. Keep the original
# reduction order, including the 256-row boundary between partial sums.
_Groups = wp.array(dtype=wp.vec4d)


@wp.func
def _ordered_dot(total: wp.float64, a: wp.vec4d, b: wp.vec4d):
    return total + a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]


@wp.kernel(enable_backward=False)
def _dot_groups(a: _Groups, b: _Groups, partials: wp.array(dtype=wp.float64)):
    block = wp.tid()
    first = block * (BLOCK_SIZE_3D // 4)
    total = wp.float64(0.)
    for i in range(first, wp.min(first + BLOCK_SIZE_3D // 4, a.shape[0])):
        total = _ordered_dot(total, a[i], b[i])
    partials[block] = total


@wp.kernel(enable_backward=False)
def _project_groups(w: _Groups, basis: _Groups, following: _Groups,
                    scalar: wp.array(dtype=wp.float64), column: wp.array(dtype=wp.float64),
                    row: int, norm: bool, accumulate: bool, partials: wp.array(dtype=wp.float64)):
    # Interleave independent blocks so the processor can overlap the
    # dependent FP64 additions. Both partials keep their original order.
    block = 2 * wp.tid()
    width = BLOCK_SIZE_3D // 4
    first = block * width
    coefficient = scalar[0]
    if first + 2*width <= w.shape[0]:
        a = wp.float64(0.)
        b = wp.float64(0.)
        for i in range(first, first + width):
            u = w[i] - coefficient * basis[i]
            v = w[i + width] - coefficient * basis[i + width]
            x = following[i]
            y = following[i + width]
            if norm:
                x = u
                y = v
            a = _ordered_dot(a, u, x)
            b = _ordered_dot(b, v, y)
            w[i] = u
            w[i + width] = v
        partials[block] = a
        partials[block + 1] = b
    else:
        for k in range(block, wp.min(block + 2, partials.shape[0])):
            total = wp.float64(0.)
            for i in range(k*width, wp.min((k+1)*width, w.shape[0])):
                value = w[i] - coefficient * basis[i]
                other = following[i]
                if norm:
                    other = value
                total = _ordered_dot(total, value, other)
                w[i] = value
            partials[k] = total
    if block == 0:
        if accumulate:
            column[row] += coefficient
        else:
            column[row] = coefficient


# Each SIMD lane accumulates a whole original 256-row block. Transposing
# complete groups of eight blocks makes these independent sums contiguous
# without reassociating any FP64 operations. The tail stays in compact order.
STRIPE = wp.constant(8)
_Stripe = wp.types.vector(length=STRIPE, dtype=wp.float64)
_Stripes = wp.array(dtype=_Stripe)


@wp.kernel(enable_backward=False)
def _start_stripes(r: wp.array(dtype=wp.float64), work: wp.array(dtype=wp.float64),
                   rows: wp.array(dtype=wp.int32), scale: wp.array(dtype=wp.float64),
                   compact: wp.array(dtype=wp.float64)):
    """Stage the initial residual and compact scale once per restart."""
    block = wp.tid()
    start = block*BLOCK_SIZE_3D
    group = (block // STRIPE)*STRIPE*BLOCK_SIZE_3D
    for i in range(start, wp.min(start + BLOCK_SIZE_3D, rows.shape[0])):
        j = i
        if group + STRIPE*BLOCK_SIZE_3D <= rows.shape[0]:
            j = group + (i-start)*STRIPE + block % STRIPE
        work[j] = r[i]
        compact[i] = scale[rows[i]]


@wp.func
def _products(x: _Stripe, y: _Stripe):
    return _Stripe(x[0]*y[0], x[1]*y[1], x[2]*y[2], x[3]*y[3],
                   x[4]*y[4], x[5]*y[5], x[6]*y[6], x[7]*y[7])


@wp.kernel(enable_backward=False)
def _dot_stripes(compact: wp.array(dtype=wp.float64), w: _Stripes, basis: _Stripes,
                 partials: wp.array(dtype=wp.float64), pack: bool):
    # The first dot consumes the compact Jacobian result and transposes it
    # into w. A conditional second pass must use the already projected w.
    block = wp.tid()*STRIPE
    start = wp.tid()*BLOCK_SIZE_3D
    first = block*BLOCK_SIZE_3D
    if first + STRIPE*BLOCK_SIZE_3D <= compact.shape[0]:
        sums = _Stripe()
        for i in range(start, start + BLOCK_SIZE_3D):
            value = w[i]
            if pack:
                for lane in range(STRIPE):
                    value[lane] = compact[first + (i-start) + lane*BLOCK_SIZE_3D]
                w[i] = value
            sums += _products(value, basis[i])
        for lane in range(STRIPE):
            partials[block + lane] = sums[lane]
    else:
        width = BLOCK_SIZE_3D // STRIPE
        for k in range(block, partials.shape[0]):
            total = wp.float64(0.)
            for i in range(k*width, wp.min((k+1)*width, w.shape[0])):
                value = w[i]
                if pack:
                    value = _Stripe()
                    for lane in range(STRIPE):
                        if i*STRIPE + lane < compact.shape[0]:
                            value[lane] = compact[i*STRIPE + lane]
                    w[i] = value
                other = basis[i]
                for lane in range(STRIPE):
                    total += value[lane]*other[lane]
            partials[k] = total


@wp.kernel(enable_backward=False)
def _project_stripes(w: _Stripes, basis: _Stripes, following: _Stripes,
                     scalar: wp.array(dtype=wp.float64), column: wp.array(dtype=wp.float64),
                     row: int, norm: bool, accumulate: bool, partials: wp.array(dtype=wp.float64), size: int):
    block = wp.tid()*STRIPE
    start = wp.tid()*BLOCK_SIZE_3D
    coefficient = scalar[0]
    if (block + STRIPE)*BLOCK_SIZE_3D <= size:
        sums = _Stripe()
        for i in range(start, start + BLOCK_SIZE_3D):
            value = w[i] - coefficient*basis[i]
            other = following[i]
            if norm:
                other = value
            sums += _products(value, other)
            w[i] = value
        for lane in range(STRIPE):
            partials[block + lane] = sums[lane]
    else:
        width = BLOCK_SIZE_3D // STRIPE
        for k in range(block, partials.shape[0]):
            total = wp.float64(0.)
            for i in range(k*width, wp.min((k+1)*width, w.shape[0])):
                value = w[i] - coefficient*basis[i]
                other = following[i]
                if norm:
                    other = value
                for lane in range(STRIPE):
                    total += value[lane]*other[lane]
                w[i] = value
            partials[k] = total
    if block == 0:
        if accumulate:
            column[row] += coefficient
        else:
            column[row] = coefficient


@wp.kernel(enable_backward=False)
def _normalize_groups(src: _Groups, dst: _Groups, norm: wp.array(dtype=wp.float64), index: int):
    i = wp.tid()
    value = wp.vec4d(wp.float64(0.))
    if norm[index] > wp.float64(0.):
        value = src[i] * (wp.float64(1.) / norm[index])
    dst[i] = value


@wp.kernel(enable_backward=False)
def _accumulate_groups(delta: _Groups, basis: wp.array2d(dtype=wp.vec4d),
                       weights: wp.array(dtype=wp.float64), columns: wp.array(dtype=wp.int32)):
    i = wp.tid()
    value = delta[i]
    for col in range(columns[0]):
        value += weights[col] * basis[col, i]
    delta[i] = value


@wp.kernel
def record_column_norm(scalar: wp.array(dtype=wp.float64),
    column: wp.array(dtype=wp.float64), row: int):
    value = wp.float64(wp.nan)
    if wp.isfinite(scalar[0]) and scalar[0] >= wp.float64(0.):
        value = wp.sqrt(scalar[0])
    column[row] = value


@wp.kernel(enable_backward=False)
def packed_residual_partials(rhs: wp.array(dtype=wp.float64), action: wp.array(dtype=wp.float64),
                             rows: wp.array(dtype=wp.int32), residual: wp.array(dtype=wp.float64),
                             partials: wp.array(dtype=wp.float64), initial: bool, span: int, lanes: int):
    """Gather the scaled RHS and form the true residual and its norm in one pass."""
    thread = wp.tid()
    block = thread // lanes
    start = block * span
    square = wp.float64(0.)
    for i in range(start + thread % lanes, wp.min(start + span, rows.shape[0]), lanes):
        value = rhs[rows[i]]
        if not initial:
            value -= action[i]
        residual[i] = value
        square += value * value
    if lanes == 1:
        partials[block] = square
    else:
        wp.tile_store(partials, wp.tile_sum(wp.tile(square)), offset=block)


@wp.kernel(enable_backward=False)
def masked_dot_blocks(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
                      free: wp.array(dtype=wp.int32), partials: wp.array(dtype=wp.float64), block_span: int):
    """Accumulate one ordered FP64 partial per CPU lane without per-cell atomics."""
    block = wp.tid()
    first = block * block_span
    total = wp.float64(0.)
    for i in range(first, wp.min(first + block_span, a.shape[0])):
        if free.shape[0] == 0 or free[i] != 0:
            total += a[i] * b[i]
    partials[block] = total


@wp.kernel
def masked_dot_tiles(a: wp.array(dtype=wp.float64), b: wp.array(dtype=wp.float64),
    free: wp.array(dtype=wp.int32), partials: wp.array(dtype=wp.float64), block_span: int):
    i=wp.tid()
    value=wp.float64(0.)
    if free.shape[0] == 0 or free[i] != 0:
        value=a[i]*b[i]
    wp.tile_store(partials,wp.tile_sum(wp.tile(value)),offset=i/block_span)


class RestartedFGMRES3D:
    def __init__(self, *, workspace, restart, iteration_capacity=0, packed_forward=False):
        self.owner = workspace
        self.device = workspace.device
        self.cpu = wp.get_device(ident=self.device).is_cpu
        self.restart = restart
        self.iteration_capacity = iteration_capacity
        self.ims = None
        # Forward and adjoint workspaces can share a V-cycle, never the
        # cached forward face action. The binding is fixed for graph replay.
        self.packed_forward = packed_forward
        self.shape = workspace.shape
        self.n = workspace.n
        self.compact = None
        self.retained = restart
        self.recomputed_columns = 0
        self._borrowed_corrections = None
        self._borrowed_face_columns = 0
        self.borrowed_row_bytes = self.borrowed_correction_bytes = 0
        self.rows = self.slots = self.grid_rhs = self.grid_solution = None
        self.scalar = wp.zeros(shape=1, dtype=wp.float64, device=self.device)
        self.eager_columns = wp.empty(shape=1, dtype=wp.int32, device=self.device)
        self.column_state = wp.zeros(shape=restart+2, dtype=wp.float64, device=self.device)
        self.active = workspace.free if getattr(workspace, "dis_rows", None) is not None else workspace.free.reshape(shape=self.shape)
        self.fixed = None
        self.closed = False
        self.readbacks = 0
        self.synchronization_seconds = 0.
        self.preconditioner_seconds = 0.
        self.arnoldi_graphs = {}
        self.arnoldi_action = None
        self.arnoldi_graph_failed = False
        self.restart_graphs = {}
        self.failed_restart_graphs = {}
        self.state = None
        self.host_report = None
        self.host_settings = None
        # Explicit qualification mode for boards requiring cooperative holds.
        # Normal production solves retain the single device-side while graph.
        self.supervised_restarts = not self.cpu and os.getenv("DARCY_CUDA_SUPERVISED_RESTARTS") == "1"
        self.host_pending = None

    def _set_layout(self, *, compact):
        if self.compact == compact:
            return
        self.arnoldi_graphs.clear()
        self.restart_graphs.clear()
        self.compact = compact
        self.vector_size = self.n
        self.mask = self.owner.free
        self.delta = self.owner.delta
        if compact:
            if self.rows is None:
                rows = np.flatnonzero(self.owner.active_snapshot & ~self.owner.fixed_snapshot).astype(np.int32)
                slots = np.full(self.n, -1, dtype=np.int32)
                slots[rows] = np.arange(rows.size, dtype=np.int32)
                self.rows = wp.array(rows, dtype=wp.int32, device=self.device)
                self.slots = wp.array(slots, dtype=wp.int32, device=self.device)
            self.vector_size = self.rows.size
            self.mask = wp.empty(shape=0, dtype=wp.int32, device=self.device)
            self.delta = wp.empty(shape=self.vector_size, dtype=wp.float64, device=self.device)
        else:
            self.grid_rhs = self.grid_solution = None
            if self.fixed is None and not self.cpu:
                self.fixed = wp.zeros(shape=self.shape, dtype=wp.int32, device=self.device)
        # The last Arnoldi remainder lives in w. Only the Hessenberg
        # matrix and rotated residual need a restart + 1 dimension.
        # Allocate the compact CPU vectors as aligned groups. The scalar
        # views expose exactly the physical rows to the operator. The same
        # storage also supports eight-lane CPU projections in cached graphs.
        # Up to seven padding entries start at zero and stay zero. Neither
        # the masked nor CUDA tile paths use padding.
        self.grouped = self.cpu and compact and self.vector_size > 0 and using_warp_cpu()
        self.V4 = self.r4 = self.w4 = None
        self.V8 = self.w8 = None
        self.stripe_count = 0
        if self.grouped:
            groups = (self.vector_size + 3) // 4
            if self.vector_size >= STRIPE * BLOCK_SIZE_3D:
                groups = ((self.vector_size + STRIPE - 1) // STRIPE) * (STRIPE // 4)
                width = STRIPE * BLOCK_SIZE_3D
                self.stripe_count = (self.vector_size + width - 1) // width
            self.w4 = wp.zeros(groups, dtype=wp.vec4d, device=self.device)
            self.r4 = wp.zeros_like(self.w4)
            self.V4 = [wp.zeros_like(self.w4) for _ in range(self.restart)]

            def scalar(v):
                return v.view(wp.float64).flatten()[:self.vector_size]

            self.w, self.r = scalar(self.w4), scalar(self.r4)
            self.V = [scalar(v) for v in self.V4]
            if self.stripe_count:
                def stripes(v):
                    return v.view(wp.float64).reshape((-1, STRIPE)).view(_Stripe)
                self.V8 = [stripes(v) for v in self.V4]
                self.w8 = stripes(self.w4)
        else:
            self.V = []
            if (compact and self.packed_forward and not self.cpu and self.vector_size
                    and hasattr(self.owner, "borrow_trial_vectors")):
                self.V, self._borrowed_corrections, self._borrowed_face_columns = (
                    self.owner.borrow_trial_vectors(self.vector_size, self.restart))
                self.borrowed_row_bytes = (len(self.V) - self._borrowed_face_columns) * self.vector_size * 8
            for _ in range(len(self.V), self.restart):
                self.V.append(wp.empty(shape=self.vector_size, dtype=wp.float64, device=self.device))
            self.r = wp.zeros(shape=self.vector_size, dtype=wp.float64, device=self.device)
            # The initial residual is dead once V[0] is normalized.
            # Only the CPU stripe permutation still needs separate storage.
            self.w = wp.zeros_like(src=self.r) if self.cpu else self.r
        self.correction_basis = self.corrections4 = self.delta4 = None
        self.Z = []
        # The true residual is formed after the basis has been consumed.
        # On CUDA its matvec can overwrite the last V column. Mixed cycles
        # also need an FP64 input during Arnoldi, allocated below.
        self.Ax = wp.zeros_like(src=self.r) if self.cpu else self.V[-1]
        partial_count = (self.vector_size + BLOCK_SIZE_3D - 1) // BLOCK_SIZE_3D
        self.warp_sums = None
        if compact and not self.cpu:
            # A projection and an ordinary dot never overlap.
            self.warp_sums = wp.empty(8*partial_count, dtype=wp.float64, device=self.device)
            self.partials = self.warp_sums[:partial_count]
            _preload_kernels(module=_project_tiles.module, device=self.device, block_dim=32)
        else:
            self.partials = wp.zeros(shape=partial_count, dtype=wp.float64, device=self.device)

    @property
    def borrowed_face_bytes(self):
        return self._borrowed_face_columns * self.vector_size * 8 + self.borrowed_correction_bytes

    def _set_corrections(self, preconditioner, *, capture=False):
        # A mixed K-cycle produces FP32 corrections. Store their original
        # bits, widening to FP64 before every product. Arnoldi stays FP64.
        self.mixed_corrections = getattr(preconditioner, 'fp32_corrections', False)
        if self.mixed_corrections and self.Ax is self.V[-1]:
            self.Ax = wp.empty_like(self.r)
        dtype = wp.float32 if self.mixed_corrections else wp.float64
        if (self.correction_basis is not None and self.correction_basis.dtype == dtype
                and (self.retained == self.restart or (capture and not self.ims and preconditioner is self.replay_mg))):
            return
        self.retained = self.restart
        if capture and not self.cpu and getattr(self.owner, "dis_rows", None) is not None:
            from .npf662_cuda_columns import retained_columns
            self.retained = retained_columns(self, preconditioner)
        self.replay_mg = preconditioner if self.retained < self.restart else None
        self.restart_graphs.clear()
        self.Z = []
        if self._borrowed_corrections is not None and dtype == wp.float64:
            self.correction_basis = self._borrowed_corrections
            self.borrowed_correction_bytes = self.correction_basis.size * 8
        else:
            allocated = min(self.restart, self.retained + 1)
            self.correction_basis = wp.empty(shape=(allocated, self.vector_size), dtype=dtype,
                                             device=self.device)
            self.borrowed_correction_bytes = 0
        self.Z = [self.correction_basis[min(index, self.retained)] for index in range(self.restart)]
        self.corrections4 = self.delta4 = None
        if self.grouped and not self.mixed_corrections and self.vector_size % 4 == 0:
            # The correction basis can be mixed precision or have an unaligned
            # row stride. Use the original scalar accumulation in those cases.
            n = self.vector_size // 4
            self.corrections4 = self.correction_basis.reshape((self.restart, n, 4)).view(wp.vec4d)
            self.delta4 = self.delta.reshape((n, 4)).view(wp.vec4d)

    def invalidate_graphs(self):
        """Discard captures whose operator or preconditioner bindings changed."""
        self.arnoldi_graphs.clear()
        self.restart_graphs.clear()
        self.failed_restart_graphs.clear()

    def _prepare_state(self, *, max_iterations):
        max_iterations = max(max_iterations, self.iteration_capacity)
        if self.state is not None and self.state.report.size >= 8 + 2 * max_iterations:
            return
        self.restart_graphs.clear()
        self.failed_restart_graphs.clear()
        state = RestartState()
        for name in ('reorth', 'restart_pending', 'column_pending', 'columns'):
            setattr(state, name, wp.empty(shape=1, dtype=wp.int32, device=self.device))
        state.settings = wp.empty(shape=5, dtype=wp.float64, device=self.device)
        state.rotations = wp.empty(shape=self.restart, dtype=wp.vec2d, device=self.device)
        state.hessenberg = wp.empty(shape=(self.restart + 1, self.restart),
                                     dtype=wp.float64, device=self.device)
        state.residual = wp.empty(shape=self.restart + 1, dtype=wp.float64, device=self.device)
        state.weights = wp.empty(shape=self.restart, dtype=wp.float64, device=self.device)
        state.length = wp.empty(shape=1, dtype=wp.float64, device=self.device)
        # Each completed block consumes at least one iteration, even when its
        # residual estimate stops Arnoldi early.
        state.report = wp.empty(shape=8 + 2 * max_iterations, dtype=wp.float64, device=self.device)
        if self.cpu:
            self.host_report = state.report
            self.host_settings = state.settings
        else:
            self.host_report = wp.empty_like(state.report, device='cpu', pinned=True)
            self.host_settings = wp.empty_like(state.settings, device='cpu', pinned=True)
        self.state = state

    def _enqueue_column(self, *, column, preconditioner):
        vector, out = self.V[column], self.Z[column]
        fused = self.compact and not self.mixed_corrections and hasattr(preconditioner, 'enqueue_normalized')
        # Only cached forward graphs own these layouts. Eager solves, adjoints
        # and true residuals always use the ordinary operator interface.
        cached = fused and self.arnoldi_action is not None
        striped = cached and self.w8 is not None
        # Every confined mode has the same invariant physical conductance.
        # The physical links include vertical pass-throughs. Cell type
        # changes invalidate captures in _bind_faces.
        confined = (not self.cpu and fused and self.packed_forward and not cached
                    and self.owner.confined)
        plane = (not self.cpu and self.packed_forward and self.mixed_corrections
                 and self.shape[0] == 1 and (self.compact or self.owner.device_tiled))
        if getattr(self.owner, "has_surface", False):
            confined = plane = False
        tiled = (cached and not self.cpu) or confined or plane
        if not fused:
            self._normalize(column)
        if fused:
            norm, index = (self.state.length, 0) if column else (self.state.report, 3)
            if striped:
                if column == 0:
                    # Ax holds the compact scale until the true residual.
                    # After staging r, its storage is free for the Jacobian result.
                    _launch_kernel(_start_stripes, dim=self.partials.size, device=self.device,
                                   inputs=[self.r, self.w, self.rows, self.owner.scale, self.Ax])
                preconditioner.enqueue_stripes(self.w8, norm, index, self.V8[column], out, self.Ax)
            else:
                preconditioner.enqueue_normalized(src=self.w if column else self.r, norm=norm, index=index,
                                                  vector=vector, out=out, diagonal=None if cached and not self.cpu else self.owner.scale)
        elif plane:
            owner = self.owner
            grid = preconditioner.enqueue_inverse(vector=vector, diagonal=owner.scale, free=owner.free,
                rows=self.rows if self.compact else None, slots=self.slots if self.compact else None)
            _launch_kernel(_plane_product, dim=self.partials.size * BLOCK_SIZE_3D, block_dim=BLOCK_SIZE_3D,
                inputs=[grid, out, self.w, self.V[0], self.partials, owner.free, owner.left, owner.right,
                        owner.dl, owner.dr, owner.c, owner.c0, owner.scale, owner.mode, owner.jv_counter,
                        owner.linear_operator_tangent, self.rows if self.compact else owner.free, self.compact],
                device=self.device)
        elif self.mixed_corrections:
            # Ax is otherwise unused between true residual checks.
            out = self.Ax
            preconditioner.enqueue_apply(vector=vector, out=out, saved=self.Z[column],
                diagonal=self.owner.scale, free=self.owner.free,
                rows=self.rows if self.compact else None, slots=self.slots if self.compact else None)
        elif self.compact and preconditioner.compact_input:
            preconditioner.enqueue_apply(vector=vector, out=out,
                diagonal=self.owner.scale, free=self.owner.free, rows=self.rows, slots=self.slots)
        elif self.compact:
            _launch_kernel(kernel=scatter_vector, dim=self.vector_size, device=self.device,
                      inputs=[vector, self.grid_rhs, self.rows])
            preconditioner.enqueue_apply(vector=self.grid_rhs, out=self.grid_solution,
                                         diagonal=self.owner.scale, free=self.owner.free)
            _launch_kernel(kernel=gather_vector, dim=self.vector_size, device=self.device,
                      inputs=[self.grid_solution, out, self.rows])
        else:
            preconditioner.enqueue_apply(vector=vector, out=out,
                                         diagonal=self.owner.scale, free=self.owner.free)
        if tiled:
            if not plane:
                preconditioner.arnoldi_product(self.owner, out, self.w, self.V[0], self.partials)
            self._combine_partials(tiled=True)
        else:
            self._matvec(x=out, out=self.r if striped else self.w, arnoldi=True)
        selective = self.packed_forward and getattr(preconditioner, 'transient_lines', False)
        self._enqueue_orthogonalize(column=column, record_norm=False, selective=selective,
                                    product_ready=tiled, striped=striped)
        _launch_kernel(kernel=rotate_column, dim=1,
                  inputs=[self.state, self.column_state, self.scalar, column], device=self.device)
        if self.ims:
            _launch_kernel(kernel=ims_weights, dim=1, inputs=[self.state], device=self.device)
            _launch_kernel(kernel=ims_increment, dim=self.vector_size, device=self.device,
                           inputs=[self.state, self.correction_basis, self.mask])
            _launch_kernel(kernel=ims_verify_column, dim=1, inputs=[self.state, self.ims[1]], device=self.device)

    def _normalize(self, column):
        norm, index = (self.state.length, 0) if column else (self.state.report, 3)
        if self.grouped:
            _launch_kernel(_normalize_groups, dim=self.w4.size, device=self.device,
                           inputs=[self.w4 if column else self.r4, self.V4[column], norm, index])
        else:
            _launch_kernel(normalize_vector, dim=self.vector_size, device=self.device,
                           inputs=[self.w if column else self.r, self.V[column], self.mask, norm, index])

    def _accumulate(self, weights, columns):
        if self.corrections4 is not None:
            _launch_kernel(_accumulate_groups, dim=self.delta4.size, device=self.device,
                           inputs=[self.delta4, self.corrections4, weights, columns])
        else:
            _launch_kernel(accumulate_correction, dim=self.vector_size, device=self.device,
                           inputs=[self.delta, self.correction_basis, self.mask, weights, columns])

    def _reconstruct(self, *, column):
        from .npf662_cuda_columns import apply_column
        # Point V-cycles on one layer have at most two red children per
        # aggregate. Their restriction sums are order independent. The
        # coefficients and scale remain fixed for the complete restart.
        out = self.Z[column]
        self.replay_mg.enqueue_apply(vector=self.V[column], out=out, diagonal=self.owner.scale,
                                     free=self.owner.free, rows=self.rows, slots=self.slots)
        _launch_kernel(apply_column, dim=self.vector_size, device=self.device,
                       inputs=[self.delta, out, self.state.weights, column])

    def _enqueue_true_residual(self):
        if self.retained == self.restart:
            self._accumulate(self.state.weights, self.state.columns)
        else:
            from .npf662_cuda_columns import retained_update, select_column
            state = self.state
            if self.retained:
                _launch_kernel(retained_update, dim=self.vector_size, device=self.device,
                               inputs=[self.delta, self.correction_basis, state.weights,
                                       state.columns, self.retained])
            for column in range(self.retained, self.restart):
                _launch_kernel(select_column, dim=1, device=self.device,
                               inputs=[state.columns, state.column_pending, column])
                wp.capture_if(condition=state.column_pending, on_true=self._reconstruct, column=column)
        self._matvec(x=self.delta, out=self.Ax)
        self._enqueue_residual(initial=False)
        if self.ims:
            _launch_kernel(kernel=ims_reduce, dim=self.vector_size, device=self.device,
                           inputs=[self.state, self.r, self.owner.scale,
                                   self.rows if self.compact else self.mask, self.compact, self.ims[3] >= 2])
        _launch_kernel(kernel=finish_restart, dim=1, inputs=[self.scalar, self.state], device=self.device)
        if self.ims:
            _launch_kernel(kernel=ims_finish, dim=1, device=self.device, inputs=[self.state, *self.ims[1:]])

    def _enqueue_restart(self, *, preconditioner):
        state = self.state
        _launch_kernel(kernel=start_restart, dim=1, inputs=[state], device=self.device)
        self._enqueue_column(column=0, preconditioner=preconditioner)
        for column in range(1, self.restart):
            wp.capture_if(condition=state.column_pending, on_true=self._enqueue_column,
                          column=column, preconditioner=preconditioner)
        _launch_kernel(kernel=back_substitute, dim=1, inputs=[state], device=self.device)
        wp.capture_if(condition=state.restart_pending, on_true=self._enqueue_true_residual)

    def _restart_graph(self, *, preconditioner):
        # A packed derivative alternates J and J^T on the same workspace.
        # The direction selects a kernel at capture time. Both graphs share
        # the basis and state, and are replayed serially on the same stream.
        key = (preconditioner, getattr(self.owner, 'reverse', False), self.ims)
        if key not in self.restart_graphs and preconditioner not in self.failed_restart_graphs:
            if self.compact and not preconditioner.compact_input and self.grid_rhs is None:
                self.grid_rhs = wp.zeros_like(src=self.owner.rhs)
                self.grid_solution = wp.zeros_like(src=self.owner.rhs)
            _preload_kernels(module=__name__, device=self.device)
            if self.retained < self.restart:
                from .npf662_cuda_columns import select_column
                _preload_kernels(module=select_column.module, device=self.device)
            try:
                with wp.ScopedCapture(device=self.device) as capture:
                    self.owner.delta.zero_()
                    if self.compact:
                        self.delta.zero_()
                    self._enqueue_residual(initial=True)
                    _launch_kernel(kernel=start_flexible_solve, dim=1,
                              inputs=[self.scalar, self.state], device=self.device)
                    if not self.supervised_restarts:
                        wp.capture_while(condition=self.state.restart_pending,
                                         while_body=self._enqueue_restart, preconditioner=preconditioner)
                        self._scatter_solution()
                if capture.graph is None:
                    raise RuntimeError('Empty FGMRES graph')
                graph = capture.graph
                if self.supervised_restarts:
                    self.host_pending = wp.empty_like(self.state.restart_pending, device='cpu', pinned=True)
                    with wp.ScopedCapture(device=self.device) as cycle:
                        self._enqueue_restart(preconditioner=preconditioner)
                    if cycle.graph is None:
                        raise RuntimeError('Empty supervised FGMRES restart')
                    graph = (graph, cycle.graph)
                self.restart_graphs[key] = graph
            except RuntimeError as error:
                if self.supervised_restarts:
                    raise
                self.failed_restart_graphs[preconditioner] = str(error)
        return self.restart_graphs.get(key)

    def _scatter_solution(self):
        if self.compact:
            _launch_kernel(kernel=scatter_vector, dim=self.vector_size, device=self.device,
                           inputs=[self.delta, self.owner.delta, self.rows])

    def _supervised_replay(self, graphs):
        """Yield between full restart graphs without modifying the stop decision."""
        initial, restart = graphs
        _replay_graph(graph=initial)
        pending = self.host_pending.numpy()
        while True:
            start = perf_counter()
            wp.copy(dest=self.host_pending, src=self.state.restart_pending)
            wp.synchronize_stream(stream_or_device=self.device)
            self.synchronization_seconds += perf_counter() - start
            self.readbacks += 1
            if not pending[0]:
                break
            _replay_graph(graph=restart)
        self._scatter_solution()

    def _solve_graph(self, *, graph, preconditioner, max_iterations, absolute_tolerance,
                     progress_callback, stagnation_restarts, stagnation_min_reduction):
        self.host_settings.numpy()[:4] = (absolute_tolerance, max_iterations, stagnation_restarts,
                                         stagnation_min_reduction)
        if not self.cpu:
            wp.copy(dest=self.state.settings, src=self.host_settings)
        if self.supervised_restarts:
            self._supervised_replay(graph)
        else:
            _replay_graph(graph=graph)
        start = perf_counter()
        if not self.cpu:
            wp.copy(dest=self.host_report, src=self.state.report)
            wp.synchronize_stream(stream_or_device=self.device)
        self.synchronization_seconds += perf_counter() - start
        self.readbacks += 1
        report = self.host_report.numpy()
        used, blocks, reason = (int(value) for value in report[:3])
        beta, initial_residual = (float(value) for value in report[3:5])
        history = [dict(iterations=0, true_residual=initial_residual)]
        for index in range(blocks):
            history.append(dict(iterations=int(report[5 + 2 * index]),
                                true_residual=float(report[6 + 2 * index])))
        extra = 0
        if self.retained < self.restart:
            for previous, current in zip(history, history[1:]):
                extra += max(0, current["iterations"] - previous["iterations"] - self.retained)
            self.recomputed_columns += extra
        preconditioner.record_applications(count=used + extra)
        if progress_callback is not None:
            progress_callback("FGMRES complete", iterations=used, budget=max_iterations,
                              residual=beta, target=absolute_tolerance, blocks=blocks)
        self._finish(used=used, beta=beta, absolute_tolerance=absolute_tolerance,
                     blocks=blocks, reason=_REASONS[reason], history=history,
                     initial_residual=initial_residual, mg_device_seconds=None,
                     device_restart=True)
        if self.ims and blocks:
            self.ims_result = (float(report[-3]), float(np.sqrt(report[-2]) if self.ims[3] >= 2 else report[-2]))
        if self.supervised_restarts:
            self.last_info['supervised_restart_checks'] = self.readbacks - 1
        self.last_info['reorthogonalizations_skipped'] = int(report[-1])
        return used, beta, absolute_tolerance

    def _copy(self, *, src, dst, scale=1.):
        _launch_kernel(kernel=masked_copy, dim=self.vector_size, inputs=[src, self.mask, dst, scale], device=self.device)

    def _enqueue_residual(self, *, initial):
        if self.compact:
            lanes = 1 if self.cpu else BLOCK_SIZE_3D
            _launch_kernel(kernel=packed_residual_partials, dim=self.partials.size * lanes,
                           block_dim=BLOCK_SIZE_3D, device=self.device,
                           inputs=[self.owner.rhs, self.Ax, self.rows, self.r,
                                   self.partials, initial, BLOCK_SIZE_3D, lanes])
            self._combine_partials(tiled=not self.cpu)
        else:
            self._copy(src=self.owner.rhs, dst=self.r)
            if not initial:
                self._axpy(y=self.r, x=self.Ax, alpha=-1.)
            self._dot_device(x=self.r, y=self.r)

    def _residual_norm(self, *, initial):
        self._enqueue_residual(initial=initial)
        value = self._read_scalar()
        return np.sqrt(value) if np.isfinite(value) and value >= 0. else np.nan

    def _axpy(self, *, y, x, alpha):
        _launch_kernel(kernel=masked_axpy, dim=self.vector_size, inputs=[y, x, self.mask, wp.float64(alpha)], device=self.device)

    def _dot_device(self, *, x, y):
        nz, ny, nx = self.shape
        tiled = not self.cpu and (self.compact or getattr(self.owner, 'device_tiled', False))
        if self.cpu:
            _launch_kernel(kernel=masked_dot_blocks, dim=self.partials.size,
                      inputs=[x, y, self.mask, self.partials, BLOCK_SIZE_3D], device=self.device)
        elif tiled:
            _launch_kernel(kernel=masked_dot_tiles,dim=self.vector_size,inputs=[x,y,self.mask,self.partials,BLOCK_SIZE_3D],
                device=self.device,block_dim=BLOCK_SIZE_3D)
        else:
            self.partials.zero_()
            _launch_kernel(kernel=dot_partials_3d_f64_kernel, dim=self.n,
                inputs=[x.reshape(shape=self.shape), y.reshape(shape=self.shape), self.active, self.fixed,
                        self.partials, nx, ny, nz, BLOCK_SIZE_3D], device=self.device)
        self._combine_partials(tiled=tiled)

    def _combine_partials(self, *, tiled):
        _launch_kernel(kernel=combine_scalar_tiled if tiled else combine_partials_3d_f64_kernel, dim=256 if tiled else 1,
                  inputs=[self.partials, self.scalar, self.partials.size], device=self.device, block_dim=256)

    def _dot(self, *, x, y):
        self._dot_device(x=x, y=y)
        return self._read_scalar()

    def _read_scalar(self):
        start = perf_counter()
        value = float(self.scalar.numpy()[0])
        self.synchronization_seconds += perf_counter() - start
        self.readbacks += 1
        return value

    def _first_product(self, *, striped=False, pack=False):
        if not self.grouped:
            self._dot_device(x=self.w, y=self.V[0])
            return
        if striped:
            _launch_kernel(_dot_stripes, dim=self.stripe_count, device=self.device,
                           inputs=[self.r, self.w8, self.V8[0], self.partials, pack])
        else:
            _launch_kernel(_dot_groups, dim=self.partials.size, device=self.device,
                           inputs=[self.w4, self.V4[0], self.partials])
        self._combine_partials(tiled=False)

    def _project(self, *, column, sweep, last, striped=False):
        fused = self.cpu or self.compact or getattr(self.owner, 'device_tiled', False)
        lanes = 1 if self.cpu else BLOCK_SIZE_3D
        for row in range(column + 1):
            norm = last and row == column
            next_row = row + 1 if row < column else 0
            if striped:
                _launch_kernel(_project_stripes, dim=self.stripe_count, device=self.device,
                               inputs=[self.w8, self.V8[row], self.V8[next_row], self.scalar, self.column_state,
                                       row, norm, sweep != 0, self.partials, self.vector_size])
            elif self.grouped:
                _launch_kernel(_project_groups, dim=(self.partials.size + 1) // 2, device=self.device,
                               inputs=[self.w4, self.V4[row], self.V4[next_row], self.scalar,
                                       self.column_state, row, norm, sweep != 0, self.partials])
            elif self.compact and not self.cpu:
                _launch_kernel(_project_tiles, dim=self.partials.size*BLOCK_SIZE_3D, block_dim=32,
                               device=self.device, inputs=[self.w, self.V[row], self.V[next_row], self.scalar,
                                                           self.column_state, row, norm, sweep != 0, self.warp_sums])
                _launch_kernel(_combine_warps, dim=256, block_dim=256, device=self.device,
                               inputs=[self.warp_sums, self.scalar, self.partials.size])
                continue
            elif fused:
                _launch_kernel(kernel=project_and_dot, dim=self.partials.size * lanes,
                          block_dim=BLOCK_SIZE_3D, device=self.device,
                          inputs=[self.w, self.V[row], self.V[next_row], self.mask, self.scalar,
                                  self.column_state, row, norm, sweep != 0, self.partials, BLOCK_SIZE_3D, lanes])
            else:
                _launch_kernel(kernel=masked_axpy_device_scalar, dim=self.vector_size, device=self.device,
                          inputs=[self.w, self.V[row], self.mask, self.scalar, self.column_state, row])
                self._dot_device(x=self.w, y=self.w if norm else self.V[next_row])
                continue
            self._combine_partials(tiled=not self.cpu)

    def _second_pass(self, *, column, striped=False):
        self._first_product(striped=striped)
        self._project(column=column, sweep=1, last=True, striped=striped)

    def _enqueue_orthogonalize(self, *, column, record_norm=True, selective=False,
                               product_ready=False, striped=False):
        if not product_ready:
            self._first_product(striped=striped, pack=striped)
        if not (self.cpu or self.compact or getattr(self.owner, 'device_tiled', False)):
            self.column_state.zero_()
        # The first two columns are cheap to reorthogonalize. On the
        # unconditional path fuse the final projection with the next V[0] dot.
        check = selective and column >= 2
        self._project(column=column, sweep=0, last=check, striped=striped)
        if check:
            _launch_kernel(kernel=check_reorthogonalization, dim=1, device=self.device,
                           inputs=[self.state, self.column_state, self.scalar, column])
            wp.capture_if(condition=self.state.reorth, on_true=self._second_pass, column=column, striped=striped)
        else:
            self._project(column=column, sweep=1, last=True, striped=striped)
        if record_norm:
            _launch_kernel(kernel=record_column_norm, dim=1,
                           inputs=[self.scalar, self.column_state, column+1], device=self.device)

    def _orthogonalize_device(self, *, column):
        if not self.cpu and getattr(self.owner, 'fgmres_graphs', False) and not self.arnoldi_graph_failed:
            if column not in self.arnoldi_graphs:
                try:
                    with wp.ScopedCapture(device=self.device) as capture:
                        self._enqueue_orthogonalize(column=column)
                    if capture.graph is None:
                        raise RuntimeError('Empty Arnoldi graph')
                    self.arnoldi_graphs[column] = capture.graph
                except Exception:
                    self.arnoldi_graph_failed = True
            if not self.arnoldi_graph_failed:
                _replay_graph(graph=self.arnoldi_graphs[column])
            else:
                self._enqueue_orthogonalize(column=column)
        else:
            self._enqueue_orthogonalize(column=column)
        start = perf_counter()
        values = self.column_state.numpy()[:column+2].copy()
        self.synchronization_seconds += perf_counter()-start
        self.readbacks += 1
        return values

    def _norm(self, *, x):
        if self.compact is None:
            self._set_layout(compact=False)
        if self.compact and x.size != self.vector_size:
            _launch_kernel(kernel=gather_vector, dim=self.vector_size, device=self.device,
                      inputs=[x, self.Ax, self.rows])
            x = self.Ax
        value = self._dot(x=x, y=x)
        return np.sqrt(value) if np.isfinite(value) and value >= 0. else np.nan

    def _matvec(self, *, x, out, arnoldi=False):
        # Recompute true residuals with the original full-grid face data.
        if arnoldi and self.arnoldi_action is not None:
            self.arnoldi_action(self.owner, x, out)
        elif self.compact:
            self.owner.compact_matvec(vector=x, out=out, rows=self.rows, slots=self.slots)
        else:
            self.owner.matvec(x=x, y=out, z=out, alpha=1., beta=0.)

    def solve(self, *, preconditioner, max_iterations, absolute_tolerance,
              progress_callback=None, stagnation_restarts=0,
              stagnation_min_reduction=1e-3, arnoldi_prepared=False):
        """Solve with FP64 flexible Arnoldi and verify each block's true residual.

        :param arnoldi_prepared: The caller packed this direction during its zero-row check.
        :param preconditioner: Selected right preconditioner.
        :param max_iterations: Total Arnoldi column budget.
        :param absolute_tolerance: Target for the true scaled residual norm.
        :param progress_callback: Optional solver progress sink.
        :param stagnation_restarts: Block window for the true-residual check.
        :param stagnation_min_reduction: Required relative reduction over that window.
        :return: Iterations used, true residual norm, and requested target.
        """
        if self.closed:
            raise RuntimeError('FGMRES workspace is closed')
        self.readbacks = 0
        self.synchronization_seconds = self.preconditioner_seconds = 0.
        packed = getattr(preconditioner, 'packed', False)
        self.ims_result = None
        if packed and preconditioner.use_cg:
            from .npf662_packed import PackedCG
            if preconditioner.cg is None:
                preconditioner.cg = PackedCG(preconditioner)
            return preconditioner.cg.solve(self, max_iterations, absolute_tolerance, progress_callback)
        self.arnoldi_action = None
        if packed:
            self.rows, self.slots = preconditioner.rows, preconditioner.slots
            if self.packed_forward and preconditioner.cache_arnoldi and not getattr(self.owner, "has_surface", False):
                if not arnoldi_prepared:
                    preconditioner.prepare_arnoldi(self.owner)
                self.arnoldi_action = preconditioner.arnoldi_action
        # Warp 1.17 supports CPU conditional capture independently of the CUDA
        # driver query. Never replay a CPU graph in a Rust kernel scope.
        if getattr(self.owner, 'fgmres_graphs', False) and (
                (self.cpu and packed and using_warp_cpu()) or
                (not self.cpu and wp.is_conditional_graph_supported())):
            self._prepare_state(max_iterations=max_iterations)
            graph = None
            if preconditioner not in self.failed_restart_graphs:
                compact = packed or (hasattr(self.owner, 'compact_matvec') and
                           0 < self.owner.free_count < self.n / 2)
                self._set_layout(compact=compact)
                self._set_corrections(preconditioner, capture=True)
                graph = self._restart_graph(preconditioner=preconditioner)
            if graph is not None:
                return self._solve_graph(
                    graph=graph, preconditioner=preconditioner, max_iterations=max_iterations,
                    absolute_tolerance=absolute_tolerance, progress_callback=progress_callback,
                    stagnation_restarts=stagnation_restarts,
                    stagnation_min_reduction=stagnation_min_reduction)
        self._set_layout(compact=packed)
        self._set_corrections(preconditioner)
        self.owner.delta.zero_()
        if self.compact:
            self.delta.zero_()
        beta = self._residual_norm(initial=True)
        initial_residual = beta
        history = [dict(iterations=0, true_residual=beta)]
        used = blocks = 0
        mg_device_start = preconditioner.device_seconds
        reason = 'budget'
        last_progress = perf_counter()
        if progress_callback is not None:
            progress_callback("FGMRES started", residual=beta, target=absolute_tolerance)
        estimate_target = absolute_tolerance
        while np.isfinite(beta) and beta > absolute_tolerance and used < max_iterations:
            count = min(self.restart, max_iterations - used)
            self._copy(src=self.r, dst=self.V[0], scale=1. / beta)
            H = np.zeros(shape=(count + 1, count), dtype=np.float64)
            g = np.zeros(shape=count + 1, dtype=np.float64)
            cs = np.zeros(shape=count)
            sn = np.zeros(shape=count)
            g[0] = beta
            columns = 0
            breakdown = False
            for column in range(count):
                start = perf_counter()
                if packed:
                    out = self.Z[column]
                    preconditioner.apply(vector=self.V[column], out=out, diagonal=self.owner.scale,
                                         free=self.owner.free, rows=self.rows, slots=self.slots)
                elif self.mixed_corrections:
                    out = self.Ax
                    preconditioner.apply(vector=self.V[column], out=out, saved=self.Z[column],
                                         diagonal=self.owner.scale, free=self.owner.free)
                else:
                    out = self.Z[column]
                    preconditioner.apply(vector=self.V[column], out=out,
                                         diagonal=self.owner.scale, free=self.owner.free)
                self.preconditioner_seconds += perf_counter() - start
                self._matvec(x=out, out=self.w, arnoldi=True)
                # Reorthogonalized MGS is robust for nonsymmetric scaled J.
                if getattr(self.owner, 'device_arnoldi', False):
                    values = self._orthogonalize_device(column=column)
                    H[:column+1, column] = values[:-1]
                    length = float(values[-1])
                else:
                    for unused in range(2):
                        for row in range(column + 1):
                            value = self._dot(x=self.w, y=self.V[row])
                            H[row, column] += value
                            self._axpy(y=self.w, x=self.V[row], alpha=-value)
                    length = self._norm(x=self.w)
                preconditioner.collect_timing()
                used += 1
                if not np.isfinite(length) or not np.all(np.isfinite(H[:, column])):
                    reason = 'nonfinite_arnoldi'
                    breakdown = True
                    break
                H[column + 1, column] = length
                happy = length <= 1e-14 * max(float(np.linalg.norm(H[:column + 1, column])), np.finfo(float).tiny)
                for row in range(column):
                    a, b = H[row, column], H[row + 1, column]
                    H[row, column] = cs[row] * a + sn[row] * b
                    H[row + 1, column] = -sn[row] * a + cs[row] * b
                denominator = float(np.hypot(H[column, column], H[column + 1, column]))
                if denominator == 0. or not np.isfinite(denominator):
                    reason = 'arnoldi_breakdown'
                    breakdown = True
                    break
                cs[column] = H[column, column] / denominator
                sn[column] = H[column + 1, column] / denominator
                H[column, column] = denominator
                H[column + 1, column] = 0.
                g[column + 1] = -sn[column] * g[column]
                g[column] *= cs[column]
                columns = column + 1
                if self.ims:
                    dy = np.zeros(columns)
                    dy[-1] = g[column]
                    diff = np.linalg.solve(H[:columns, :columns], dy)
                    change = diff @ self.correction_basis.numpy()[:columns]
                    if not self.compact:
                        change = change[self.owner.free.numpy().ravel() != 0]
                    if abs(change).max() <= self.ims[1]:
                        reason = 'ims_increment'
                        break
                if abs(g[column + 1]) <= estimate_target or happy:
                    reason = 'happy_breakdown' if happy else 'estimated_target'
                    break
                if column + 1 < count:
                    self._copy(src=self.w, dst=self.V[column + 1], scale=1. / length)
            if columns:
                try:
                    weights = np.linalg.solve(a=H[:columns, :columns], b=g[:columns])
                except np.linalg.LinAlgError:
                    reason = 'singular_hessenberg'
                    break
                # The Hessenberg column is dead. Reuse its storage for one
                # basis accumulation rather than streaming delta once per weight.
                self.column_state[:columns].assign(weights)
                self.eager_columns.fill_(columns)
                self._accumulate(self.column_state, self.eager_columns)
            self._matvec(x=self.delta, out=self.Ax)
            beta = self._residual_norm(initial=False)
            if self.ims and columns and not breakdown:
                dy = np.zeros(columns)
                dy[-1] = g[columns - 1]
                diff = np.linalg.solve(H[:columns, :columns], dy)
                change = diff @ self.correction_basis.numpy()[:columns]
                scale = self.owner.scale.numpy().ravel()
                if self.compact:
                    scale = scale[self.rows.numpy()]
                residual = self.r.numpy() * scale
                if not self.compact:
                    free = self.owner.free.numpy().ravel() != 0
                    change, residual = change[free], residual[free]
                self.ims_result = (float(abs(change).max()), float(np.linalg.norm(
                    residual, ord=2 if self.ims[3] >= 2 else np.inf)))
            blocks += 1
            history.append(dict(iterations=used, true_residual=beta))
            if progress_callback is not None:
                now = perf_counter()
                if blocks == 1 or now - last_progress >= 5.0:
                    progress_callback("FGMRES progress", iterations=used,
                                      budget=max_iterations, residual=beta,
                                      target=absolute_tolerance)
                    last_progress = now
            if breakdown or not columns:
                break
            if self.ims and self.ims_result:
                from ..ims import inner_passed
                if inner_passed(self.ims, used, *self.ims_result):
                    reason = "ims_inner"
                    break
            # An optimistic estimate can repeatedly stop a restart after
            # one vector. Tighten only the estimate, never the true test.
            if (packed and beta > absolute_tolerance
                    and abs(g[columns]) <= estimate_target):
                estimate_target *= 0.5
            # A restarted Krylov solve can repeat an invariant subspace
            # indefinitely. Use the already measured true residual, not the
            # Hessenberg estimate, and give the nonlinear driver its unused
            # budget back. Ordinary decreasing residual histories are unchanged.
            if (stagnation_restarts > 0 and blocks >= stagnation_restarts
                    and beta > absolute_tolerance and np.isfinite(beta)):
                previous = history[-1-stagnation_restarts]["true_residual"]
                if beta >= previous * (1. - stagnation_min_reduction):
                    reason = 'stagnation'
                    if progress_callback is not None:
                        progress_callback("FGMRES stagnation", iterations=used,
                                          residual=beta, window_start=previous,
                                          target=absolute_tolerance)
                    break
        if self.compact:
            _launch_kernel(scatter_vector, dim=self.vector_size, device=self.device,
                      inputs=[self.delta, self.owner.delta, self.rows])
        self._finish(used=used, beta=beta, absolute_tolerance=absolute_tolerance,
                     blocks=blocks, reason=reason, history=history, initial_residual=initial_residual,
                     mg_device_seconds=preconditioner.device_seconds - mg_device_start,
                     device_restart=False)
        return used, beta, absolute_tolerance

    def _finish(self, *, used, beta, absolute_tolerance, blocks, reason, history,
                initial_residual, mg_device_seconds, device_restart):
        if not np.isfinite(beta):
            reason = 'nonfinite_true_residual'
        elif beta <= absolute_tolerance:
            reason = 'target'
        self.last_info = dict(iterations=used, restarts=max(blocks - 1, 0), blocks=blocks,
            true_residual=beta, target=absolute_tolerance, converged=bool(np.isfinite(beta) and beta <= absolute_tolerance),
            stopping=reason, history=history, initial_residual=initial_residual,
            relative_reduction=(1. - beta/initial_residual
                if np.isfinite(initial_residual) and initial_residual > 0.
                and np.isfinite(beta) else 0.),
            scalar_readbacks=self.readbacks,
            device_arnoldi=bool(getattr(self.owner, 'device_arnoldi', False)),
            device_restart=device_restart,
            compact_krylov=bool(self.compact),
            restart_graph_error=next(iter(self.failed_restart_graphs.values()), None),
            arnoldi_graphs=len(self.arnoldi_graphs), arnoldi_graph_fallback=self.arnoldi_graph_failed,
            synchronization_seconds=self.synchronization_seconds,
            multigrid_device_seconds=mg_device_seconds,
            preconditioner_enqueue_seconds=self.preconditioner_seconds)

    def close(self):
        if not self.closed:
            self.invalidate_graphs()
            self.V = self.Z = []
            self.V8 = self.w8 = self.V4 = self.w4 = self.r4 = None
            self.corrections4 = self.delta4 = None
            self._borrowed_corrections = None
            self.host_pending = None
            self.replay_mg = self.correction_basis = self.state = self.host_settings = self.host_report = None
            self.rows = self.slots = self.grid_rhs = self.grid_solution = self.mask = self.delta = None
            self.warp_sums = None
            self.r = self.w = self.Ax = self.partials = self.scalar = self.column_state = self.eager_columns = None
            self.active = self.fixed = self.owner = self.arnoldi_action = None
            self.closed = True
