# SPDX-License-Identifier: AGPL-3.0-or-later
"""Free-cell Galerkin hierarchy for the native NPF Newton and derivative actions.

Only corrections live on the reduced grid. Physical state, CHD fluxes, boundary
packages, storage, observations and independent acceptance retain DIS indexing.
"""
from DARCY_WARP_PACKAGE._rust.dispatch import launch as _launch_kernel
from DARCY_WARP_PACKAGE._rust.dispatch import using_warp_cpu
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import warp as wp

from .npf662_fgmres import scatter_vector
from DARCY_WARP_PACKAGE._rust import prepare as _prepare


I = wp.array(dtype=wp.int32)
F = wp.array(dtype=wp.float64)
Links = wp.array2d(dtype=wp.int32)
Weights = wp.array2d(dtype=wp.float64)
_RowLinks = wp.types.vector(length=6, dtype=wp.int32)
_RowWeights = wp.types.vector(length=6, dtype=wp.float64)
_RowSlopes = wp.types.vector(length=14, dtype=wp.float64)


@wp.kernel(enable_backward=False)
def _pack_jacobian(rows: I, slots: I, left: Links, right: Links, dl: Weights, dr: Weights,
                   c: Weights, c0: Weights, mode: I, tangent: F, scale: F,
                   adjacent: Links, slopes: Weights):
    """Gather the exact signed face slopes once per Newton linear solve."""
    row = wp.tid()
    i = rows[row]
    # Keep the local derivative and divisor adjacent to the exact face data.
    # Do not fold them into a diagonal or multiply by a rounded reciprocal.
    slopes[row, 12] = tangent[i]
    slopes[row, 13] = scale[i]
    for a in range(3):
        for side in range(2):
            j = right[i, a]
            face = i
            if side == 1:
                j = left[i, a]
                face = j
            centre = wp.float64(0.)
            other = wp.float64(0.)
            neighbour = row
            if j >= 0:
                l = dl[face, a]
                r = dr[face, a]
                if mode[0] == 0:
                    l = c[face, a]
                    r = -l
                elif mode[0] == 2:
                    l = c0[face, a]
                    r = -l
                centre = l if side == 0 else -r
                # Fixed heads contribute to the centre only. Use the full
                # grid links here, including edges across pass-through layers.
                if slots[j] >= 0:
                    neighbour = slots[j]
                    other = r if side == 0 else -l
            k = 2*a + side
            adjacent[row, k] = neighbour
            slopes[row, 2*k] = centre
            slopes[row, 2*k+1] = other


@wp.kernel(enable_backward=False)
def _packed_action(x: F, out: F, adjacent: Links, slopes: Weights,
                   mode: I, counter: wp.array(dtype=wp.int64)):
    # Direction-major storage coalesces reads across CUDA lanes.
    row = wp.tid()
    centre = x[row]
    value = wp.float64(0.)
    # Match jacobian_action's FP64 face order, without forming a summed diagonal.
    for k in range(6):
        value += slopes[row, 2*k]*centre
        value += slopes[row, 2*k+1]*x[adjacent[row, k]]
    out[row] = (value + slopes[row, 12]*centre)/slopes[row, 13]
    if row == 0 and mode[0] == 1:
        wp.atomic_add(counter, 0, wp.int64(1))


@wp.kernel(enable_backward=False)
def _row_action(x: F, out: F, adjacent: wp.array(dtype=_RowLinks),
                slopes: wp.array(dtype=_RowSlopes), mode: I, counter: wp.array(dtype=wp.int64)):
    # In row-major memory the entire stencil is contiguous. Use one address
    # per vector instead of carrying two runtime strides for every face.
    row = wp.tid()
    links = adjacent[row]
    factors = slopes[row]
    centre = x[row]
    value = wp.float64(0.)
    for k in range(6):
        value += factors[2*k]*centre
        value += factors[2*k+1]*x[links[k]]
    out[row] = (value + factors[12]*centre)/factors[13]
    if row == 0 and mode[0] == 1:
        wp.atomic_add(counter, 0, wp.int64(1))


@wp.kernel(enable_backward=False)
def _fine(rows: I, slots: I, left: Links, right: Links, c: Weights, restraint: F,
          adj: Links, weights: Weights, anchor: F):
    """Retain CHD terms and both ends of long vertical links on the diagonal.

    Pass-through edges can join equal colours. Drop only their off-diagonal
    part from the smoother. The physical forward and transpose actions retain
    the full long edge and use FGMRES on such grids.
    """
    p = wp.tid()
    i = rows[p]
    value = restraint[i]
    axes = weights.shape[1] // 2
    for a in range(axes):
        j = right[i, a]
        if j >= 0:
            if slots[j] == adj[p, a]:
                weights[p, a] = c[i, a]
            else:
                value += c[i, a]
        k = left[i, a]
        if k >= 0 and slots[k] != adj[p, a + axes]:
            value += c[k, a]
    anchor[p] = value


@wp.kernel(enable_backward=False)
def _aggregate(parent: I, adj: Links, weights: Weights, anchor: F,
               coarse_weights: Weights, coarse_anchor: F):
    """Sum each positive face once. Internal fluxes cancel in P^T A P."""
    i = wp.tid()
    p = parent[i]
    wp.atomic_add(coarse_anchor, p, anchor[i])
    for a in range(weights.shape[1] // 2):
        q = parent[adj[i, a]]
        if p != q:
            wp.atomic_add(coarse_weights, p, a, weights[i, a])


@wp.kernel(enable_backward=False)
def _finish_coefficients(adj: Links, weights: Weights, anchor: F, diag: F, inv: F, invalid: I):
    i = wp.tid()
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
def _start(x: F, inv: F, b: F, ids: I):
    i = ids[wp.tid()]
    x[i] = b[i]*inv[i]


@wp.kernel(enable_backward=False)
def _relax(x: F, adj: Links, w: Weights, inv: F, b: F, ids: I):
    i = ids[wp.tid()]
    x[i] = (b[i] + _neighbours(i, x, adj, w))*inv[i]


@wp.kernel(enable_backward=False)
def _restrict(x: F, adj: Links, w: Weights, diag: F, b: F, ids: I, parent: I, out: F):
    # The most recently relaxed colour has zero residual in exact arithmetic.
    i = ids[wp.tid()]
    wp.atomic_add(out, parent[i], b[i] + _neighbours(i, x, adj, w) - diag[i]*x[i])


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
def _prolong(x: F, parent: I, correction: F, gain: wp.float64, red: I):
    # The reverse sweep replaces every black value before it is needed.
    i = red[wp.tid()]
    x[i] += gain*correction[parent[i]]


@wp.kernel(enable_backward=False)
def _unscale(vector: F, rows: I, diagonal: F, b: F, out: F):
    i = wp.tid()
    b[i] = vector[i]*diagonal[rows[i]]
    # Missing faces use zero-weight self links. Never read uninitialized
    # correction storage (even a zero times a NaN would poison the sweep).
    out[i] = wp.float64(0.)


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
    x: wp.array
    b: wp.array
    parent: wp.array | None = None
    red_children: wp.array | None = None
    red_starts: wp.array | None = None
    black_starts: wp.array | None = None
    below: wp.array | None = None
    row_views: tuple | None = None

    @property
    def n(self):
        return self.x.size


def _indices(values, device):
    return wp.array(np.ascontiguousarray(values, dtype=np.int32), dtype=wp.int32, device=device)


def _level(shape, rows, slots, device, direction_major, lines=False, *, prepared=None):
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
    x = wp.zeros(n, dtype=wp.float64, device=device)
    if direction_major:
        # Retain [cell, direction] semantics, with adjacent lanes reading
        # adjacent cells for each direction. Warp views carry their strides.
        indices = _indices(adj.T, device).transpose()
        weights = wp.zeros(adj.T.shape, dtype=wp.float64, device=device).transpose()
    else:
        indices = _indices(adj, device)
        weights = wp.zeros(adj.shape, dtype=wp.float64, device=device)
    level = Level(shape, indices, _indices(red, device),
                 _indices(black, device), weights,
                 wp.empty_like(x), wp.empty_like(x), wp.empty_like(x), x, wp.empty_like(x))
    if lines:
        level.red_starts, level.black_starts = red_starts, black_starts
        level.below = wp.empty_like(x)
        if not direction_major and wp.get_device(device).is_cpu and using_warp_cpu():
            level.row_views = (level.adj.view(_RowLinks), level.weights.view(_RowWeights))
    return level


class PackedHierarchy:
    """Symmetric red/black V-cycle. Reuse topology across changes of coefficients."""

    compact_input = True
    packed = True
    device_seconds = 0.

    def __init__(self, w, controls, *, direction_major=None):
        started = perf_counter()
        self.device = w.device
        self.controls = controls
        if direction_major is None:
            direction_major = wp.get_device(w.device).is_cuda
        self.direction_major = direction_major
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
        self.coarse_gain = 1.5 if self.lines else 1.7
        self.newton_restraint = (wp.empty_like(w.previous_operator_tangent)
                                 if controls.coefficient_state == "current" else None)
        self.invalid = wp.zeros(1, dtype=wp.int32, device=w.device)
        shape = w.shape
        rows = np.flatnonzero((w.active_snapshot != 0) & (w.fixed_snapshot == 0)).astype(np.int32)
        for depth in range(controls.levels):
            slots = np.full(np.prod(shape), -1, dtype=np.int32)
            slots[rows] = np.arange(rows.size, dtype=np.int32)
            if not depth:
                self.rows = _indices(rows, w.device)
                self.slots = _indices(slots, w.device)
            more = (rows.size >= 128 and depth + 1 < controls.levels
                    and not (self.lines and shape[1:] == (1, 1)))
            prepared = None
            native = None if self.lines else _prepare.backend()
            if native is not None:
                prepared = native.warp_packed(shape, rows, slots, more)
            level = _level(shape, rows, slots, w.device, direction_major, lines=self.lines, prepared=prepared)
            self.levels.append(level)
            if not more:
                break
            factors = (1 if self.lines else 2, 2, 2)
            coarse = tuple((n + f - 1)//f for n, f in zip(shape, factors, strict=True))
            if prepared is not None:
                rows, parent = prepared[3:]
            else:
                coordinates = np.unravel_index(rows, shape)
                labels = np.ravel_multi_index(tuple(axis//f for axis, f in zip(coordinates, factors, strict=True)), coarse)
                rows, parent = np.unique(labels, return_inverse=True)
                rows = rows.astype(np.int32)
                if self.lines:
                    # A 2x2 horizontal aggregate has at most two red children,
                    # at its (0,0) and (1,1) corners. Build once with the topology.
                    _, y, x = coordinates
                    red = np.flatnonzero(((y + x) & 1) == 0)
                    children = np.full((2, rows.size), -1, dtype=np.int32)
                    children[y[red] & 1, parent[red]] = red
                    level.red_children = _indices(children, w.device)
            shape = coarse
            level.parent = _indices(parent, w.device)
        self.refresh(w)
        self.construction_seconds = perf_counter() - started
        self.cg = None

    def prepare_arnoldi(self, w):
        """Refresh exact forward slopes even when the approximate inverse is reused."""
        if self.action_links is None:
            def table(width, dtype):
                if self.direction_major:
                    return wp.empty((width, self.rows.size), dtype=dtype, device=self.device).transpose()
                return wp.empty((self.rows.size, width), dtype=dtype, device=self.device)
            self.action_links = table(6, wp.int32)
            self.action_slopes = table(14, wp.float64)
            if not self.direction_major:
                self.action_views = (self.action_links.view(_RowLinks), self.action_slopes.view(_RowSlopes))
        _launch_kernel(_pack_jacobian, dim=self.rows.size, device=self.device, record_tape=False,
                       inputs=[self.rows, self.slots, w.left, w.right, w.dl, w.dr, w.c, w.c0,
                               w.mode, w.linear_operator_tangent, w.scale, self.action_links, self.action_slopes])

    def arnoldi_action(self, w, x, out):
        tables = self.action_views or (self.action_links, self.action_slopes)
        _launch_kernel(_packed_action if self.direction_major else _row_action,
                       dim=self.rows.size, device=self.device, record_tape=False,
                       inputs=[x, out, *tables, w.mode, w.jv_counter])

    def refresh(self, w, restraint=None, *, coefficients=None):
        """Recompute only numerical factors. No CPU transfer of face values."""
        self.invalid.zero_()
        if restraint is None:
            restraint = w.previous_operator_tangent
        self.restraint = restraint
        if coefficients is None:
            coefficients = w.c0
        for depth, level in enumerate(self.levels):
            level.weights.zero_()
            if not depth:
                _launch_kernel(_fine, dim=level.n, device=self.device,
                          inputs=[self.rows, self.slots, w.left, w.right, coefficients, restraint,
                                  level.adj, level.weights, level.anchor])
            else:
                level.anchor.zero_()
                child = self.levels[depth-1]
                _launch_kernel(_aggregate, dim=child.n, device=self.device,
                          inputs=[child.parent, child.adj, child.weights, child.anchor,
                                  level.weights, level.anchor])
            _launch_kernel(_finish_coefficients, dim=level.n, device=self.device,
                      inputs=[level.adj, level.weights, level.anchor, level.diag, level.inv, self.invalid])
            if self.lines:
                for starts, ids in ((level.red_starts, level.red), (level.black_starts, level.black)):
                    if ids.size:
                        _launch_kernel(_factor_lines, dim=starts.size-1, device=self.device,
                                  inputs=[starts, ids, level.weights, level.diag,
                                          level.inv, level.below, self.invalid])
        self.invalid_count = int(self.invalid.numpy()[0])
        self.value_refresh_count += 1

    def refresh_current_operator(self, *, workspace, mode):
        """Keep the exact routed Jacobian in FGMRES and its local terms here."""
        from .npf662_kcycle import add_newton_diagonal

        w = workspace
        restraint = w.linear_operator_tangent
        if mode == 1 and not w.confined:
            _launch_kernel(add_newton_diagonal, dim=w.n, device=w.device,
                      inputs=[restraint, w.left, w.c, w.dl, w.dr, self.newton_restraint])
            restraint = self.newton_restraint
        self.refresh(w, restraint, coefficients=w.c0 if mode == 2 else w.c)
        if self.invalid_count:
            # An isolated dry row can have a zero current diagonal. Keep
            # the physical action, using saturated faces for this inverse.
            self.refresh(w)
            if self.invalid_count:
                raise ArithmeticError("Invalid packed multigrid diagonal")

    def _smooth(self, level, ids, x, *, zero=False):
        if not ids.size:
            return
        if self.lines:
            if level.row_views is not None:
                _launch_kernel(_sweep_rows, dim=1, device=self.device, record_tape=False,
                               inputs=[ids, *level.row_views, level.inv, level.below, level.b, x, int(zero)])
            else:
                starts = level.red_starts if ids is level.red else level.black_starts
                _launch_kernel(_solve_lines, dim=starts.size-1, device=self.device, record_tape=False,
                          inputs=[starts, ids, level.adj, level.weights, level.inv,
                                  level.below, level.b, x, int(zero)])
        else:
            _launch_kernel(_relax, dim=ids.size, device=self.device, record_tape=False,
                      inputs=[x, level.adj, level.weights, level.inv, level.b, ids])

    def _cycle(self, depth, out=None):
        level = self.levels[depth]
        x = level.x if out is None else out
        if self.lines:
            self._smooth(level, level.red, x, zero=True)
        elif level.red.size:
            _launch_kernel(_start, dim=level.red.size, device=self.device, record_tape=False,
                      inputs=[x, level.inv, level.b, level.red])
        self._smooth(level, level.black, x)
        if level.parent is not None:
            coarse = self.levels[depth+1]
            if self.lines:
                _launch_kernel(_restrict_lines, dim=coarse.n, device=self.device, record_tape=False,
                               inputs=[x, level.adj, level.weights, level.red_children, coarse.b])
            else:
                coarse.b.zero_()
                if level.red.size:
                    _launch_kernel(_restrict, dim=level.red.size, device=self.device, record_tape=False,
                                   inputs=[x, level.adj, level.weights, level.diag, level.b,
                                           level.red, level.parent, coarse.b])
            self._cycle(depth+1)
            if level.red.size:
                _launch_kernel(_prolong, dim=level.red.size, device=self.device, record_tape=False,
                               inputs=[x, level.parent, coarse.x, self.coarse_gain, level.red])
            self._smooth(level, level.black, x)
        else:
            # Palindromic R,B,...,B,R also on the coarsest level.
            for _ in range(6):
                self._smooth(level, level.red, x)
                self._smooth(level, level.black, x)
        self._smooth(level, level.red, x)

    def enqueue_apply(self, *, vector, out, diagonal, free, rows, slots):
        level = self.levels[0]
        _launch_kernel(_unscale, dim=level.n, device=self.device, record_tape=False,
                  inputs=[vector, self.rows, diagonal, level.b, out])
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
        buffers = [self.rows, self.slots, self.invalid, self.newton_restraint,
                   self.action_links, self.action_slopes]
        for level in self.levels:
            buffers.extend(vars(level).values())
        # A transposed view's capacity can be its first-axis span only.
        return sum(x.size*(4 if x.dtype == wp.int32 else 8)
                   for x in buffers if isinstance(x, wp.array))

    def close(self):
        self.levels.clear()
        self.action_links = self.action_slopes = self.action_views = None
        self.rows = self.slots = self.invalid = self.cg = self.restraint = self.newton_restraint = None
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
    hierarchy_bytes = 0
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
    if w.has_head_dependent_boundary:
        compact_bytes += 8*w.n  # Newton diagonal
    dense_bytes = w.n*(200 + basis)
    return dense_bytes - compact_bytes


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
        if controls != NPF662KCycleControls(levels=controls.levels, use_cuda_graph=controls.use_cuda_graph):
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
        mg = w.multigrid = PackedHierarchy(w, controls)
        # Keep the layout decision independent of the optional exact face cache.
        # Its six int32 links and fourteen FP64 coefficients cost 136 bytes per free row.
        mg.cache_arnoldi = mg.lines and _packed_saving(w, controls) > 136*w.free_count
    w.device_arnoldi = True
    # CPU graph recording has a fixed cost. Amortize it only when the
    # hierarchy survives a forcing update. CUDA retains its first-solve graph.
    w.fgmres_graphs = controls.use_cuda_graph and (not w.cpu or reused)
    # FGMRES remains the CUDA method until a device PCG wins a hardware trial.
    # Only select PCG on the grounded symmetric physical equation.
    mg.use_cg = (method is None and w.cpu and w._component_layout_static and not w.has_vertical_links
                 and not w.has_head_dependent_boundary and w.linear_diagonal is None)
    return mg, reused
