# SPDX-License-Identifier: AGPL-3.0-or-later
"""Three-layer packed NPF columns with the same free footprint in every layer.

The parallel kernels use the existing direction-major face tables and DIS
ordering. The serial CPU executor caches one stencil per column and keeps
the three corrections together between the two colour sweeps.
"""
import numpy as np
import warp as wp

if wp.config.cpu_compiler_flags is None:
    wp.set_module_options({"cpu_compiler_flags": "-march=native -vectorize-loops -vectorize-slp"})

I = wp.array(dtype=wp.int32)
F = wp.array(dtype=wp.float64)
Links = wp.array2d(dtype=wp.int32)
Weights = wp.array2d(dtype=wp.float64)
RowWeights = wp.types.vector(length=6, dtype=wp.float64)
Column = wp.types.vector(length=5, dtype=wp.int32)
Columns = wp.array(dtype=Column)
Values = wp.array(dtype=wp.vec3d)


@wp.struct
class Thomas:
    inv: wp.vec3d
    above: wp.vec2d
    below: wp.vec2d


@wp.struct
class Stencil:
    xp: wp.vec3d
    yp: wp.vec3d
    xm: wp.vec3d
    ym: wp.vec3d
    vertical: Thomas


@wp.func
def _solve(b: wp.vec3d, h: wp.vec3d, f: Thomas, zero: int):
    # Match _solve_lines exactly. In particular add the vertical contribution
    # before the horizontal one, even on the downward pass.
    u = b[0] + wp.float64(0.)
    if zero == 0:
        u += h[0]
    u *= f.inv[0]
    v = b[1] + f.above[0]*u
    if zero == 0:
        v += h[1]
    v *= f.inv[1]
    t = b[2] + f.above[1]*v
    if zero == 0:
        t += h[2]
    t *= f.inv[2]
    v += f.below[1]*t
    return wp.vec3d(u + f.below[0]*v, v, t)


@wp.func
def _product(c: wp.vec3d, x: wp.vec3d):
    return wp.vec3d(c[0]*x[0], c[1]*x[1], c[2]*x[2])


@wp.func
def _load(x: F, i: int, n: int):
    return wp.vec3d(x[i], x[i+n], x[i+2*n])


@wp.func
def _face(x: F, adj: Links, w: Weights, i: int, d: int, n: int):
    c = wp.vec3d(w[i, d], w[i+n, d], w[i+2*n, d])
    return _product(c, _load(x, adj[i, d], n))


@wp.kernel(enable_backward=False)
def solve_planes(ids: I, adj: Links, w: Weights, inv: F, below: F, b: F, x: F, n: int, zero: int):
    # One lane owns a complete column. Its two lower neighbours have
    # identical horizontal links shifted by one and two packed planes.
    i = ids[3*wp.tid()]
    h = wp.vec3d()
    if zero == 0:
        h = (_face(x, adj, w, i, 0, n) + _face(x, adj, w, i, 1, n)
             + _face(x, adj, w, i, 3, n) + _face(x, adj, w, i, 4, n))
    f = Thomas(_load(inv, i, n), wp.vec2d(w[i+n, 5], w[i+2*n, 5]), wp.vec2d(below[i], below[i+n]))
    v = _solve(_load(b, i, n), h, f, zero)
    x[i] = v[0]
    x[i+n] = v[1]
    x[i+2*n] = v[2]


def buffers(adj, order, other, device):
    """Cache just the four horizontal links and row ID of each top cell."""
    top = order[::3]
    links = np.column_stack((adj[top][:, [0, 1, 3, 4]], top)).astype(np.int32)
    if other.size:
        # Missing faces have zero weight. Read them from the opposite
        # colour, which has already been written, even on the first sweep.
        neighbours = links[:, :4]
        neighbours[neighbours == top[:, None]] = other[0]
    return wp.array(links, device=device, dtype=Column), wp.empty(top.size, device=device, dtype=Stencil)


@wp.kernel(enable_backward=False)
def factor_columns(links: Columns, w: wp.array(dtype=RowWeights), diag: F, inv: F, below: F,
                 factors: wp.array(dtype=Stencil), invalid: I, n: int):
    if invalid[0] != 0:
        return
    for k in range(links.shape[0]):
        i = links[k][4]
        a = w[i]
        b = w[i+n]
        c = w[i+2*n]
        # The first pivot has no predecessor. Both fine and aggregate
        # assembly already validated it and wrote its reciprocal to inv.
        first = inv[i]
        below_top = a[2]*first
        pivot = diag[i+n] - b[5]*below_top
        if pivot <= wp.float64(0.) or not wp.isfinite(pivot):
            wp.atomic_add(invalid, 0, 1)
            continue
        middle = wp.float64(1.) / pivot
        below_middle = b[2]*middle
        pivot = diag[i+2*n] - c[5]*below_middle
        if pivot <= wp.float64(0.) or not wp.isfinite(pivot):
            wp.atomic_add(invalid, 0, 1)
            continue
        last = wp.float64(1.) / pivot
        inv[i+n] = middle
        inv[i+2*n] = last
        below[i] = below_top
        below[i+n] = below_middle
        below[i+2*n] = wp.float64(0.)
        vertical = Thomas(wp.vec3d(first, middle, last), wp.vec2d(b[5], c[5]), wp.vec2d(below_top, below_middle))
        factors[k] = Stencil(wp.vec3d(a[0], b[0], c[0]), wp.vec3d(a[1], b[1], c[1]),
                             wp.vec3d(a[3], b[3], c[3]), wp.vec3d(a[4], b[4], c[4]), vertical)


@wp.func
def _horizontal(x: Values, a: Column, f: Stencil):
    return (_product(f.xp, x[a[0]]) + _product(f.yp, x[a[1]])
            + _product(f.xm, x[a[2]]) + _product(f.ym, x[a[3]]))


@wp.kernel(enable_backward=False)
def sweep_columns(links: Columns, factors: wp.array(dtype=Stencil), b: F, x: Values, zero: int):
    for k in range(links.shape[0]):
        a = links[k]
        f = factors[k]
        h = wp.vec3d()
        if zero == 0:
            h = _horizontal(x, a, f)
        i = a[4]
        x[i] = _solve(_load(b, i, x.shape[0]), h, f.vertical, zero)


@wp.kernel(enable_backward=False)
def restrict_columns(x: Values, links: Columns, factors: wp.array(dtype=Stencil), children: Links, out: F):
    n = children.shape[1]
    for p in range(n):
        h = wp.vec3d()
        for slot in range(2):
            i = children[slot, p]
            if i >= 0:
                h += _horizontal(x, links[i], factors[i])
        out[p] = h[0]
        out[p+n] = h[1]
        out[p+2*n] = h[2]


@wp.kernel(enable_backward=False)
def prolong_columns(x: Values, parent: I, correction: Values, gain: wp.float64, red: Columns):
    for k in range(red.shape[0]):
        i = red[k][4]
        x[i] += gain*correction[parent[i]]


@wp.kernel(enable_backward=False)
def export_columns(x: Values, out: F):
    n = x.shape[0]
    for i in range(n):
        v = x[i]
        out[i] = v[0]
        out[i+n] = v[1]
        out[i+2*n] = v[2]
