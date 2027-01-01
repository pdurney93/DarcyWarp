# SPDX-License-Identifier: AGPL-3.0-or-later
"""MF6 kinematic waves on Warp. Each work item owns an IVERTCON chain.

Wave 1 is at the water table. A wave stores depth, moisture, flux and
speed. Committed waves are immutable throughout the groundwater solve.
"""

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE._rust.dispatch import launch as _launch_kernel

from .uzf6 import Uzf6State, _chains

wp.set_module_options({"enable_backward": False})
F = wp.float64
Wave = wp.vec4d
Waves = wp.array2d(dtype=Wave)


@wp.struct
class Soil:
    residual: F
    saturated: F
    exponent: F
    conductivity: F


@wp.struct
class Columns:
    offsets: wp.array(dtype=int)
    order: wp.array(dtype=int)
    cell: wp.array(dtype=int)
    active: wp.array(dtype=int)
    land: wp.array(dtype=int)
    below: wp.array(dtype=int)
    soil: wp.array(dtype=Wave)
    # top, bottom, area, depression, initial water content
    geometry: wp.array2d(dtype=F)
    # FINF, PET, EXTDP, EXTWC, HA, HROOT, ROOTACT
    forcing: wp.array2d(dtype=F)
    old: Waves
    scratch: Waves
    backup: Waves
    old_count: wp.array(dtype=int)
    history: wp.array(dtype=Wave)
    count: wp.array(dtype=int)
    report: wp.array2d(dtype=F)
    supply: wp.array(dtype=F)
    failed: wp.array(dtype=int)
    cap: int
    trail: int
    steady: int
    reset: int
    seep: int
    et: int
    gwet: int
    dt: F
    depth_eps: F
    flux_eps: F


@wp.func
def _flux(s: Soil, theta: F):
    ratio = wp.max(F(0), theta - s.residual) * (F(1) / (s.saturated - s.residual))
    return s.conductivity * wp.pow(ratio, s.exponent)


@wp.func
def _speed(s: Soil, a: Wave, b: Wave):
    diff = b[1] - a[1]
    q = b[2]
    if wp.abs(q - a[2]) < F(1.0e-15):
        q = a[2] + F(1.0e-15)
    v = F(0)
    if wp.abs(diff) < F(1.0e-30):
        inv = F(1) / (s.saturated - s.residual)
        hold = wp.max(_flux(s, a[1]) / s.conductivity, F(1.0e-30))
        v = s.exponent * s.conductivity * inv * wp.pow(hold, s.exponent - F(1))
    else:
        v = (q - a[2]) / diff
    return wp.max(v, F(1.0e-30))


@wp.func
def _storage(w: Waves, i: int, n: int, depth: F, residual: F):
    limit = wp.min(depth, w[i, 1][0])
    mass = F(0)
    for j in range(1, n):
        end = wp.min(limit, w[i, j + 1][0])
        mass += (w[i, j][1] - residual) * (limit - end)
        limit = end
    return mass + (w[i, n][1] - residual) * limit


@wp.func
def _advance(d: Columns, i: int, s: Soil, count: int, depth: F, old_depth: F, rate: F):
    # Initial front on a falling water table.
    w = d.scratch
    n = count
    if depth - old_depth > d.depth_eps:
        first = w[i, 1]
        if wp.abs(first[1] - s.residual) > F(1.0e-6):
            for j in range(n, 0, -1):
                w[i, j + 1] = w[i, j]
            if first[0] < F(1.0e-30):
                first[0] = F(d.trail + 2) * F(1.0e-6)
            first[3] = F(0)
            if first[1] > s.residual:
                first[3] = first[2] / (first[1] - s.residual)
            w[i, 2] = first
            n += 1
            first = Wave(F(0), s.residual, F(0), F(0))
        first[0] = depth
        w[i, 1] = first
    change = rate - w[i, n][2]
    if n >= d.cap or (wp.abs(change) > d.flux_eps and n + 1 >= d.cap):
        wp.atomic_max(d.failed, 0, 1)
        return F(0), n
    if wp.abs(change) > d.flux_eps:
        q = rate
        if q < F(1.0e-30):
            q = F(0)
        moisture = (
            wp.pow(q / s.conductivity, F(1) / s.exponent) * (s.saturated - s.residual)
            + s.residual
        )
        a = w[i, n]
        if change < -d.flux_eps and a[1] - moisture > F(1.0e-9):
            if n + d.trail >= d.cap or d.trail < 2:
                wp.atomic_max(d.failed, 0, 1)
                return F(0), n
            delta = (a[1] - moisture) / (F(d.trail * (d.trail + 1)) * F(0.5) - F(1))
            for k in range(d.trail):
                theta = a[1] - F(k + 1) * delta
                pos = a[0] - F(1.0e-9)
                if k == 0:
                    theta = a[1] - F(1.0e-9)
                    pos = F(d.trail + 1) * F(1.0e-9)
                theta = wp.max(theta, s.residual + F(1.0e-9))
                b = Wave(pos, theta, _flux(s, theta), F(0))
                b[3] = _speed(s, b, a)
                w[i, n + k + 1] = b
                a = b
            n += d.trail
        else:
            b = Wave(F(0), moisture, q, F(0))
            if change < -d.flux_eps:
                b[2] = _flux(s, w[i, n + 1][1])
                b[3] = _speed(s, b, a)
            else:
                b[3] = _speed(s, a, b)
            n += 1
            w[i, n] = b
    elapsed = F(0)
    total = F(0)
    # Each event removes a front or finishes the step. Scanning in
    # reverse preserves the MF6 tie break without a separate time array.
    while n > 1 and (elapsed == F(0) or d.dt - elapsed > F(1.0e-6)):
        remaining = d.dt - elapsed
        shortest = remaining
        hit = int(0)  # noqa: UP018, RUF046
        for j in range(n, 2, -1):
            delta_v = w[i, j - 1][3] - w[i, j][3]
            if wp.abs(delta_v) > F(1.0e-30):
                when = (w[i, j][0] - w[i, j - 1][0]) / delta_v
                if when >= F(1.0e-30) and shortest - when > F(-1.0e-9):
                    hit = j
                    shortest = when
        bottom = F(1.0e20)
        if w[i, 2][3] > F(0):
            bottom = (w[i, 1][0] - w[i, 2][0]) / wp.max(w[i, 2][3], F(1.0e-15))
            if bottom < F(0):
                bottom = F(1.0e-12)
        if bottom < shortest and elapsed + bottom < d.dt:
            hit = int(2)  # noqa: UP018, RUF046
            shortest = bottom
        elif hit == 0 or (shortest >= F(1.0e-7) and elapsed + shortest >= d.dt):
            shortest = remaining
            hit = int(0)  # noqa: UP018, RUF046
        end = elapsed + shortest
        if hit == 0:
            end = d.dt
        total += w[i, 1][2] * (end - elapsed)
        elapsed = end
        for j in range(2, n + 1):
            a = w[i, j]
            a[0] += a[3] * shortest
            w[i, j] = a
        if hit == 0:
            break
        b = w[i, hit]
        b[3] = F(0)
        if hit > 2:
            b[3] = _speed(s, w[i, hit - 2], b)
        w[i, hit - 1] = b
        for j in range(hit, n):
            w[i, j] = w[i, j + 1]
        n -= 1
    if n == 1:
        total += (d.dt - elapsed) * w[i, 1][2]
    return total, n


@wp.func
def _uptake(d: Columns, i: int, s: Soil, count: int, root_depth: F, ext: F, pet: F):
    if root_depth < F(1.0e-7) or ext <= F(0):
        return F(0), count
    potential = d.forcing[i, 6] * pet * root_depth / ext
    loss = d.dt * potential / ext
    if d.et == 1:
        loss = d.dt * pet / ext
    w = d.scratch
    before = _storage(w, i, count, w[i, 1][0], s.residual)
    if loss < F(1.0e-10) or before < F(1.0e-4):
        return F(0), count
    for j in range(1, count + 1):
        d.backup[i, j] = w[i, j]
    floor = d.forcing[i, 3]
    if floor - s.residual < F(1.0e-6):
        floor = s.residual + F(1.0e-7)
    factor = F(1)
    for k in range(101):
        n = count
        first = int(1)  # noqa: UP018, RUF046
        if w[i, 1][0] - root_depth > F(1.0e-7) or (n == 1 and w[i, 1][0] > root_depth):
            if w[i, n][0] > root_depth:
                first = n + 1
                if w[i, n][1] > floor:
                    a = w[i, n]
                    a[0] = root_depth
                    w[i, n + 1] = a
                    n += 1
            else:
                first = int(2)  # noqa: UP018, RUF046
                while first < n and w[i, first][0] > root_depth:
                    first += 1
                if w[i, first][1] > floor:
                    if wp.abs(w[i, first][0] - root_depth) > F(1.0e-5):
                        for j in range(n, first - 2, -1):
                            w[i, j + 1] = w[i, j]
                        a = w[i, first]
                        a[0] = root_depth
                        w[i, first] = a
                        n += 1
                else:
                    while first < n and w[i, first][1] <= floor:
                        first += 1
        if n > d.cap:
            wp.atomic_max(d.failed, 0, 1)
            return F(0), count
        for j in range(first, n + 1):
            a = w[i, j]
            if d.et == 2:
                sat = (a[1] - s.residual) / (s.saturated - s.residual)
                capillary = F(-1.0e-6)
                if sat > F(1.0e-15):
                    capillary = d.forcing[i, 4] * wp.pow(
                        sat, (F(3) - s.exponent) * F(0.5)
                    )
                    if a[1] - s.saturated >= F(1.0e-15):
                        capillary = F(0)
                loss = wp.max(factor * a[2] * (capillary - d.forcing[i, 5]), F(0))
            if a[1] > floor:
                a[1] = wp.max(floor, a[1] - loss)
                a[2] = _flux(s, a[1])
                if j > 1:
                    b = w[i, j - 1]
                    b[2] = _flux(s, b[1])
                    a[3] = _speed(s, b, a)
                w[i, j] = a
        pos = int(1)  # noqa: UP018, RUF046
        while pos < n:
            if wp.abs(w[i, pos][1] - w[i, pos + 1][1]) < F(1.0e-6):
                for j in range(pos + 1, n):
                    w[i, j] = w[i, j + 1]
                n -= 1
            else:
                pos += 1
        actual = before - _storage(w, i, n, w[i, 1][0], s.residual)
        rate = actual / d.dt
        if actual >= F(0) and (d.et == 1 or potential - rate >= F(-1.0e-15)):
            return actual, n
        for j in range(1, count + 1):
            w[i, j] = d.backup[i, j]
        if d.et == 1:
            break
        if (
            rate > F(0)
            and potential > F(0)
            and wp.abs(rate - potential) > F(1.0e-5) * potential
        ):
            factor /= rate / potential
    return F(0), count


@wp.func
def _finish(d: Columns, i: int, s: Soil, count: int, depth: F, old: F):
    # Discard submerged waves only after accounting for the released water.
    w = d.scratch
    n = count
    if wp.max(depth, old) <= F(1.0e-15):
        w[i, 1] = Wave(w[i, 1][0], s.residual, F(0), w[i, 1][3])
    elif d.steady != 0:
        initial = d.geometry[i, 4]
        w[i, 1] = Wave(depth, initial, _flux(s, initial), depth)
        n = 1
    elif depth <= F(0):
        w[i, 1] = Wave(F(0), s.residual, F(0), F(0))
        n = 1
    elif old - depth > F(1.0e-30):
        k = int(1)  # noqa: UP018, RUF046
        while k < n and w[i, k + 1][0] - depth >= F(-1.0e-30):
            k += 1
        w[i, 1] = Wave(depth, w[i, k][1], w[i, k][2], F(0))
        for j in range(k + 1, n + 1):
            w[i, j - k + 1] = w[i, j]
        n = n - k + 1
    return n


@wp.func
def _smooth(x: F, width: F):
    f = wp.clamp(x / wp.max(width, F(2.220446049250313e-16)), F(0), F(1))
    return f * f * (F(3) - F(2) * f)


@wp.func
def _cell(d: Columns, i: int, h: F, landtop: F, input_rate: F, pet: F, publish: bool):
    zero = F(0)
    s = Soil()
    s.residual = d.soil[i][0]
    s.saturated = d.soil[i][1]
    s.exponent = d.soil[i][2]
    s.conductivity = d.soil[i][3]
    top = d.geometry[i, 0]
    bottom = d.geometry[i, 1]
    area = d.geometry[i, 2]
    depress = d.geometry[i, 3]
    depth = top - wp.clamp(h, bottom, top)
    old = top - d.history[i][0]
    n = d.old_count[i]
    w = d.scratch
    for j in range(1, n + 2):
        w[i, j] = d.old[i, j]
    if d.active[i] == 0:
        if publish:
            d.count[i] = n
            d.report[i, 0] = d.history[i][1]
            d.report[i, 11] = d.history[i][0]
        return wp.vec3d(zero)
    if d.reset != 0:
        n = 1
        theta = s.residual
        if old > zero:
            theta = d.geometry[i, 4]
        w[i, 1] = Wave(old, theta, _flux(s, theta), zero)
    ext = d.forcing[i, 2]
    roots = wp.clamp(top - (landtop - ext), zero, top - bottom)
    if roots > F(1.0e-7) and ext < F(1.0e-7):
        ext = roots
    rate = wp.min(input_rate, s.conductivity)
    seep = zero
    applied = zero
    if d.land[i] != 0:
        applied = input_rate * area
        rate *= wp.min(
            F(1), F(1) - (depress - wp.max(top - h, F(2.220446049250313e-16))) / depress
        )
        if d.seep != 0 and h > top:
            x = (h - top) / depress
            f = wp.min(x, F(1))
            seep = f * f * (F(2) - f) * area * s.conductivity * x
    reject = (input_rate - rate) * area
    recharge = rate * d.dt
    et = zero
    downward = zero
    below = d.below[i]
    if wp.max(depth, old) > F(1.0e-15) and d.steady == 0:
        recharge, n = _advance(d, i, s, n, depth, old, rate)
        if d.et > 0:
            et, n = _uptake(d, i, s, n, roots, ext, pet)
        if old - depth > F(1.0e-30):
            recharge += _storage(w, i, n, old, s.residual) - _storage(
                w, i, n, depth, s.residual
            )
        if below >= 0:  # noqa: SIM102 - guard the device index
            if d.active[below] != 0:
                scale = _smooth(h - (bottom - F(1.0e-5)), F(1.0e-5))
                downward = (F(1) - scale) * recharge / d.dt
                excess = downward - d.soil[below][3]
                if excess < F(1.0e-14):
                    excess = zero
                downward -= excess
                recharge = scale * recharge + excess * d.dt
    gwet = zero
    if d.gwet > 0 and h >= bottom and ext >= F(1.0e-6):
        potential = wp.max(pet - et / d.dt, zero)
        z = wp.max(h - (landtop - ext), zero)
        if d.gwet == 1:
            availability = _smooth(wp.min(z, top - bottom), F(1.0e-4) * ext)
            if h >= landtop:
                gwet = potential * availability * area
            elif z > zero:
                gwet = (
                    (potential - potential * landtop / ext) * availability
                    + potential / ext * availability * h
                ) * area
        else:
            gwet = potential * _smooth(z, F(0.001) * ext) * area
    pet_remaining = zero
    if d.et > 0 and below >= 0:
        z = d.geometry[below, 0] - (landtop - d.forcing[below, 2])
        if z > F(0.001):
            pet_remaining = wp.max(zero, pet - et / d.dt - gwet / area)
    q = recharge * area / d.dt
    out = gwet + seep - q
    if publish:
        n = _finish(d, i, s, n, depth, old)
        d.count[i] = n
        volume = _storage(w, i, n, depth, s.residual)
        moisture = zero
        if depth > zero:
            moisture = volume / depth + s.residual
        d.report[i, 0] = moisture
        d.report[i, 1] = applied
        d.report[i, 2] = rate * area
        d.report[i, 3] = reject
        d.report[i, 4] = downward * area
        d.report[i, 5] = q
        d.report[i, 6] = et * area / d.dt
        d.report[i, 7] = gwet
        d.report[i, 8] = seep
        d.report[i, 9] = volume * area
        if d.steady == 0:
            d.report[i, 10] = (
                (volume - old * (d.history[i][1] - s.residual)) * area / d.dt
            )
        d.report[i, 11] = top - depth
        d.report[i, 12] = out
        d.supply[i] = reject + seep
    return wp.vec3d(out, downward, pet_remaining)


@wp.kernel
def _column(
    d: Columns,
    head: wp.array(dtype=F),
    cells: wp.array(dtype=Wave),
    cross_offsets: wp.array(dtype=int),
    cross: wp.array(dtype=F),
    tangent: bool,
):
    c = wp.tid()
    start = d.offsets[c]
    end = d.offsets[c + 1]
    root = d.order[start]
    land = d.history[root][2]
    rate = F(0)
    pet = F(0)
    if d.land[root] != 0:
        land = d.geometry[root, 0]
        rate = d.forcing[root, 0]
        pet = d.forcing[root, 1]
    for k in range(start, end):
        i = d.order[k]
        d.report[i, 13] = rate
        d.report[i, 14] = pet
        result = _cell(d, i, head[d.cell[i]], land, rate, pet, True)
        rate = result[1]
        pet = result[2]
    if tangent:
        for k in range(start, end):
            i = d.order[k]
            if d.active[i] != 0:
                cell = d.cell[i]
                h = head[cell]
                step = F(1.0e-6)
                centered = d.below[i] >= 0 and wp.abs(h - d.geometry[i, 1]) <= F(2.0e-5)
                if centered:
                    step = F(1.0e-9)
                rate = d.report[i, 13]
                pet = d.report[i, 14]
                back_rate = rate
                back_pet = pet
                for m in range(k, end):
                    j = d.order[m]
                    delta = F(0)
                    if k == m:
                        delta = step
                    x = head[d.cell[j]]
                    forward = _cell(d, j, x + delta, land, rate, pet, False)
                    rate = forward[1]
                    pet = forward[2]
                    q = d.report[j, 12]
                    slope = (forward[0] - q) / step
                    if centered:
                        back = _cell(d, j, x - delta, land, back_rate, back_pet, False)
                        back_rate = back[1]
                        back_pet = back[2]
                        slope = (forward[0] - back[0]) / (F(2) * step)
                    if k == m:
                        # The smoother needs a positive diagonal even when
                        # water released by a rising front exceeds storage.
                        # Keep the negative part in the exact Krylov action.
                        cross[cross.shape[0] - d.cell.shape[0] + i] = wp.min(
                            F(0), slope
                        )
                        wp.atomic_add(
                            cells,
                            cell,
                            Wave(
                                q,
                                wp.max(F(0), slope),
                                wp.max(F(0), -q),
                                wp.max(F(0), q),
                            ),
                        )
                    else:
                        cross[cross_offsets[k] + m - k - 1] = slope


@wp.kernel
def _product(
    pairs: wp.array(dtype=wp.vec2i),
    terms: wp.array(dtype=F),
    x: wp.array(dtype=F),
    out: wp.array(dtype=F),
    slots: wp.array(dtype=int),
    scale: wp.array(dtype=F),
    compact: bool,
    alpha: F,
):
    k = wp.tid()
    i = pairs[k][0]
    if i < 0:
        return
    j = pairs[k][1]
    multiplier = alpha * terms[k] / scale[i]
    if compact:
        i = slots[i]
        j = slots[j]
    wp.atomic_add(out, i, multiplier * x[j])


@wp.kernel
def wetting_upper(
    d: Columns,
    response: wp.array(dtype=F),
    offset: int,
    head: wp.array(dtype=F),
    residual: wp.array(dtype=F),
    delta: wp.array(dtype=F),
    tangent: wp.array(dtype=F),
    left: wp.array2d(dtype=int),
    right: wp.array2d(dtype=int),
    conductance: wp.array2d(dtype=F),
    upper: wp.array(dtype=F),
):
    k = wp.tid()
    if d.active[k] == 0:
        return
    i = d.cell[k]
    if residual[i] <= F(0) or delta[i] >= F(0) or head[i] >= d.geometry[k, 0]:
        return
    diag = tangent[i] + response[offset + k]
    for axis in range(3):
        j = left[i, axis]
        if j >= 0:
            diag += conductance[j, axis]
        if right[i, axis] >= 0:
            diag += conductance[i, axis]
    if diag < F(0):
        wp.atomic_max(upper, i, d.geometry[k, 0])


@wp.kernel
def wetting_midpoint(
    lower: wp.array(dtype=F),
    upper: wp.array(dtype=F),
    residual: wp.array(dtype=F),
    trial: wp.array(dtype=F),
):
    i = wp.tid()
    if upper[i] > lower[i]:
        if residual[i] < F(0):
            upper[i] = trial[i]
        else:
            lower[i] = trial[i]
        trial[i] = F(0.5) * (lower[i] + upper[i])


@wp.kernel
def seed_saturated(d: Columns, guess: wp.array(dtype=F)):
    i = wp.tid()
    if d.active[i] != 0:
        wp.atomic_max(guess, d.cell[i], d.geometry[i, 0])


@wp.kernel
def seed_unsaturated(d: Columns, guess: wp.array(dtype=F)):
    i = wp.tid()
    if d.active[i] != 0:
        depth = wp.max(d.geometry[i, 3], d.forcing[i, 2])
        wp.atomic_min(guess, d.cell[i], d.geometry[i, 0] - depth)


@wp.kernel
def _check_wave_endpoint(d: Columns, history: wp.array(dtype=Wave)):
    """Fold live wave checks and counts into the existing diagnostic transfer."""
    i = wp.tid()
    n = d.count[i]
    invalid = d.failed[0]
    if n < 1 or n > d.cap:
        invalid = 1
    else:
        for j in range(1, n + 2):
            wave = d.scratch[i, j]
            for k in range(4):
                if not wp.isfinite(wave[k]):
                    invalid = 1
    land = d.history[i][2]
    pet = d.history[i][3]
    if d.land[i] != 0:
        land = d.geometry[i, 0]
        pet = d.forcing[i, 1]
    history[i] = Wave(d.report[i, 11], d.report[i, 0], land, pet)
    d.report[i, 13] = F(n)
    d.report[i, 14] = F(invalid)


class ResidentWaves:
    """Private importer state. Only audits and checkpoints need host wave rows."""

    def __init__(self, columns, report):
        self.waves = columns.data.scratch
        self.history = columns.next_history
        self.count = columns.data.count
        self.wave_capacity = columns.data.cap
        self.nwav = report[:, 13].astype(np.int64)
        self.watabold = report[:, 11].copy()
        self.wcold = report[:, 0].copy()
        self.landtop = columns.landtop
        self.petmax = columns.petmax
        self.residual = columns.residual

    def snapshot(self, capacity=None):
        source = self.waves.numpy()
        width = self.wave_capacity + 8
        result_width = width if capacity is None else capacity + 8
        # Waves are one-based. Preserve the trailing work slot for the
        # next front and initialise slot zero like initial_uzf6_state.
        live = np.arange(1, width)[None, :] <= self.nwav[:, None] + 1
        arrays = []
        for j in range(4):
            values = np.zeros((len(self.nwav), result_width))
            if j == 1:
                values[:] = self.residual[:, None]
            np.copyto(values[:, 1:width], source[:, 1:, j], where=live)
            arrays.append(values)
        return Uzf6State(
            *arrays,
            self.nwav.copy(),
            self.watabold.copy(),
            self.wcold.copy(),
            self.landtop.copy(),
            self.petmax.copy(),
        )


class DeviceUzf:
    def __init__(self, pkg, case, device, previous=None):
        st, f, state = pkg.static, pkg.forcing, pkg.state
        self.device = device
        self.state = state
        self.residual = st.thtr
        self.landtop = state.landtop.copy()
        self.petmax = state.petmax.copy()
        active = (case.active.ravel()[st.cell] != 0) & (
            case.fixed.ravel()[st.cell] == 0
        )

        def ints(values):
            return wp.array(
                np.asarray(values, dtype=np.int32), dtype=int, device=device
            )

        d = Columns()
        # Individual arrays are writable, even inside the frozen package.
        # Snapshot geometry so in-place edits invalidate the device binding.
        self.geometry_key = tuple(
            field.tobytes()
            for field in (
                st.cell,
                st.below,
                st.landflag,
                st.area,
                st.thtr,
                st.thts,
                st.eps,
                st.vks,
                st.celtop,
                st.celbot,
                st.surfdep,
                st.thti,
                active,
            )
        )
        if (
            previous is not None
            and previous.device == device
            and previous.geometry_key == self.geometry_key
        ):
            for key in (
                "offsets",
                "order",
                "cell",
                "active",
                "land",
                "below",
                "soil",
                "geometry",
            ):
                setattr(d, key, getattr(previous.data, key))
            self.chains = previous.chains
            self.roots = previous.roots
            self.adverse_start = previous.adverse_start
            self.cross_offsets = previous.cross_offsets
            self.pairs = previous.pairs
            self.terms = previous.terms
            self.trial = previous.trial
        else:
            if not np.any(st.below >= 0):
                # Flat regional layouts need no path lists or cross derivatives.
                self.chains = st.n
                order = np.arange(st.n, dtype=np.int32)
                starts = np.arange(st.n + 1, dtype=np.int32)
                offsets = np.zeros(st.n, dtype=np.int32)
                self.roots = order
                pairs = []
            else:
                chains = _chains(st.below, st.landflag, st.area)
                self.chains = len(chains)
                order = np.concatenate(chains)
                starts = np.cumsum([0] + list(map(len, chains)))
                pairs = []
                offsets = []
                self.roots = np.empty(st.n, dtype=np.int32)
                for path in chains:
                    for k, i in enumerate(path):
                        self.roots[i] = path[0]
                        offsets.append(len(pairs))
                        for j in path[k + 1 :]:
                            pairs.append(
                                (st.cell[j], st.cell[i])
                                if active[i] and active[j]
                                else (-1, -1)
                            )

            self.adverse_start = len(pairs)
            indices = np.empty((self.adverse_start + st.n, 2), dtype=np.int32)
            if pairs:
                indices[: self.adverse_start] = pairs
            indices[self.adverse_start :] = np.where(active, st.cell, -1)[:, None]

            d.offsets = ints(starts)
            d.order = ints(order)
            d.cell = ints(st.cell)
            d.active = ints(active)
            d.land = ints(st.landflag)
            d.below = ints(st.below)
            d.soil = wp.array(
                np.column_stack([st.thtr, st.thts, st.eps, st.vks]),
                dtype=Wave,
                device=device,
            )
            d.geometry = wp.array(
                np.column_stack([st.celtop, st.celbot, st.area, st.surfdep, st.thti]),
                dtype=F,
                device=device,
            )
            self.cross_offsets = ints(offsets)
            if previous is None:
                self.pairs = wp.array(
                    indices,
                    dtype=wp.vec2i,
                    device=device,
                )
                self.terms = wp.zeros(len(indices), dtype=F, device=device)
                self.trial = wp.zeros_like(self.terms)
            else:
                self.pairs = previous.pairs
                self.pairs.assign(indices)
                self.terms = previous.terms
                self.trial = previous.trial

        land = st.landflag != 0
        self.landtop[land] = st.celtop[land]
        self.petmax[land] = f.pet[land]
        self.landtop = self.landtop[self.roots]
        self.petmax = self.petmax[self.roots]
        d.forcing = wp.array(
            np.column_stack(
                [f.finf, f.pet, f.extdp, f.extwc, f.ha, f.hroot, f.rootact]
            ),
            dtype=F,
            device=device,
        )
        if isinstance(state, ResidentWaves):
            d.old = state.waves
            d.old_count = state.count
            shape = (st.n, st.capacity + 8)
            # A failed trial may be revisited with exactly the same old
            # plane. Only recycle the buffer that does not own that state.
            scratch = None
            if previous is not None:
                for candidate in (previous.data.old, previous.data.scratch):
                    if candidate.ptr != d.old.ptr and candidate.shape == shape:
                        scratch = candidate
                        break
            d.scratch = (
                scratch
                if scratch is not None
                else wp.zeros(shape, dtype=Wave, device=device)
            )
        else:
            d.old = wp.array(
                np.stack([state.dp, state.th, state.fl, state.sp], axis=2),
                dtype=Wave,
                device=device,
            )
            d.scratch = wp.clone(d.old)
            d.old_count = ints(state.nwav)
        if (
            f.ietflag
            and previous is not None
            and previous.data.backup.shape == d.scratch.shape
        ):
            d.backup = previous.data.backup
        elif f.ietflag:
            d.backup = wp.empty_like(d.scratch)
        else:
            d.backup = wp.empty((0, 0), dtype=Wave, device=device)
        if isinstance(state, ResidentWaves):
            d.history = state.history
        else:
            d.history = wp.array(
                np.column_stack(
                    [state.watabold, state.wcold, state.landtop, state.petmax]
                ),
                dtype=Wave,
                device=device,
            )
        d.count = wp.empty_like(d.old_count)
        d.report = wp.zeros((st.n, 15), dtype=F, device=device)
        d.supply = wp.zeros(st.n, dtype=F, device=device)
        self.failed = wp.zeros(1, dtype=int, device=device)
        d.failed = self.failed
        d.cap = st.capacity
        d.trail = st.ntrail
        d.steady = int(f.steady)
        d.reset = int(f.reset_waves)
        d.seep = f.iseepflag
        d.et = f.ietflag
        d.gwet = f.igwetflag
        d.dt = f.dt
        d.depth_eps = f.feps1
        d.flux_eps = f.feps2
        self.data = d

    def evaluate(self, head, cells, trial=False, tangent=True):
        self.failed.zero_()
        _launch_kernel(
            _column,
            dim=self.chains,
            inputs=[
                self.data,
                head,
                cells,
                self.cross_offsets,
                self.trial if trial else self.terms,
                tangent,
            ],
            device=self.device,
        )

    def action(self, vector, out, slots, scale, compact, alpha):
        if self.terms.size:
            _launch_kernel(
                _product,
                dim=self.terms.size,
                inputs=[
                    self.pairs,
                    self.terms,
                    vector,
                    out,
                    slots,
                    scale,
                    compact,
                    alpha,
                ],
                device=self.device,
            )

    def endpoint(self, head, cells, *, resident=False):
        self.evaluate(head, cells, tangent=False)
        if resident:
            self.next_history = wp.empty_like(self.data.history)
            _launch_kernel(
                _check_wave_endpoint,
                dim=self.data.cell.size,
                inputs=[self.data, self.next_history],
                device=self.device,
            )
            result = self.data.report.numpy().copy()
            if np.any(result[:, 14]) or not np.isfinite(result).all():
                raise RuntimeError("Invalid UZF wave endpoint")
            state = ResidentWaves(self, result)
        else:
            if self.failed.numpy()[0]:
                raise RuntimeError("UZF wave capacity exhausted")
            result = self.data.report.numpy().copy()
            waves = self.data.scratch.numpy()
            if not np.isfinite(result).all() or not np.isfinite(waves).all():
                raise RuntimeError("Nonfinite UZF state")
            state = Uzf6State(
                *(waves[:, :, j].copy() for j in range(4)),
                self.data.count.numpy().astype(np.int64),
                result[:, 11].copy(),
                result[:, 0].copy(),
                self.landtop,
                self.petmax,
            )
        names = (
            "next_wcold",
            "applied",
            "infiltration",
            "rejected",
            "percolation",
            "recharge",
            "uzet",
            "gwet",
            "gwd",
            "storage_volume",
            "qsto",
            "watab",
            "outflow_gw",
        )
        return state, {"uzf_" + key: result[:, i] for i, key in enumerate(names)}
