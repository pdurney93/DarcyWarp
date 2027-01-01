"""Device stage balance and exchange for acyclic MF6 lakes."""

import numpy as np
import warp as wp


@wp.struct
class Links:
    order: wp.array(dtype=wp.int32)
    send: wp.array(dtype=wp.int32)
    receive: wp.array(dtype=wp.int32)
    from_lake: wp.array(dtype=wp.int32)
    to_lake: wp.array(dtype=wp.int32)
    src: wp.array(dtype=wp.int32)
    dst: wp.array(dtype=wp.int32)


@wp.struct
class LakeData:
    links: Links
    perturbed: wp.array(dtype=wp.float64)
    offsets: wp.array(dtype=wp.int32)
    index: wp.array(dtype=wp.int32)
    geometry: wp.array2d(dtype=wp.float64)
    water: wp.array2d(dtype=wp.float64)
    dt: wp.float64
    transient: int
    iterations: int
    tolerance: wp.float64
    option: int
    table: wp.array2d(dtype=wp.float64)
    ranges: wp.array(dtype=wp.int32)
    outlet: wp.array2d(dtype=wp.float64)
    outflow: wp.array(dtype=wp.float64)
    limit: wp.float64


@wp.func
def _sat(x: wp.float64, bot: wp.float64, top: wp.float64):
    zero = wp.float64(0.0)
    one = wp.float64(1.0)
    eps = wp.float64(1.0e-6)
    if x < bot:
        return zero
    if x >= top:
        return one
    r = (x - bot) / (top - bot)
    a = one / (one - eps)
    if r < eps:
        return a * wp.float64(0.5) * r * r / eps
    if r < one - eps:
        return a * r + wp.float64(0.5) * (one - a)
    return one - a * wp.float64(0.5) * (one - r) * (one - r) / eps


@wp.func
def _exchange(d: LakeData, j: int, stage: wp.float64, h: wp.float64):
    top = d.geometry[j, 0]
    bot = d.geometry[j, 1]
    value = wp.min(top, h)
    if d.option == 1:
        value = wp.max(value, wp.min(top, stage))
    elif d.option == 0:
        value = wp.float64(0.5) * (value + wp.min(top, stage))
    cond = d.geometry[j, 3]
    if d.geometry[j, 4] == wp.float64(0.0):
        cond *= _sat(value, bot, top)
    return cond * (wp.max(h, bot) - wp.max(stage, bot))


@wp.func
def _area_volume(d: LakeData, n: int, stage: wp.float64):
    low = d.ranges[n]
    last = d.ranges[n + 1] - 1
    if last >= low:
        if stage <= d.table[low, 0]:
            return wp.vec2d(d.table[low, 2], d.table[low, 1])
        if stage >= d.table[last, 0]:
            return wp.vec2d(
                d.table[last, 2],
                d.table[last, 1] + (stage - d.table[last, 0]) * d.table[last, 2],
            )
        left = int(low)
        right = int(last)
        while right - left > 1:
            mid = (left + right) // 2
            if stage < d.table[mid, 0]:
                right = mid
            else:
                left = mid
        w = (stage - d.table[left, 0]) / (d.table[right, 0] - d.table[left, 0])
        return wp.vec2d(
            d.table[left, 2] + w * (d.table[right, 2] - d.table[left, 2]),
            d.table[left, 1] + w * (d.table[right, 1] - d.table[left, 1]),
        )
    area = wp.float64(0.0)
    volume = wp.float64(0.0)
    for j in range(d.offsets[n], d.offsets[n + 1]):
        bot = d.geometry[j, 1]
        a = d.geometry[j, 2] * _sat(stage, bot, d.geometry[j, 0])
        area += a
        volume += a * wp.max(stage - bot, wp.float64(0.0))
    return wp.vec2d(area, volume)


@wp.func
def _balance(
    d: LakeData,
    n: int,
    head: wp.array(dtype=wp.float64),
    stage: wp.float64,
    old: wp.float64,
    flow: wp.array(dtype=wp.float64),
    report: wp.array2d(dtype=wp.float64),
    publish: int,
):
    zero = wp.float64(0.0)
    av = _area_volume(d, n, stage)
    rain = d.water[n, 3] * av[0]
    supply = rain + d.water[n, 4] + d.water[n, 5]
    available = supply + old / d.dt
    start = d.offsets[n]
    end = d.offsets[n + 1]
    for j in range(start, end):
        q = zero
        if d.index[j] >= 0:
            q = _exchange(d, j, stage, head[d.index[j]])
        flow[j] = q
        available += wp.max(q, zero)
    leak = wp.float64(0.0)
    for j in range(start, end):
        q = wp.max(flow[j], -available)
        flow[j] = q
        available += wp.min(q, zero)
        leak += q
    withdrawal = -wp.min(d.water[n, 6], available)
    available += withdrawal
    evaporation = -wp.min(d.water[n, 7] * av[0], available)
    storage = zero
    if d.transient != 0 and d.water[n, 0] > zero:
        storage = (old - av[1]) / d.dt
    available += evaporation
    external = wp.float64(0.0)
    routed = wp.float64(0.0)
    for pos in range(d.links.receive[n], d.links.receive[n + 1]):
        routed -= d.outflow[d.links.to_lake[pos]]
    for pos in range(d.links.send[n], d.links.send[n + 1]):
        k = d.links.from_lake[pos]
        target = d.links.dst[k]
        if target < 0 or d.water[wp.max(0, target), 0] != zero:
            value = d.outlet[k, 1]
            depth = wp.max(zero, stage - d.outlet[k, 0])
            if d.limit > zero:
                depth = wp.min(depth, d.limit)
            exponent = d.outlet[k, 2]
            if exponent > zero:
                value *= wp.pow(depth, exponent)
            else:
                value = wp.max(-available, value)
            if publish == 1:
                d.outflow[k] = value
            if publish == 2:
                d.perturbed[k] = value
            if target < 0:
                external += value
            else:
                routed += value
            available += value
    error = supply + evaporation + withdrawal + leak + storage + external + routed
    if publish == 1:
        report[n, 0] = stage
        report[n, 1] = av[1]
        report[n, 2] = storage
        report[n, 3] = rain
        report[n, 4] = evaporation
        report[n, 5] = withdrawal
        report[n, 6] = zero
        if d.water[n, 0] < zero:
            report[n, 6] = -error
        report[n, 7] = error + report[n, 6]
        report[n, 9] = external
    return wp.vec2d(error, av[0])


@wp.kernel
def _solve(
    d: LakeData,
    head: wp.array(dtype=wp.float64),
    flow: wp.array(dtype=wp.float64),
    report: wp.array2d(dtype=wp.float64),
    failed: wp.array(dtype=wp.int32),
    start: int,
    transfer: wp.array(dtype=wp.float64),
):
    n = d.links.order[start + wp.tid()]
    zero = wp.float64(0.0)
    old = _area_volume(d, n, d.water[n, 1])[1]
    stage = wp.max(d.water[n, 1], d.water[n, 2])
    if d.water[n, 0] == zero:
        report[n, 0] = stage
        report[n, 1] = _area_volume(d, n, stage)[1]
        return
    if d.water[n, 0] < zero:
        stage = d.water[n, 8]
    else:
        lower = d.water[n, 2]
        upper = wp.float64(1.0e30)
        delta = wp.float64(1.0e-6)
        for k in range(d.iterations):
            res = _balance(d, n, head, stage, old, flow, report, 0)
            if (
                wp.abs(res[0])
                <= res[1] * wp.min(d.tolerance, wp.float64(1.0e-13)) / d.dt
            ):
                break
            if res[0] > zero:
                lower = stage
            else:
                upper = stage
            next_stage = stage + delta
            rp = _balance(d, n, head, next_stage, old, flow, report, 0)
            slope = (rp[0] - res[0]) / delta
            if slope < zero:
                next_stage = stage - res[0] / slope
            else:
                next_stage = stage + wp.float64(1.0)
            if next_stage < lower or next_stage >= upper:
                next_stage = wp.float64(0.5) * (lower + upper)
            if next_stage == stage:
                break
            stage = next_stage
    shift = wp.float64(1.0e-6)
    high = _balance(d, n, head, stage + shift, old, flow, report, 2)
    final = _balance(d, n, head, stage, old, flow, report, 1)
    report[n, 8] = zero
    if d.water[n, 0] > zero and high[0] != final[0]:
        report[n, 8] = -shift / (high[0] - final[0])
    for pos in range(d.links.send[n], d.links.send[n + 1]):
        edge = d.links.from_lake[pos]
        transfer[edge] = (d.outflow[edge] - d.perturbed[edge]) * report[n, 8] / shift
    if (
        not wp.isfinite(report[n, 7])
        or not wp.isfinite(stage)
        or wp.abs(report[n, 7]) > final[1] * d.tolerance / d.dt
    ):
        wp.atomic_add(failed, 0, 1)


@wp.kernel
def _scatter(
    d: LakeData,
    lake: wp.array(dtype=wp.int32),
    head: wp.array(dtype=wp.float64),
    flow: wp.array(dtype=wp.float64),
    report: wp.array2d(dtype=wp.float64),
    cells: wp.array(dtype=wp.vec4d),
    terms: wp.array(dtype=wp.vec2d),
):
    j = wp.tid()
    n = lake[j]
    i = d.index[j]
    zero = wp.float64(0.0)
    terms[j] = wp.vec2d(zero)
    if i >= 0 and d.water[n, 0] != zero:
        q = flow[j]
        stage = report[n, 0]
        h = head[i]
        delta = wp.float64(1.0e-6)
        slope = (_exchange(d, j, stage, h + delta) - _exchange(d, j, stage, h)) / delta
        change = (_exchange(d, j, stage + delta, h) - _exchange(d, j, stage, h)) / delta
        terms[j] = wp.vec2d(slope, change * report[n, 8])
        wp.atomic_add(cells, i, wp.vec4d(q, slope, wp.max(-q, zero), wp.max(q, zero)))


@wp.kernel
def _stage_product(
    links: Links,
    first: int,
    transfer: wp.array(dtype=wp.float64),
    accum: wp.array(dtype=wp.float64),
    offsets: wp.array(dtype=wp.int32),
    index: wp.array(dtype=wp.int32),
    terms: wp.array(dtype=wp.vec2d),
    vector: wp.array(dtype=wp.float64),
    out: wp.array(dtype=wp.float64),
    slots: wp.array(dtype=wp.int32),
    scale: wp.array(dtype=wp.float64),
    compact: bool,
    alpha: wp.float64,
):
    # Eliminate the scalar lake balance. The fixed-stage diagonal already
    # participates in the ordinary groundwater operator and preconditioner.
    n = links.order[wp.tid() + first]
    start = offsets[n]
    end = offsets[n + 1]
    projection = wp.float64(0.0)
    for pos in range(links.receive[n], links.receive[n + 1]):
        edge = links.to_lake[pos]
        projection += transfer[edge] * accum[links.src[edge]]
    for j in range(start, end):
        i = index[j]
        if i >= 0:
            slot = i
            if compact:
                slot = slots[i]
            projection += terms[j][0] * vector[slot]
    accum[n] = projection
    for j in range(start, end):
        i = index[j]
        if i >= 0:
            slot = i
            if compact:
                slot = slots[i]
            wp.atomic_add(out, slot, alpha * terms[j][1] * projection / scale[i])


def _links(st, device):
    sending = [[] for _ in range(st.nlakes)]
    receiving = [[] for _ in range(st.nlakes)]
    for j, (src, dst) in enumerate(zip(st.lakein, st.lakeout, strict=True)):
        sending[src].append(j)
        if dst >= 0:
            receiving[dst].append(j)
    degree = np.array(list(map(len, receiving)))
    level = list(np.flatnonzero(degree == 0))
    order = []
    groups = []
    while level:
        groups.append((len(order), len(level)))
        order.extend(level)
        children = []
        for src in level:
            for j in sending[src]:
                dst = st.lakeout[j]
                if dst >= 0:
                    degree[dst] -= 1
                    if degree[dst] == 0:
                        children.append(dst)
        level = children
    if len(order) != st.nlakes:
        raise ValueError("Cyclic LAK outlets are unsupported")

    def indices(values):
        return wp.array(
            np.asarray(values, dtype=np.int32), dtype=wp.int32, device=device
        )

    link = Links()
    link.order = indices(order)
    link.src = indices(st.lakein)
    link.dst = indices(st.lakeout)
    link.send = indices(np.cumsum([0] + list(map(len, sending))))
    link.receive = indices(np.cumsum([0] + list(map(len, receiving))))
    link.from_lake = indices([j for entries in sending for j in entries])
    link.to_lake = indices([j for entries in receiving for j in entries])
    return link, groups


class DeviceLake:
    def __init__(self, pkg, case, device, previous=None):
        st, f = pkg.static, pkg.forcing
        if np.any(st.ictype > 1):
            raise ValueError("Warp LAK currently requires non-embedded connections")
        if np.any(f.withdrawal < 0) or np.any(f.runoff + f.inflow < 0):
            raise ValueError("Warp LAK requires nonnegative withdrawal and inflows")
        self.device = device
        data = LakeData()
        cells = st.conn_cell.copy()
        active = case.active.ravel()
        if st.layer_stride > 0:
            for j in np.flatnonzero(st.ictype == 0):
                while not active[cells[j]] and cells[j] + st.layer_stride < st.ncells:
                    cells[j] += st.layer_stride
        full = ((st.ictype == 0) & (np.abs(st.telev - st.belev) < 1.0e-15)) | (
            (st.ictype == 1) & (st.icelltype[cells] == 0)
        )
        geometry = np.column_stack((st.telev, st.belev, st.sarea0, st.satcond, full))
        cells[(active[cells] == 0) | (case.fixed.ravel()[cells] != 0)] = -1
        water = np.column_stack(
            (
                f.iboundpak,
                pkg.state.stage,
                st.lakebot,
                f.rainfall,
                f.runoff,
                f.inflow,
                f.withdrawal,
                f.evaporation,
                f.stage_spec,
            )
        )
        if previous is None:
            data.index = wp.array(cells, dtype=wp.int32, device=device)
            data.offsets = wp.array(st.conn_offsets, dtype=wp.int32, device=device)
            self.terms = wp.empty(st.nconn, dtype=wp.vec2d, device=device)
            self.trial = wp.empty_like(self.terms)
            data.links, self.groups = _links(st, device)
            self.projection = wp.empty(st.nlakes, dtype=wp.float64, device=device)
            self.transfer = wp.zeros(st.noutlets, dtype=wp.float64, device=device)
            self.transfer_trial = wp.zeros_like(self.transfer)
        else:
            # Keep the captured Krylov and commit graph bindings stable.
            data.index = previous.data.index
            data.offsets = previous.data.offsets
            data.index.assign(cells.astype(np.int32))
            data.offsets.assign(st.conn_offsets.astype(np.int32))
            self.terms = previous.terms
            self.trial = previous.trial
            data.links = previous.data.links
            self.groups = previous.groups
            self.projection = previous.projection
            self.transfer = previous.transfer
            self.transfer_trial = previous.transfer_trial
        data.geometry = wp.array(geometry, dtype=wp.float64, device=device)
        data.water = wp.array(water, dtype=wp.float64, device=device)
        data.table = wp.array(
            np.column_stack((st.tabstage, st.tabvolume, st.tabsarea)),
            dtype=wp.float64,
            device=device,
        )
        data.ranges = wp.array(st.tab_offsets, dtype=wp.int32, device=device)
        # Keep factors independent of stage in the prepared forcing.
        coefficient = f.outrate.copy()
        exponent = np.zeros(st.noutlets)
        manning = st.iouttype == 1
        wet = manning & (f.outrough > 0)
        coefficient[manning] = 0.0
        coefficient[wet] = (
            -(st.convlength ** (1.0 / 3.0))
            * st.convtime
            * f.outwidth[wet]
            * np.sqrt(f.outslope[wet])
            / f.outrough[wet]
        )
        exponent[manning] = 5.0 / 3.0
        weir = st.iouttype == 2
        from .lak6 import DCD, DGRAVITY

        coefficient[weir] = (
            -(2.0 / 3.0)
            * DCD
            * f.outwidth[weir]
            * np.sqrt(2.0 * DGRAVITY * st.convlength)
            * st.convtime
        )
        exponent[weir] = 1.5
        data.outlet = wp.array(
            np.column_stack((f.outinvert, coefficient, exponent)),
            dtype=wp.float64,
            device=device,
        )
        data.perturbed = wp.zeros(st.noutlets, dtype=wp.float64, device=device)
        data.outflow = wp.zeros(st.noutlets, dtype=wp.float64, device=device)
        data.limit = st.outdmax
        data.tolerance = st.dmaxchg
        data.iterations = st.maxlakit
        data.option = 2 if st.igwhcopt else int(st.inewton)
        data.transient = int(not f.gwfiss)
        data.dt = float(f.dt)
        self.data = data
        self.lake = wp.array(st.conn_lake, dtype=wp.int32, device=device)
        self.flow = wp.zeros(st.nconn, dtype=wp.float64, device=device)
        self.report = wp.zeros((st.nlakes, 10), dtype=wp.float64, device=device)
        self.failed = wp.zeros(1, dtype=wp.int32, device=device)

    def evaluate(self, head, cells, trial=False):
        self.failed.zero_()
        buffer = self.transfer_trial if trial else self.transfer
        if buffer.size:
            buffer.zero_()
        for first, count in self.groups:
            wp.launch(
                _solve,
                dim=count,
                inputs=[
                    self.data,
                    head,
                    self.flow,
                    self.report,
                    self.failed,
                    first,
                    buffer,
                ],
                device=self.device,
            )
        if self.flow.size:
            wp.launch(
                _scatter,
                dim=self.flow.size,
                inputs=[
                    self.data,
                    self.lake,
                    head,
                    self.flow,
                    self.report,
                    cells,
                    self.trial if trial else self.terms,
                ],
                device=self.device,
            )

    def action(self, vector, out, slots, scale, compact, alpha):
        for first, count in self.groups:
            wp.launch(
                _stage_product,
                dim=count,
                inputs=[
                    self.data.links,
                    first,
                    self.transfer,
                    self.projection,
                    self.data.offsets,
                    self.data.index,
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

    def endpoint(self):
        from .lak6 import Lak6State

        if self.failed.numpy()[0]:
            raise RuntimeError("LAK stage residual failed")
        metrics = self.report.numpy().copy()
        if not np.isfinite(metrics).all():
            raise RuntimeError("Nonfinite lake budget")
        names = (
            "lak_next_stage",
            "lak_volume",
            "lak_qsto",
            "lak_precip",
            "lak_evap",
            "lak_withr",
            "lak_chterm",
            "lak_residual",
        )
        values = dict(zip(names, metrics[:, :8].T, strict=True))
        values.update(
            lak_outflow_gw=self.flow.numpy().copy(),
            lak_ext_outlet=metrics[:, 9],
            lak_simoutrate=self.data.outflow.numpy().copy(),
        )
        return Lak6State(stage=metrics[:, 0].copy()), values
