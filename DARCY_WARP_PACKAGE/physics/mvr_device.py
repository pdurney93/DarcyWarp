"""Ordered rights from groundwater boundaries, UZF, streams and lakes.

One thread owns all rights of a provider. Receipts are accumulated into
fresh copies of the external forcing. Acyclic networks need one additional
SFR -> LAK sweep per LAK -> SFR edge on the longest dependency path.
"""

from graphlib import TopologicalSorter

import numpy as np
import warp as wp

from DARCY_WARP_PACKAGE._rust.dispatch import launch as _launch_kernel


@wp.func
def allocate(rule: int, value: wp.float64, initial: wp.float64, left: wp.float64):
    zero = wp.float64(0)
    if rule == 0:
        return wp.min(left, initial * value)
    if rule == 1:
        return wp.max(zero, left - value)
    if rule == 2:
        return wp.where(left >= value, value, zero)
    return wp.min(left, value)


@wp.kernel
def _move(
    offset: wp.array(dtype=int),
    rows: wp.array2d(dtype=int),
    values: wp.array(dtype=wp.float64),
    supply: wp.array(dtype=wp.float64),
    rates: wp.array(dtype=wp.float64),
    streams: wp.array(dtype=wp.float64),
    lakes: wp.array2d(dtype=wp.float64),
    source: int,
):
    i = wp.tid()
    start = offset[i]
    initial = supply[rows[start, 0]]
    if source == 2:
        initial = -initial
    initial = wp.max(wp.float64(0), initial)
    left = initial
    for pos in range(start, offset[i + 1]):
        j = rows[pos, 1]
        q = allocate(rows[pos, 2], values[pos], initial, left)
        rates[rows[pos, 3]] = q
        left -= q
        if source == 2:
            wp.atomic_add(streams, j, q)
        else:
            wp.atomic_add(lakes, j, 5, q)


@wp.kernel
def _external(
    offset: wp.array(dtype=int),
    rows: wp.array2d(dtype=int),
    rates: wp.array(dtype=wp.float64),
    outlet: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    start = offset[i]
    j = rows[start, 0]
    q = outlet[j]
    for pos in range(start, offset[i + 1]):
        q -= rates[rows[pos, 3]]
    outlet[j] = wp.max(wp.float64(0), q)


class Rights:
    def __init__(self, groups, device):
        offsets = [0]
        records = []
        values = []
        for src, entries in groups.items():
            for dst, rule, value, index in entries:
                records.append((src, dst, rule, index))
                values.append(value)
            offsets.append(len(records))
        self.count = len(groups)
        if groups:
            self.offsets = wp.array(offsets, dtype=int, device=device)
            self.rows = wp.array(records, dtype=int, device=device)
            self.values = wp.array(values, dtype=wp.float64, device=device)


def schedule(stream, lake, transfers):
    net = stream.network
    st = lake.static if lake else None
    n = len(stream.inflow)
    deps = {i: {a for a, _, _ in edges} for i, edges in enumerate(net.predecessors)}
    terminal = set(range(n)).difference(*deps.values())
    if lake:
        deps.update({n + i: set() for i in range(st.nlakes)})
        for src, dst in zip(st.lakein, st.lakeout, strict=True):
            if dst >= 0:
                deps[n + dst].add(n + src)
    groups = {0: {}, 2: {}}
    for index, (k, g, i, r, p, j, rule, value, _, _) in enumerate(transfers):
        if k not in (0, 2):
            continue
        if (
            not lake
            or g
            or p
            or (k, r) not in ((0, 2), (2, 0))
            or rule not in range(4)
            or not np.isfinite(value)
            or value < 0
        ):
            raise ValueError(
                "Warp SFR/LAK mover requires stream to lake or lake to stream rights"
            )
        if k == 0:
            if (
                i not in terminal
                or not 0 <= j < st.nlakes
                or lake.forcing.iboundpak[j] == 0
            ):
                raise ValueError(
                    "Warp MVR requires terminal stream providers and active lake receivers"
                )
            deps[n + j].add(i)
        else:
            if (
                not 0 <= i < st.noutlets
                or st.lakeout[i] >= 0
                or not 0 <= j < n
                or stream.reach_status[j] == 0
            ):
                raise ValueError(
                    "Warp MVR requires external outlets and active stream receivers"
                )
            deps[j].add(n + st.lakein[i])
        groups[k].setdefault(i, []).append((j, rule, value, index))
    depth = {}
    for j in TopologicalSorter(deps).static_order():
        depth[j] = max((depth[i] + int(i >= n and j < n) for i in deps[j]), default=0)
    return max(depth.values()) + 1, groups


@wp.kernel
def _drain(
    head: wp.array(dtype=wp.float64),
    cell: wp.array(dtype=int),
    source: wp.array(dtype=wp.vec3d),
    conductance: wp.array(dtype=wp.float64),
    extra: wp.array(dtype=wp.vec4d),
):
    """Return C(h) for the flow and add (h-z) C'(h) to the Newton row."""
    i = wp.tid()
    c = source[i][0]
    z = source[i][1]
    depth = source[i][2]
    zero = wp.float64(0)
    one = wp.float64(1)
    if depth != zero:
        x = wp.clamp((head[cell[i]] - z) / wp.abs(depth), zero, one)
        multiplier = x
        derivative = one
        if depth > zero:
            multiplier = x * x * (wp.float64(2) - x)
            derivative = x * (wp.float64(4) - wp.float64(3) * x)
        if x > zero and x < one:
            # The ordinary DRN operator already contributes C(h).
            # Keep its rate available for the ordered MVR allocation.
            wp.atomic_add(
                extra, cell[i], wp.vec4d(zero, c * x * derivative, zero, zero)
            )
        c *= multiplier
    conductance[i] = c


@wp.kernel
def _deliver(
    offset: wp.array(dtype=int),
    rows: wp.array2d(dtype=int),
    coefficients: wp.array(dtype=wp.vec3d),
    values: wp.array(dtype=wp.float64),
    head: wp.array(dtype=wp.float64),
    drains: wp.array(dtype=wp.float64),
    supply: wp.array(dtype=wp.float64),
    rates: wp.array(dtype=wp.float64),
    streams: wp.array(dtype=wp.float64),
    lakes: wp.array2d(dtype=wp.float64),
    soil: wp.array2d(dtype=wp.float64),
    area: wp.array2d(dtype=wp.float64),
):
    i = wp.tid()
    start = offset[i]
    k = rows[start, 0]
    src = rows[start, 1]
    cell = rows[start, 2]
    data = coefficients[i]
    initial = data[0]
    if k == 1:
        initial = supply[src]
    elif k == 3:
        initial = drains[src] * (head[cell] - data[1])
    elif k == 4:
        initial = data[0] * (wp.max(head[cell], data[2]) - data[1])
    elif k == 6:
        initial = data[0] * (head[cell] - data[1])
    initial = wp.max(initial, wp.float64(0))
    left = initial
    for pos in range(start, offset[i + 1]):
        target = rows[pos, 3]
        dst = rows[pos, 4]
        q = allocate(rows[pos, 5], values[pos], initial, left)
        left -= q
        rates[rows[pos, 6]] = q
        if target == 0:
            wp.atomic_add(streams, dst, q)
        elif target == 1:
            wp.atomic_add(soil, dst, 0, q / area[dst, 2])
        else:
            wp.atomic_add(lakes, dst, 5, q)


@wp.kernel
def _add_packages(runoff: wp.array(dtype=wp.vec4d), cells: wp.array(dtype=wp.vec4d)):
    i = wp.tid()
    cells[i] = cells[i] + runoff[i]


def _delivery_key(case):
    """Snapshot all mutable inputs used to validate or compile provider rows."""
    drn, riv = case.drn_entries, case.riv_entries
    drain = () if drn is None else (drn.flat_cells.tobytes(), drn.first_level.tobytes())
    river = (
        ()
        if riv is None
        else (
            riv.flat_cells.tobytes(),
            riv.conductance.tobytes(),
            riv.second_level.tobytes(),
            riv.third_level.tobytes(),
        )
    )
    return (
        tuple(tuple(right) for right in case.mvr),
        case.sfr_packages[0].reach_status.tobytes(),
        tuple(pkg.static.landflag.tobytes() for pkg in case.uzf_packages),
        tuple(pkg.forcing.iboundpak.tobytes() for pkg in case.lak_packages),
        drain,
        river,
    )


class Deliveries:
    """Compile original provider ordering, including repeated rights."""

    def __init__(self, case, source_uzf, device):
        groups = {}
        for index, row in enumerate(case.mvr):
            k, g, i, r, p, j, rule, value, c, level = row
            if k in (0, 2) or (k == 1) != source_uzf:
                continue
            if (
                p
                or k not in (1, 3, 4, 5, 6)
                or (g and k not in (5, 6))
                or rule not in range(4)
                or not np.isfinite(value)
                or value < 0.0
            ):
                raise ValueError("Invalid Warp mover provider")
            if r == 0:
                if (
                    not 0 <= j < len(case.sfr_packages[0].inflow)
                    or case.sfr_packages[0].reach_status[j] == 0
                ):
                    raise ValueError("Inactive or invalid stream receiver")
            elif r == 1 and not source_uzf:
                if (
                    not case.uzf_packages
                    or not 0 <= j < case.uzf_packages[0].static.n
                    or not case.uzf_packages[0].static.landflag[j]
                ):
                    raise ValueError("UZF receipts require a land surface")
            elif r == 2:
                if (
                    not case.lak_packages
                    or not 0 <= j < case.lak_packages[0].static.nlakes
                    or case.lak_packages[0].forcing.iboundpak[j] == 0
                ):
                    raise ValueError("Inactive or invalid lake receiver")
            else:
                raise ValueError("Unsupported Warp mover receiver")
            cell = 0
            bottom = 0.0
            if k == 1:
                if not case.uzf_packages or not 0 <= i < case.uzf_packages[0].static.n:
                    raise ValueError("Invalid UZF provider")
            elif k == 3:
                cell = case.drn_entries.flat_cells[i]
                level = case.drn_entries.first_level[i]
            elif k == 4:
                cell = case.riv_entries.flat_cells[i]
                c = case.riv_entries.conductance[i]
                level = case.riv_entries.second_level[i]
                bottom = case.riv_entries.third_level[i]
            elif k == 6:
                cell = g
            groups.setdefault((k, g, i), []).append(
                ((k, i, cell, r, j, rule, index), value, (c, level, bottom))
            )
        self.count = len(groups)
        if self.count:
            offsets = [0]
            coefficients = []
            rows = []
            values = []
            for entries in groups.values():
                coefficients.append(entries[0][2])
                for record, value, _ in entries:
                    rows.append(record)
                    values.append(value)
                offsets.append(len(rows))
            self.inputs = [
                wp.array(offsets, dtype=int, device=device),
                wp.array(rows, dtype=int, device=device),
                wp.array(coefficients, dtype=wp.vec3d, device=device),
                wp.array(values, dtype=wp.float64, device=device),
            ]

    def apply(self, mover, head):
        if self.count:
            d = mover.uzf.data if mover.uzf else None
            _launch_kernel(
                _deliver,
                dim=self.count,
                device=mover.device,
                inputs=[
                    *self.inputs,
                    head,
                    mover.drains,
                    d.supply if d else mover.rates,
                    mover.rates,
                    mover.base_stream,
                    mover.base_lake,
                    d.forcing if d else mover.base_lake,
                    d.geometry if d else mover.base_lake,
                ],
            )


class StreamLakeMover:
    def __init__(self, case, routers, lakes, columns, drains, device, previous=None):
        if (
            len(routers) != 1
            or len(lakes) > 1
            or len(columns) > 1
            or routers[0].host_router is not None
        ):
            raise ValueError(
                "Warp MVR requires one device SFR and at most one LAK and UZF package"
            )
        self.device = device
        self.router = routers[0]
        self.lake = lakes[0] if lakes else None
        self.uzf = columns[0] if columns else None
        self.transfers = case.mvr
        stream = case.sfr_packages[0]
        lake = case.lak_packages[0] if lakes else None
        self.origin = lake.static.lakein if lake else ()
        self.passes, groups = schedule(stream, lake, self.transfers)
        self.rights = {k: Rights(group, device) for k, group in groups.items()}
        self.stream = wp.array(stream.inflow, dtype=wp.float64, device=device)
        self.base_stream = wp.empty_like(self.stream)
        self.water = (
            wp.clone(self.lake.data.water)
            if lake
            else wp.empty((0, 0), dtype=wp.float64, device=device)
        )
        self.base_lake = wp.empty_like(self.water)
        self.rates = wp.empty(len(self.transfers), dtype=wp.float64, device=device)
        self.drains = drains
        self.depths = case.drn_depths
        if self.depths:
            e = case.drn_entries
            self.drain_cell = wp.array(
                e.flat_cells.astype(np.int32), dtype=int, device=device
            )
            self.drain_data = wp.array(
                np.column_stack([e.conductance, e.first_level, self.depths]),
                dtype=wp.vec3d,
                device=device,
            )
        # The ordered rights and group offsets have no mutable flow state.
        # Conductances for depth-dependent drains are rebound separately.
        self.delivery_key = _delivery_key(case)
        if (
            previous is not None
            and previous.device == device
            and previous.delivery_key == self.delivery_key
        ):
            self.boundary = previous.boundary
            self.runoff = previous.runoff
        else:
            self.boundary = Deliveries(case, False, device)
            self.runoff = Deliveries(case, True, device)
        if self.uzf:
            self.forcing = wp.clone(self.uzf.data.forcing)
        if self.uzf or self.depths:
            self.cells = wp.zeros(case.active.size, dtype=wp.vec4d, device=device)

    def begin(self, head, trial):
        wp.copy(self.base_stream, self.stream)
        if self.lake:
            wp.copy(self.base_lake, self.water)
        if self.uzf:
            wp.copy(self.uzf.data.forcing, self.forcing)
        if self.uzf or self.depths:
            self.cells.zero_()
        if self.depths:
            _launch_kernel(
                _drain,
                dim=len(self.depths),
                device=self.device,
                inputs=[
                    head,
                    self.drain_cell,
                    self.drain_data,
                    self.drains,
                    self.cells,
                ],
            )
        self.boundary.apply(self, head)
        if self.uzf:
            self.uzf.evaluate(head, self.cells, trial)
            self.runoff.apply(self, head)
        self.reset()

    def accumulate(self, cells):
        if self.uzf or self.depths:
            _launch_kernel(
                _add_packages,
                dim=cells.size,
                device=self.device,
                inputs=[self.cells, cells],
            )

    def reset(self):
        wp.copy(self.router.inflow, self.base_stream)

    def move(self, source):
        if not self.lake:
            return
        if source == 0:
            wp.copy(self.lake.data.water, self.base_lake)
            supply = self.router.outflow
        else:
            self.reset()
            supply = self.lake.data.outflow
        rights = self.rights[source]
        if rights.count:
            _launch_kernel(
                _move,
                dim=rights.count,
                device=self.device,
                inputs=[
                    rights.offsets,
                    rights.rows,
                    rights.values,
                    supply,
                    self.rates,
                    self.router.inflow,
                    self.lake.data.water,
                    source,
                ],
            )

    def endpoint(self, info):
        rates = self.rates.numpy().copy()
        if not np.isfinite(rates).all():
            raise RuntimeError("Nonfinite MVR transfer")
        info["mvr_rates"] = rates
        for row, q in zip(self.transfers, rates, strict=True):
            if row[0] == 2:
                info["lak_ext_outlet"][self.origin[row[2]]] += q
        return float(rates.sum())

    def publish(self, streams, rates):
        rights = self.rights[0]
        if rights.count:
            _launch_kernel(
                _external,
                dim=rights.count,
                device=self.device,
                inputs=[
                    rights.offsets,
                    rights.rows,
                    self.rates,
                    self.router.audit.outlet,
                ],
            )
            if streams:
                for row, q in zip(self.transfers, rates, strict=True):
                    if row[0] == 0:
                        streams[0].outlet[row[2]] = max(
                            0.0, streams[0].outlet[row[2]] - q
                        )

    def independent(self, reference, head, streams, info):
        from ..mf6_mover import audit_case
        from ..validation.npf662_reference import NPF662Reference
        from ..validation.npf662_transient_reference import NPF662TransientReference

        if hasattr(reference, "independent"):
            reference = reference.independent()
        flow = np.column_stack((streams[0].upstream, streams[0].outflow))
        case = audit_case(reference.case, head, self.transfers, self.depths, info, flow)
        if isinstance(reference, NPF662TransientReference):
            return NPF662TransientReference(
                case=case,
                previous=reference.previous,
                dt=reference.dt,
                ss=reference.ss,
                sy=reference.sy,
            )
        return NPF662Reference(case=case)
