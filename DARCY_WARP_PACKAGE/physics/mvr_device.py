"""Ordered rights between terminal reaches and external lake outlets.

One thread owns all rights of a provider. Receipts are accumulated into
fresh copies of the external forcing. Acyclic networks need one additional
SFR -> LAK sweep per LAK -> SFR edge on the longest dependency path.
"""

from graphlib import TopologicalSorter

import numpy as np
import warp as wp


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
    st = lake.static
    n = len(stream.inflow)
    deps = {i: {a for a, _, _ in edges} for i, edges in enumerate(net.predecessors)}
    terminal = set(range(n)).difference(*deps.values())
    deps.update({n + i: set() for i in range(st.nlakes)})
    for src, dst in zip(st.lakein, st.lakeout, strict=True):
        if dst >= 0:
            deps[n + dst].add(n + src)
    groups = {0: {}, 2: {}}
    for index, (k, g, i, r, p, j, rule, value, _, _) in enumerate(transfers):
        if (
            g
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


class StreamLakeMover:
    def __init__(self, case, routers, lakes, device):
        if len(routers) != 1 or len(lakes) != 1 or routers[0].host_router is not None:
            raise ValueError("Warp MVR requires one device SFR and one LAK package")
        self.device = device
        self.router = routers[0]
        self.lake = lakes[0]
        self.transfers = case.mvr
        stream = case.sfr_packages[0]
        lake = case.lak_packages[0]
        self.origin = lake.static.lakein
        self.passes, groups = schedule(stream, lake, self.transfers)
        self.rights = {k: Rights(group, device) for k, group in groups.items()}
        self.base_stream = wp.array(stream.inflow, dtype=wp.float64, device=device)
        self.base_lake = wp.clone(self.lake.data.water)
        self.rates = wp.empty(len(self.transfers), dtype=wp.float64, device=device)

    def reset(self):
        wp.copy(self.router.inflow, self.base_stream)

    def move(self, source):
        if source == 0:
            wp.copy(self.lake.data.water, self.base_lake)
            supply = self.router.outflow
        else:
            self.reset()
            supply = self.lake.data.outflow
        rights = self.rights[source]
        if rights.count:
            wp.launch(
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
            wp.launch(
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
        case = audit_case(reference.case, head, self.transfers, (), info, flow)
        if isinstance(reference, NPF662TransientReference):
            return NPF662TransientReference(
                case=case,
                previous=reference.previous,
                dt=reference.dt,
                ss=reference.ss,
                sy=reference.sy,
            )
        return NPF662Reference(case=case)
