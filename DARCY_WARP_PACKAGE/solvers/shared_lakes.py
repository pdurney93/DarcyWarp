"""Prepare LAK geometry for the native DWVK000J storage operator."""

from dataclasses import replace

import numpy as np

from ..physics.lak6 import Lak6State


def bind(case, session, duration, transient):
    case.mvr = session.mvr
    case.lak_packages = tuple(
        replace(
            pkg,
            static=pkg.static.with_conductivity(case.kx, case.kz),
            state=state,
            forcing=replace(pkg.forcing, dt=duration, gwfiss=int(not transient)),
        )
        for pkg, state in zip(session.lak_packages, session.lak_states, strict=True)
    )


def prepare(case, rows):
    if len(case.lak_packages) != 1:
        raise ValueError("Native lake schedule requires one LAK package")
    (pkg,) = case.lak_packages
    st, f = pkg.static, pkg.forcing
    if np.any(st.ictype > 1):
        raise ValueError("Native lake schedule excludes embedded contacts")
    active = case.active.ravel()
    cells = st.conn_cell.copy()
    if st.layer_stride > 0:
        for j in np.flatnonzero(st.ictype == 0):
            while not active[cells[j]] and cells[j] + st.layer_stride < st.ncells:
                cells[j] += st.layer_stride
    full = ((st.ictype == 0) & (np.abs(st.telev - st.belev) < 1.0e-15)) | (
        (st.ictype == 1) & (st.icelltype[cells] == 0)
    )
    first = 2 * st.nlakes
    tab = first + st.nconn
    table = np.zeros((tab + len(st.tabstage), 10))
    table[:first:2] = np.column_stack(
        (
            first + st.conn_offsets[:-1],
            first + st.conn_offsets[1:],
            f.iboundpak,
            pkg.state.stage,
            st.lakebot,
            f.rainfall,
            f.runoff,
            f.inflow,
            f.withdrawal,
            f.evaporation,
        )
    )
    table[1:first:2, 0] = f.stage_spec
    table[1:first:2, 1:6] = (
        f.dt,
        1 - f.gwfiss,
        st.dmaxchg,
        st.maxlakit,
        -1 if st.igwhcopt > 0 else int(st.inewton > 0),
    )
    table[1:first:2, 6] = tab + st.tab_offsets[:-1]
    table[1:first:2, 7] = tab + st.tab_offsets[1:]
    table[first:tab, :6] = np.column_stack(
        (rows[cells], st.telev, st.belev, st.sarea0, st.satcond, full)
    )
    table[tab:, :3] = np.column_stack((st.tabstage, st.tabvolume, st.tabsarea))
    return {"lake_count": st.nlakes, "lake_records": table}


def coupled(case, step, order, rows):
    """Pack contiguous stream chains and acyclic rights into the lake schedule."""
    from graphlib import TopologicalSorter

    from ..physics.lak6 import outlet_coefficients

    pkg = case.lak_packages[0] if getattr(case, "lak_packages", ()) else None
    st = pkg.static if pkg else None
    nl = st.nlakes if st else 0
    no = st.noutlets if st else 0
    transfers = getattr(case, "mvr", ())
    storage = step.pop("channel_storage", None)
    surface = step.pop("channel_evaporation", None)
    if "channel_sections" in step or (surface is not None and storage is None):
        raise ValueError("Mixed Vulkan routing requires rectangular SFR chains and storage for evaporation")
    streams = step.pop("channels", np.zeros((0, 10)))
    n = len(streams)
    if nl and not (no or n or transfers):
        if getattr(case, "uzf_packages", ()):
            from .shared_uzf import append

            append(case, rows, step)
        return order
    if len(case.sfr_packages) > 1:
        raise ValueError("Expected one stream package for lake transfers")
    table = step["lake_records"]
    header = len(table)
    first = header + 1
    channel = first + no
    metadata = channel + n
    memory = metadata + n
    edges = memory + (n if storage is not None else 0)
    links = step.pop("connections", ())
    rules = step.pop("allocations", None)
    providers = edges + len(links)
    boundary = {}
    for row in transfers:
        kind, g, i, _, _, _, _, _, c, elev = row
        if kind >= 3 and (kind, g, i) not in boundary:
            boundary[kind, g, i] = providers + len(boundary)
    rights = providers + len(boundary)
    records = np.zeros((rights + len(transfers), 10))
    records[:header] = table
    if nl:
        records[1, 9] = header
    records[header, :4] = (n, no, len(links), len(boundary))
    records[channel:metadata] = streams
    if storage is not None:
        records[header, 4] = 1
        records[memory:edges, :6] = storage
        records[memory:edges, 6:8] = surface
        step["mixed_storage"] = (memory, edges)
    step["lake_records"] = records
    if getattr(case, "uzf_packages", ()):
        from .shared_uzf import append

        soil = append(case, rows, step)
        records = step["lake_records"]
    else:
        soil = None
    for idx in reversed(range(len(links))):
        a, b, k = links[idx]
        a, b = int(a), int(b)
        pos = edges + idx
        rule, value = (0, k) if rules is None else (k, rules[idx])
        records[pos, :6] = (
            a,
            b,
            rule,
            value,
            records[metadata + a, 3],
            records[metadata + b, 4],
        )
        records[metadata + a, 3] = records[metadata + b, 4] = pos
    # Each channel invocation owns a topologically sorted component.
    chains = np.cumsum(streams[:, 1].astype(int)) - 1 + nl
    dep = {i: set() for i in range(nl + int(streams[:, 1].sum()))}
    if no:
        coefficients, _ = outlet_coefficients(st, pkg.forcing)
    for j in reversed(range(no)):
        a, b = st.lakein[j], st.lakeout[j]
        k = first + j
        records[k, :6] = (
            a,
            b,
            st.iouttype[j],
            pkg.forcing.outinvert[j],
            coefficients[j],
            st.outdmax,
        )
        i = int(records[2 * a, 0])
        records[k, 6] = records[i, 6]
        records[i, 6] = k
        if b >= 0:
            dep[b].add(a)
            i = int(records[2 * b, 0])
            records[k, 7] = records[i, 7]
            records[i, 7] = k
    for idx in reversed(range(len(transfers))):
        kind, g, i, recv, p, j, rule, value, c, elev = transfers[idx]
        if (
            p
            or (kind < 3 and g)
            or (kind in (0, 2) and (kind, recv) not in ((0, 2), (2, 0)))
        ):
            raise ValueError("Mixed Vulkan rights require SFR to LAK or LAK to SFR")
        pos = rights + idx
        if kind == 1 or kind >= 3:
            if kind == 1:
                if recv == 1:
                    raise ValueError("Cyclic UZF receipts are unsupported")
                source = soil[i]
                send = (source + 2, 6)
            else:
                source = boundary[kind, g, i]
                cell = -1
                depth = 0.0
                if kind == 3:
                    drn = case.drn_entries
                    cell = rows[drn.flat_cells[i]]
                    c, elev = drn.conductance[i], drn.first_level[i]
                    depth = case.drn_depths[i] if len(case.drn_depths) else 0.0
                elif kind == 4:
                    riv = case.riv_entries
                    cell = rows[riv.flat_cells[i]]
                    c, elev, depth = (
                        riv.conductance[i],
                        riv.second_level[i],
                        riv.third_level[i],
                    )
                elif kind == 6:
                    cell = rows[g]
                records[source, :5] = (cell, kind, c, elev, depth)
                send = (source, 5)
            if recv == 0:
                target = channel + order[j]
                receive = (metadata + order[j], 2)
            elif recv == 2:
                target = 2 * j
                receive = (int(records[target, 0]), 8)
            else:
                target = soil[j]
                receive = (target + 2, 7)
        elif kind == 0:
            r = order[i]
            if r + 1 < n and not streams[r + 1, 1]:
                raise ValueError("Expected terminal SFR provider")
            dep[j].add(chains[r])
            source, target = channel + r, 2 * j
            send, receive = (metadata + r, 1), (int(records[target, 0]), 8)
        else:
            r = order[j]
            if st.lakeout[i] >= 0 or not case.sfr_packages[0].reach_status[j]:
                raise ValueError("Expected external outlet and active stream receiver")
            dep[chains[r]].add(st.lakein[i])
            source, target = first + i, channel + r
            send, receive = (source, 8), (metadata + r, 2)
        records[pos, :6] = (
            source,
            target,
            rule,
            value,
            records[send],
            records[receive],
        )
        records[send] = records[receive] = pos
    levels = {}
    for node in TopologicalSorter(dep).static_order():
        levels[node] = max((levels[src] + 1 for src in dep[node]), default=0)
    for j in range(nl):
        records[2 * j + 1, 8] = levels[j]
    records[metadata:memory, 0] = [levels[node] for node in chains]
    return None if order is None else order + channel


def endpoint(case, records):
    from ..physics.wel import signed_rate_budget

    if not getattr(case, "lak_packages", ()):
        return transfers_only(case, np.asarray(records).reshape(-1, 5), {})
    (pkg,) = case.lak_packages
    n = pkg.static.nlakes
    table = np.asarray(records).reshape(-1, 5)
    st = pkg.static
    start = 2 * n + st.nconn + len(st.tabstage)
    reaches = sum(len(stream.inflow) for stream in case.sfr_packages)
    transfers = getattr(case, "mvr", ())
    first = start + int(bool(st.noutlets or reaches or transfers))
    storing = any(stream.storage_weight is not None for stream in case.sfr_packages)
    rights = first + st.noutlets + (3 if storing else 2) * reaches
    if len(table) < rights + len(transfers) or not np.isfinite(table).all():
        raise RuntimeError("Invalid lake ledger")
    values = table[: 2 * n].reshape(n, 10)
    if np.any(values[:, 1] < 0.0) or np.any(
        np.abs(values[:, 7]) > values[:, 8] * pkg.static.dmaxchg / pkg.forcing.dt
    ):
        raise RuntimeError("Unbalanced native lake endpoint")
    names = (
        "lak_next_stage",
        "lak_volume",
        "lak_qsto",
        "lak_precip",
        "lak_evap",
        "lak_withr",
        "lak_chterm",
        "lak_residual",
        "lak_area",
        "lak_ext_outlet",
    )
    result = dict(zip(names, values.T.copy(), strict=True))
    flow = table[2 * n : 2 * n + pkg.static.nconn, 2].copy()
    result.update(
        lak_outflow_gw=flow,
        lak_budget=signed_rate_budget(rates=-flow),
        lak_simoutrate=table[first : first + st.noutlets, 0].copy(),
        _accepted_lakes=(Lak6State(stage=values[:, 0].copy()),),
    )
    return transfers_only(case, table, result)


def transfers_only(case, table, result):
    transfers = getattr(case, "mvr", ())
    if transfers:
        rates = table[-len(transfers) :, 0].copy()
        sent = np.zeros(sum(len(stream.inflow) for stream in case.sfr_packages))
        if not np.isfinite(rates).all() or np.any(rates < 0.0):
            raise RuntimeError("Invalid native transfer")
        for t, q in zip(transfers, rates, strict=True):
            if t[0] == 0:
                sent[t[2]] += q
            elif t[0] == 2:
                result["lak_ext_outlet"][case.lak_packages[0].static.lakein[t[2]]] += q
        result.update(mvr_rates=rates, sfr_to_mvr=sent)
    return result
