"""Resolve GWF mover endpoints before native topological ordering."""

import numpy as np

RULES = ("FACTOR", "EXCESS", "THRESHOLD", "UPTO")
KINDS = ("sfr", "uzf", "lak", "drn", "riv", "wel", "ghb")


def schedule(package, nper):
    field = package.perioddata
    blocks = field.get_data() or {}
    empty = getattr(field, "empty_keys", {})
    current = ()
    periods = []
    for i in range(nper):
        if empty.get(i):
            current = ()
        elif blocks.get(i) is not None:
            current = blocks[i]
        periods.append(current)
    return periods


def resolve(rows, providers, forcing):
    """Return ordered (provider, receiver, rule, value, conductance, level) rows."""
    ranks = {}
    for kind in ("drn", "riv"):
        entries = forcing[kind + "_entries"] or ()
        ranks[kind] = {}
        for rank, (_, pos) in enumerate(sorted((cell, pos) for pos, (cell, *_) in enumerate(entries))):
            ranks[kind][pos] = rank
    result = []
    for row in rows:
        endpoints = []
        c = a = 0.
        for side in (1, 2):
            name = str(row["pname" + str(side)]).lower()
            i = int(row["id" + str(side)])
            if name not in providers or i < 0:
                raise ValueError(f"Invalid MVR endpoint {name} {i + 1}")
            kind, group, offset, data = providers[name]
            if side == 2 and kind not in KINDS[:3]:
                raise ValueError(f"Unsupported MVR receiver {kind}")
            if kind == "sfr":
                if i >= len(forcing["sfr_packages"][group].inflow):
                    raise ValueError("Invalid SFR mover index")
                i += offset
                group = 0
            elif kind in ("drn", "riv", "wel", "ghb"):
                if i >= len(data):
                    raise ValueError("Invalid boundary mover index")
                if data[i] is None:
                    kind, group, i = "wel", 1, 0
                elif kind in ranks:
                    i = ranks[kind][data[i]]
                elif kind == "wel":
                    i = data[i]
                    c = max(-forcing["wel_entries"][i][1], 0.)
                else:
                    group, c, a = data[i]
            endpoints.extend((KINDS.index(kind), int(group), int(i)))
        rule = RULES.index(str(row["mvrtype"]).upper())
        value = float(row["value"])
        if not np.isfinite(value) or value < 0 or (rule == 0 and value > 1):
            raise ValueError("Invalid MVR transfer value")
        result.append((*endpoints, rule, value, c, a))
    return result


def diversions(packages):
    """SFR diversion rights precede MVR and use remaining flow for FRACTION."""
    offset = 0
    result = []
    for pkg in packages:
        for j, (src, dst, priority) in enumerate(pkg.network.diversions):
            if priority.startswith("MVR_"):
                rule = RULES.index(priority[4:])
            else:
                rule = 4 if priority == "FRACTION" else 4+RULES.index(priority)
            result.append((0, 0, offset + src, 0, 0, offset + dst, rule,
                           float(pkg.diversion_values[j]), 0., 0.))
        offset += len(pkg.inflow)
    return result


def stream_split(pkg, outflow, sent):
    """Subtract MVR after diversions and account for external discharge once."""
    diverted, edges = pkg.connection_rates(outflow)
    net = pkg.network
    weights = pkg.connection_weights()
    edges = np.maximum(0., edges - weights * sent[net.connection_sources])
    distributed = np.bincount(net.connection_sources, weights=edges, minlength=len(sent))
    return diverted, edges, np.maximum(0., outflow - sent - distributed)


def audit_case(case, head, transfers, depths, result, streams):
    """Reconstruct receipt forcing and check each right against remaining supply."""
    from dataclasses import replace
    from .physics.sfr import SFRPackage

    drn = sorted(case.drn_entries or (), key=_entry_cell)
    if depths:
        adjusted = []
        for (cell, cond, elev), depth in zip(drn, depths, strict=True):
            t = np.clip((head[cell] - elev)/abs(depth), 0., 1.) if depth else 1.
            adjusted.append((cell, cond*(t*t*(2.-t) if depth > 0. else t), elev))
        drn = adjusted
    riv = sorted(case.riv_entries or (), key=_entry_cell)
    finf = [pkg.forcing.finf.copy() for pkg in case.uzf_packages]
    inflow = [pkg.forcing.inflow.copy() for pkg in case.lak_packages]
    outlets = np.cumsum([0] + [pkg.static.noutlets for pkg in case.lak_packages])
    cells = np.cumsum([0] + [pkg.static.n for pkg in case.uzf_packages])
    sent = np.zeros(len(streams))
    received = np.zeros(len(streams))
    supply = streams[:, 1].copy()
    offset = 0
    for pkg in case.sfr_packages:
        out = streams[offset:offset+len(pkg.inflow), 1]
        for src, _, q, _, _ in pkg.diversion_partials(out):
            supply[offset+src] -= q
        offset += len(out)
    remaining = {}
    for row, q in zip(transfers, result.get("mvr_rates", ()), strict=True):
        k, g, i, r, p, j, rule, value, c, level = row
        if k == 0:
            available = supply[i]
            sent[i] += q
        elif k == 1:
            pos = cells[g] + i
            available = result["uzf_rejected"][pos] + result["uzf_gwd"][pos]
        elif k == 2:
            available = -result["lak_simoutrate"][outlets[g]+i]
            dst = case.lak_packages[g].static.lakeout[i]
            if dst >= 0:
                inflow[g][dst] -= q
        elif k == 3:
            cell, cond, elev = drn[i]
            available = cond*(head[cell]-elev)
        elif k == 4:
            cell, cond, stage, bottom = riv[i]
            available = cond*(max(head[cell], bottom)-stage)
        elif k == 5:
            available = c
        else:
            available = c*(head.flat[g]-level)
        left = remaining.get((k, g, i), max(0., available))
        if rule == 0:
            expected = min(left, max(0., available)*value)
        elif rule == 1:
            expected = max(0., left-value)
        elif rule == 2:
            expected = value if left >= value else 0.
        else:
            expected = min(left, value)
        if not np.isclose(q, expected, rtol=2e-12, atol=2e-12):
            raise RuntimeError(f"Invalid MVR transfer {row} at {q}, expected {expected}")
        remaining[k, g, i] = left - expected
        if r == 0:
            received[j] += q
        elif r == 1:
            finf[p][j] += q/case.uzf_packages[p].static.area[j]
        else:
            inflow[p][j] += q

    class AuditStream(SFRPackage):
        def connection_weights(self):
            if not hasattr(self, "retained"):
                return super().connection_weights()
            return super().connection_weights() * self.retained[self.network.connection_sources]

    offset = 0
    packages = []
    for pkg in case.sfr_packages:
        part = slice(offset, offset+len(pkg.inflow))
        audit = AuditStream(**vars(replace(pkg, inflow=pkg.inflow+received[part])))
        fraction = np.divide(sent[part], supply[part], out=np.zeros_like(pkg.inflow), where=supply[part]>0.)
        audit.retained = np.maximum(0., 1.-fraction)
        packages.append(audit)
        offset += len(pkg.inflow)
    uzf = tuple(replace(pkg, forcing=replace(pkg.forcing, finf=v))
                for pkg, v in zip(case.uzf_packages, finf, strict=True))
    lak = tuple(replace(pkg, forcing=replace(pkg.forcing, inflow=v))
                for pkg, v in zip(case.lak_packages, inflow, strict=True))
    return replace(case, drn_entries=tuple(drn) or None, sfr_packages=tuple(packages),
                   uzf_packages=uzf, lak_packages=lak)


def _entry_cell(row):
    return row[0]


def bind_wells(transfers, wells):
    """Rebind pumping after a rate change without merging same-cell wells."""
    rows = []
    for row in transfers:
        if row[:2] == (5, 0):
            if wells is None or row[2] >= len(wells.rates):
                raise ValueError("Missing MVR well")
            row = (*row[:8], max(0., -float(wells.rates[row[2]])), row[9])
        rows.append(row)
    return rows


def attach_stream_rights(schedules):
    """Compile fixed acyclic MVR stream topology into the resident SFR graph."""
    from .physics.sfr import SFRNetwork

    streams = [x for x in schedules if x[0].package_type == "sfr"]
    movers = [x for x in schedules if x[0].package_type == "mvr"]
    if len(streams) != 1 or len(movers) != 1:
        return
    package, periods, controls = streams[0]
    _, rights, _ = movers[0]
    if not rights or not len(rights[0]) or not package.mover.get_data():
        return
    name = package.package_name.lower()
    topology = None
    for rows in rights:
        edges = []
        for row in rows:
            if any(str(row[key]).lower() != name for key in ("pname1", "pname2")):
                return
            edges.append((int(row["id1"]), int(row["id2"]), str(row["mvrtype"]).upper()))
        if topology is not None and topology != edges:
            return
        topology = edges
    old = controls["network"]
    ordinary = [(a, b, w) for b, parents in enumerate(old.predecessors)
                for a, w, right in parents if right < 0]
    try:
        network = SFRNetwork(old.reaches, ordinary, diversions=old.diversions, movers=topology)
    except ValueError:
        # The native fixed-point ledger can also handle repeated or cyclic edges.
        return
    indices = np.flatnonzero(network.diversion_priorities <= 4)
    for k, rows in enumerate(rights):
        entries = []
        for record in periods[k]:
            j = int(record["diversion_index"])
            entries.append(dict(ifno=int(record["ifno"]), sfrsetting=record["sfrsetting"],
                                sfrsetting_data=record["sfrsetting_data"],
                                diversion_index=int(indices[j]) if j >= 0 else -1))
        for row, index in zip(rows, network.mover_indices, strict=True):
            entries.append(dict(ifno=int(row["id1"]), sfrsetting="DIVERSION",
                                sfrsetting_data=row["value"], diversion_index=int(index)))
        periods[k] = entries
        rights[k] = ()
    controls["network"] = network


def publish_stream_rights(step, name, network):
    if network.movers:
        stream = step["sfr_reaches"][name]
        step["mvr_rates"] = [stream["diversion"][int(i)] for i in network.mover_indices]
        for key in ("final_metrics", "physical_acceptance"):
            if key in step:
                step[key]["internal_mvr_rate"] = float(sum(step["mvr_rates"]))
