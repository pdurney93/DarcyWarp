"""Bind kinematic chains and decode accepted DWVK000K histories."""

import numpy as np

from ..physics.uzf6 import Uzf6State, _chains
from ..physics.wel import signed_rate_budget


def layout(pkg):
    st = pkg.static
    if not np.any(st.below >= 0):
        # One independent soil per column is common in regional models.
        # Avoid building and concatenating millions of singleton lists.
        ids = np.arange(st.n)
        return ids, ids, ids + 1, np.zeros(st.n, dtype=np.int64), st.capacity + 3
    chains = _chains(st.below, st.landflag, st.area)
    order = np.concatenate(chains)
    lengths = np.array(list(map(len, chains)))
    end = lengths.cumsum()
    starts = end - lengths
    cross = (np.repeat(end, lengths) - 1 - np.arange(st.n) + 4) // 5
    # ET retry scratch is allocated once in the device workspace.
    stride = st.capacity + 3
    return order, starts, end, cross, stride


def append(case, rows, step):
    if len(case.uzf_packages) != 1:
        raise ValueError("One UZF package per Vulkan schedule is supported")
    (pkg,) = case.uzf_packages
    st, f, state = pkg.static, pkg.forcing, pkg.state
    order, starts, end, cross, stride = layout(pkg)
    prefix = step["lake_records"]
    first = len(prefix)
    wave_start = first + 1 + 4 * st.n
    resident = getattr(case, "_resident_soil", False)
    matrix = wave_start if resident else wave_start + st.n * stride
    table = np.zeros((matrix + int(cross.sum()), 10))
    table[:first] = prefix
    table[first] = [
        st.n,
        st.capacity,
        st.ntrail,
        f.dt,
        f.feps1,
        f.feps2,
        f.steady,
        f.reset_waves,
        f.iseepflag,
        f.igwetflag,
    ]
    data = table[first + 1 : wave_start].reshape(st.n, 40)
    data[:, 0] = rows[st.cell[order]]
    data[starts, 1] = end
    data[:, 2] = matrix + np.cumsum(cross) - cross
    data[:, 3:9] = np.column_stack(
        (st.landflag, st.area, st.celtop, st.celbot, st.surfdep, st.thti)
    )[order]
    data[:, 9] = f.ietflag
    data[:, 10:26] = np.column_stack(
        (
            st.thtr,
            st.thts,
            st.eps,
            st.vks,
            f.finf,
            f.pet,
            f.extdp,
            f.extwc,
            f.ha,
            f.hroot,
            f.rootact,
            state.nwav,
            state.watabold,
            state.wcold,
            state.landtop,
            state.petmax,
        )
    )[order]
    if not resident:
        waves = table[wave_start:matrix].reshape(st.n, stride, 10)
        for j, array in enumerate((state.dp, state.th, state.fl, state.sp)):
            waves[:, :, j] = array[order, :stride]
    step.update(soil_start=first, soil_count=st.n, lake_records=table)
    return first + 1 + 4 * np.argsort(order)


def seed(pkg, *, compact=False):
    """One committed wave plane per schedule in routing order."""
    order, _, _, _, stride = layout(pkg)
    state = pkg.state
    arrays = (state.dp, state.th, state.fl, state.sp)
    if compact:
        from gpu_execution.finite_volume import live_wave_indices

        rows, local = live_wave_indices(state.nwav[order])
        soil = order[rows]
        return np.column_stack([field[soil, local] for field in arrays])
    if np.any(pkg.static.below >= 0):
        return np.stack([a[order, :stride] for a in arrays], axis=-1)
    return np.stack([a[:, :stride] for a in arrays], axis=-1)


def endpoint(case, records, datum, *, resident=False, terminal=None):
    (pkg,) = case.uzf_packages
    st = pkg.static
    order, starts, end, cross, stride = layout(pkg)
    table = np.asarray(records).reshape(-1, 5)
    first = len(table) - int(cross.sum()) - st.n * (4 if resident else stride + 4) - 1
    start = first + 1 + st.n * 4
    waves = (
        terminal
        if resident
        else table[start : start + st.n * stride].reshape(st.n, stride, 5)
    )
    values = table[first + 1 : start].reshape(st.n, 20)
    idx = np.argsort(order)
    count = values[:, 17].astype(np.int64)
    if not np.isfinite(values).all() or np.any(
        (count < 1) | (count > st.capacity) | (values[:, 17] != count)
    ):
        raise RuntimeError("Invalid UZF endpoint")
    # A rolling batch publishes the full state only at its terminal
    # endpoint. The importer always splits it before a checkpoint.
    state = None
    if waves is not None:
        arrays = []
        if waves.ndim == 2:
            from gpu_execution.finite_volume import live_wave_indices

            rows, local = live_wave_indices(count)
            soil = order[rows]
            if waves.shape != (len(rows), 4) or not np.isfinite(waves).all():
                raise RuntimeError("Invalid packed UZF waves")
        else:
            valid = np.arange(st.capacity + 3)[None, :] <= count[:, None] + 1
        for j in range(4):
            a = np.zeros((st.n, st.capacity + 8))
            if j == 1:
                a[:] = st.thtr[:, None]
            if waves.ndim == 2:
                a[soil, local] = waves[:, j]
            else:
                a[order, : st.capacity + 3] = np.where(
                    valid, waves[:, : st.capacity + 3, j], a[order, : st.capacity + 3]
                )
                if not np.isfinite(a).all():
                    raise RuntimeError("Invalid UZF waves")
            arrays.append(a)
        roots = order[starts]
        pet = np.where(
            st.landflag[roots] != 0, pkg.forcing.pet[roots], pkg.state.petmax[roots]
        )
        land = np.where(
            st.landflag[roots] != 0, st.celtop[roots], pkg.state.landtop[roots]
        )
        state = Uzf6State(
            *arrays,
            count[idx],
            values[idx, 16] + datum,
            values[idx, 5],
            np.repeat(land, end - starts)[idx],
            np.repeat(pet, end - starts)[idx],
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
    )
    info = {"uzf_" + name: values[idx, j] for j, name in enumerate(names, 5)}
    info["uzf_watab"] = values[idx, 16] + datum
    if state is not None:
        info["_accepted_uzf"] = (state,)
    info.update(
        uzf_budget=signed_rate_budget(rates=-values[:, 2]),
        uzf_outflow_gw=values[idx, 2],
    )
    return info, table[:first]


def steps_available(session, budget, resident_limit=None):
    """Keep the wave stride fixed through the longest safe resident batch."""
    from ..physics.uzf6 import _trial_waves

    if len(session.uzf_packages) != 1:
        return 1
    (pkg,) = session.uzf_packages
    # Reject oversized batches before materialising a single extra plane
    # or growing a duplicate wave state just to measure its size.
    state = session.uzf_states[0]
    st = pkg.static
    available = state.dp.shape[1] - 8
    if resident_limit is None and 2 * 120 * st.n * (available + 7) > budget:
        return 1
    if resident_limit is not None:
        if resident_limit < 2:
            return 1
        # Growth is handled by bind(). Bound batch size without copying
        # a possibly large wave plane just to determine the new stride.
        from ..physics.uzf6 import _wave_capacity

        used = int(state.nwav.max())
        needed = _wave_capacity(st, used)
        cap = (
            available
            if needed <= available
            else min(st.capacity, max(needed, 2 * available))
        )
        if cap == st.capacity:
            return min(32, resident_limit)
        return max(1, min(32, resident_limit, (cap - used - 2) // (st.ntrail + 2)))
    st, state = _trial_waves(st, state)
    if 2 * 120 * st.n * (st.capacity + 7) > budget:
        return 1
    if st.capacity == pkg.static.capacity:
        return 32
    # At most one trailing fan, a falling table and one ET split per step.
    return max(1, min(32, (st.capacity - int(state.nwav.max()) - 2) // (st.ntrail + 2)))


def bind(case, session, duration, transient, reset):
    from dataclasses import replace

    from ..physics.uzf6 import _trial_waves

    (pkg,) = session.uzf_packages
    st, state = _trial_waves(pkg.static, session.uzf_states[0])
    forcing = replace(pkg.forcing, dt=duration, steady=not transient, reset_waves=reset)
    case.uzf_packages = (replace(pkg, state=state, static=st, forcing=forcing),)
    case.mvr = session.mvr
    case.drn_depths = session.drn_depths


def center_elevations(inputs, case):
    """Use a nearby vertical origin for high relief UZF runs.

    All lengths, head differences, conductivities and flux tolerances stay in
    model units. A change of origin reduces cancellation when storage and
    shallow drains compete with a large absolute elevation.
    """
    steps = inputs["periods"]
    if (
        case.uzf_packages[0].forcing.steady
        or getattr(case, "lak_packages", ())
        or case.evt_entries is not None
    ):
        return 0.0
    top = case.uzf_packages[0].static.celtop
    datum = float(np.rint(np.median(top)))
    if abs(datum) <= max(100.0, 2 * np.ptp(top)):
        return 0.0
    inputs["initial"] = inputs["initial"] - datum
    bottom, thickness = inputs["mobility"]
    inputs["mobility"] = (bottom - datum, thickness)
    for step in steps:
        for key in ("previous", "ambient", "prescribed"):
            if key in step:
                step[key] = step[key] - datum
        if "exchanges" in step:
            exchanges = step["exchanges"].copy()
            exchanges[:, 2] -= datum
            exchanges[exchanges[:, 4] != 0, 3] -= datum
            step["exchanges"] = exchanges
        records = step["lake_records"]
        reaches, _, edges, providers = records[0, :4].astype(int)
        records[1 : 1 + reaches, 2] -= datum
        start = 1 + 2 * reaches + edges
        boundaries = records[start : start + providers]
        boundaries[boundaries[:, 1] != 5, 3] -= datum
        boundaries[boundaries[:, 1] == 4, 4] -= datum
        begin = step["soil_start"] + 1
        soil = records[begin : begin + 4 * step["soil_count"]].reshape(-1, 40)
        soil[:, [5, 6, 22, 24]] -= datum
    return datum


def retryable(failure):
    """Only a rejected solve can be retried with a different starting head."""
    reason = str(failure)
    return reason == "line search failed" or reason.startswith("Krylov budget ")
