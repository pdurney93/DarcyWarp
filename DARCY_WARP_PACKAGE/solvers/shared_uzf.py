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
    independent = len(starts) == st.n
    columns = (
        rows[st.cell], None, None, st.landflag, st.area, st.celtop, st.celbot,
        st.surfdep, st.thti, None, st.thtr, st.thts, st.eps, st.vks, f.finf,
        f.pet, f.extdp, f.extwc, f.ha, f.hroot, f.rootact, state.nwav,
        state.watabold, state.wcold, state.landtop, state.petmax,
    )
    # Write each block into its final interleaved allocation. Column stacking
    # followed by a gather allocated two complete temporary soil matrices.
    for start in range(0, st.n, 1024):
        section = slice(start, start + 1024)
        selected = section if independent else order[section]
        block = data[section]
        for col, field in enumerate(columns):
            if field is not None:
                block[:, col] = field[selected]
        block[:, 9] = f.ietflag
        if independent:
            block[:, 1] = end[section]
            block[:, 2] = matrix
    if not independent:
        data[starts, 1] = end
        data[:, 2] = matrix + np.cumsum(cross) - cross
    if not resident:
        if isinstance(state, PackedWaves):
            state = state.snapshot()
        waves = table[wave_start:matrix].reshape(st.n, stride, 10)
        for j, array in enumerate((state.dp, state.th, state.fl, state.sp)):
            waves[:, :, j] = array[order, :stride]
    step.update(soil_start=first, soil_count=st.n, lake_records=table)
    return first + 1 + 4 * (order if independent else np.argsort(order))


def _live_offsets(counts):
    """Map a host checkpoint without requiring an installed GPU client."""
    widths = np.asarray(counts, dtype=np.int64) + 2
    owners = np.repeat(np.arange(widths.size), widths)
    starts = np.cumsum(widths) - widths
    return owners, np.arange(owners.size) - starts[owners]


class PackedWaves:
    """Private accepted Vulkan endpoint in the worker's compact row order.

    Each trajectory owns a new reply. Keeping just the live prefix avoids
    holding the other trajectory fields and repacking padding on the next
    rebind. Public snapshots still return the full rectangular state.
    """

    def __init__(self, st, order, waves, counts, watabold, wcold, landtop, petmax):
        if waves.shape != (int(counts.sum()) + 2 * st.n, 4):
            raise RuntimeError("Invalid packed UZF wave shape")
        # The session has validated every FP64 field of this immutable
        # reply. Its template can only represent uniform row lengths.
        self.deferred = hasattr(waves, "fill_component")
        if self.deferred:
            if waves.soils != st.n or not np.all(4 * (counts + 2) == waves.width):
                raise RuntimeError("Incompatible uniform UZF wave counts")
        elif not np.isfinite(waves).all():
            raise RuntimeError("Invalid packed UZF waves")
        self.wave_capacity = st.capacity
        self.residual = st.thtr
        self.order = order
        # Only a dedicated immutable reply can outlive the worker request
        # without pinning all the heads and diagnostics in the same buffer.
        owner = waves
        while isinstance(owner, np.ndarray):
            owner = owner.base
        if self.deferred or (isinstance(owner, bytes) and len(owner) == waves.nbytes
                             and waves.flags.c_contiguous):
            self.packed = waves
        else:
            self.packed = waves.copy()
        self.nwav = counts
        self.watabold = watabold
        self.wcold = wcold
        self.landtop = landtop
        self.petmax = petmax

    def snapshot(self):
        return self._planes(self.wave_capacity + 8)

    def checkpoint_snapshot(self):
        """Construct the v3 payload without allocating any full padding planes."""
        return self._planes(int(self.nwav.max()) + 3), self.wave_capacity + 8

    def _planes(self, columns):
        n = len(self.nwav)
        uniform = np.all(self.nwav == self.nwav[0])
        if uniform:
            width = int(self.nwav[0]) + 2
            if not self.deferred:
                matrix = self.packed.reshape(n, width, 4)
        else:
            rows, local = _live_offsets(self.nwav[self.order])
            soil = self.order[rows]
        identity = uniform and np.array_equal(self.order, np.arange(n))
        arrays = []
        for j in range(4):
            a = np.zeros((n, columns))
            if j == 1:
                a[:] = self.residual[:, None]
            if self.deferred:
                if identity:
                    self.packed.fill_component(j, a[:, :width])
                else:
                    plane = np.empty((n, width))
                    self.packed.fill_component(j, plane)
                    a[self.order, :width] = plane
            elif identity:
                a[:, :width] = matrix[:, :, j]
            elif uniform:
                a[self.order, :width] = matrix[:, :, j]
            else:
                a[soil, local] = self.packed[:, j]
            arrays.append(a)
        return Uzf6State(*arrays, self.nwav.copy(), self.watabold.copy(),
                         self.wcold.copy(), self.landtop.copy(), self.petmax.copy())


def _capacity(state):
    if hasattr(state, "wave_capacity"):
        return state.wave_capacity
    return state.dp.shape[1] - 8


def seed(pkg, *, compact=False):
    """One committed wave plane per schedule in routing order."""
    order, _, _, _, stride = layout(pkg)
    state = pkg.state
    if isinstance(state, PackedWaves):
        if compact and np.array_equal(order, state.order):
            return state.packed
        state = state.snapshot()
    arrays = (state.dp, state.th, state.fl, state.sp)
    if compact:
        if not np.any(pkg.static.below >= 0) and np.all(state.nwav == state.nwav[0]):
            width = int(state.nwav[0]) + 2
            return np.stack([a[:, :width] for a in arrays], axis=-1).reshape(-1, 4)
        rows, local = _live_offsets(state.nwav[order])
        soil = order[rows]
        return np.column_stack([field[soil, local] for field in arrays])
    if stride > state.dp.shape[1]:
        # DWVK000L clients require padding when a longer trial is reserved.
        values = np.zeros((pkg.static.n, stride, 4))
        for j, array in enumerate(arrays):
            values[:, :array.shape[1], j] = array[order]
        return values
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
    independent = not np.any(st.below >= 0)
    idx = slice(None) if independent else np.argsort(order)
    count = values[:, 17].astype(np.int64)
    if not np.isfinite(values).all() or np.any(
        (count < 1) | (count > st.capacity) | (values[:, 17] != count)
    ):
        raise RuntimeError("Invalid UZF endpoint")
    # A rolling batch publishes the full state only at its terminal
    # endpoint. The importer always splits it before a checkpoint.
    state = None
    if waves is not None:
        roots = idx if independent else order[starts]
        land_cell = st.landflag[roots] != 0
        pet = np.where(land_cell, pkg.forcing.pet[roots], pkg.state.petmax[roots])
        land = np.where(land_cell, st.celtop[roots], pkg.state.landtop[roots])
        history = (
            count[idx],
            values[idx, 16] + datum,
            values[idx, 5].copy() if independent else values[idx, 5],
            land if independent else np.repeat(land, end - starts)[idx],
            pet if independent else np.repeat(pet, end - starts)[idx],
        )
        if waves.ndim == 2:
            state = PackedWaves(st, order, waves, *history)
            if not getattr(case, "_retain_live_waves", False):
                state = state.snapshot()
        else:
            valid = np.arange(st.capacity + 3)[None, :] <= count[:, None] + 1
            arrays = []
            for j in range(4):
                a = np.zeros((st.n, st.capacity + 8))
                if j == 1:
                    a[:] = st.thtr[:, None]
                a[order, : st.capacity + 3] = np.where(
                    valid, waves[:, : st.capacity + 3, j], a[order, : st.capacity + 3]
                )
                if not np.isfinite(a).all():
                    raise RuntimeError("Invalid UZF waves")
                arrays.append(a)
            state = Uzf6State(*arrays, *history)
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
    if independent:
        # Retain just the public planes and groundwater exchange. The other
        # terminal fields already have independent storage in PackedWaves.
        data = np.asfortranarray(values[:, 5:17])
        outflow = values[:, 2].copy()
    else:
        data = values[idx, 5:17]
        outflow = values[idx, 2]
    info = {"uzf_" + name: data[:, j] for j, name in enumerate(names)}
    info["uzf_watab"] = data[:, 11] + datum
    if state is not None:
        info["_accepted_uzf"] = (state,)
    info.update(
        uzf_budget=signed_rate_budget(rates=-values[:, 2]),
        uzf_outflow_gw=outflow,
    )
    return info, table[:first]


def resident_capacity(static, state, steps):
    """Reserve the falling table, trailing fan and ET split for each trial."""
    used = int(state.nwav.max())
    available = _capacity(state)
    needed = min(static.capacity, used + steps * (static.ntrail + 2) + 2)
    if needed <= available:
        return available
    return min(static.capacity, max(needed, 2 * available))


def initial_trial_capacity(static, state, budget):
    """Reserve one additional front when scheduling must use single steps.

    The first advancing front commonly outgrows the seed capacity. Rebuilding
    an entire Vulkan plan for that change is avoidable. Charge only the
    extra slots to the speculative allocation, including the host endpoint.
    Later growth uses the normal committed wave counts.
    """
    from ..physics.uzf6 import _wave_capacity

    available = _capacity(state)
    if available != _wave_capacity(static, 1) or available >= static.capacity:
        return None
    capacity = resident_capacity(static, state, 2)
    if 4 * 32 * static.n * (capacity - available) > budget:
        return None
    return capacity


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
    available = _capacity(state)
    if resident_limit is None and 2 * 120 * st.n * (available + 7) > budget:
        return 1
    if resident_limit is not None:
        if resident_limit < 2:
            return 1
        # Budget the seed, two device trial planes and the host endpoint.
        # Reusing an existing stride does not incur speculative growth.
        for steps in range(min(32, resident_limit), 1, -1):
            cap = resident_capacity(st, state, steps)
            if cap <= available or 4 * 32 * st.n * (cap + 3) <= budget:
                return steps
        return 1
    st, state = _trial_waves(st, state)
    if 2 * 120 * st.n * (st.capacity + 7) > budget:
        return 1
    if st.capacity == pkg.static.capacity:
        return 32
    # At most one trailing fan, a falling table and one ET split per step.
    return max(1, min(32, (st.capacity - int(state.nwav.max()) - 2) // (st.ntrail + 2)))


def bind(case, session, duration, transient, reset, capacity=None):
    from dataclasses import replace

    from ..physics.uzf6 import _trial_waves

    (pkg,) = session.uzf_packages
    state = session.uzf_states[0]
    if capacity is None:
        st, state = _trial_waves(pkg.static, state)
    else:
        st = replace(pkg.static, capacity=capacity)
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
