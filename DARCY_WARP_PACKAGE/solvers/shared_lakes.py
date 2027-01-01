"""Prepare LAK geometry for the native DWVK000J storage operator."""

from dataclasses import replace

import numpy as np

from ..physics.lak6 import Lak6State


def bind(case, session, duration, transient):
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
    if len(case.lak_packages) != 1 or case.sfr_packages:
        raise ValueError("Native lake schedule requires one LAK and no channels")
    (pkg,) = case.lak_packages
    st, f = pkg.static, pkg.forcing
    if st.noutlets or np.any(st.ictype > 1):
        raise ValueError("Native lake schedule excludes outlets and embedded contacts")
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
    return dict(lake_count=st.nlakes, lake_records=table)


def endpoint(case, records):
    from ..physics.wel import signed_rate_budget

    (pkg,) = case.lak_packages
    n = pkg.static.nlakes
    table = np.asarray(records).reshape(-1, 5)
    if (
        table.shape != (2 * n + pkg.static.nconn + len(pkg.static.tabstage), 5)
        or not np.isfinite(table).all()
    ):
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
    result = dict(zip(names, values.T, strict=True))
    flow = table[2 * n : 2 * n + pkg.static.nconn, 2].copy()
    result.update(
        lak_outflow_gw=flow,
        lak_budget=signed_rate_budget(rates=-flow),
        lak_simoutrate=np.empty(0),
        _accepted_lakes=(Lak6State(stage=values[:, 0].copy()),),
    )
    return result
