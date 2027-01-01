# SPDX-License-Identifier: AGPL-3.0-or-later
"""MODFLOW 6.6.2 LAK6 lake stage balance, outlets and groundwater exchange.

Implements gwf-lak.f90 lake volume/stage relations, connection conductances,
available-water limits, outlets and the joint lake Newton/bisection solver.
conn_flow and outflow_gw are positive out of groundwater into the lake.
"""

from dataclasses import dataclass, replace
import math

import numpy as np

from .mf6_smoothing import DPREC, quadratic_saturation

DSAME = 100.0 * DPREC
DNODATA = 3.0e30
DEM5 = 1.0e-5
DEM6 = 1.0e-6
DEP20 = 1.0e20
DGRAVITY = 9.80665
DCD = 0.61
DP999 = 0.999

_TYPE_MAP = {"vertical": 0, "horizontal": 1, "embeddedh": 2, "embeddedv": 3}
_OUTTYPE_MAP = {"specified": 0, "manning": 1, "weir": 2}
_STATUS_MAP = {"active": 1, "inactive": 0, "constant": -1}


def status_code(value):
    """Return MF6 LAK iboundpak status code (1 active, 0 inactive, -1 constant)."""
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv not in (1, 0, -1):
            raise ValueError("LAK STATUS must be active, inactive or constant")
        return iv
    key = str(value).strip().lower()
    if key not in _STATUS_MAP:
        raise ValueError(f"Unknown LAK STATUS {value!r}")
    return _STATUS_MAP[key]


def _is_close(a, b):
    if a == b:
        return True
    return abs(a - b) <= DSAME * max(abs(a), abs(b))


def _lin_interp(x, y, z):
    n = len(x)
    if z <= x[0]:
        return y[0]
    if z > x[n - 1]:
        dx = x[n - 1] - x[n - 2]
        dydx = (y[n - 1] - y[n - 2]) / dx if abs(dx) > 0.0 else 0.0
        return y[n - 1] + dydx * (z - x[n - 1])
    for i in range(1, n):
        if x[i - 1] <= z <= x[i]:
            dx = x[i] - x[i - 1]
            dydx = (y[i] - y[i - 1]) / dx if abs(dx) > 0.0 else 0.0
            return y[i - 1] + dydx * (z - x[i - 1])
    return 0.0


def _conductance(area, length, leakance, conductivity):
    """Combine lakebed and aquifer resistances in series."""
    resistance = length / conductivity if conductivity > 0. else 0.
    if _is_close(leakance, DNODATA):
        if resistance <= 0.:
            raise ValueError("LAK DNODATA bedleak requires positive aquifer conductance")
        return area / resistance
    if leakance > 0. and resistance > 0.:
        return area / (1. / leakance + resistance)
    return 0.


@dataclass(frozen=True)
class Lak6Static:
    """Static LAK lake, connection, table and outlet data."""

    nlakes: int
    noutlets: int
    nconn: int
    conn_lake: np.ndarray
    conn_offsets: np.ndarray
    conn_cell: np.ndarray
    ictype: np.ndarray
    telev: np.ndarray
    belev: np.ndarray
    warea0: np.ndarray
    sarea0: np.ndarray
    satcond: np.ndarray
    bedleak: np.ndarray
    connlen: np.ndarray
    connwidth: np.ndarray
    resistance_length: np.ndarray
    icelltype: np.ndarray
    lakebot: np.ndarray
    laketop: np.ndarray
    sareamax: np.ndarray
    tab_offsets: np.ndarray
    tabstage: np.ndarray
    tabvolume: np.ndarray
    tabsarea: np.ndarray
    tabwarea: np.ndarray
    lakein: np.ndarray
    lakeout: np.ndarray
    iouttype: np.ndarray
    outinvert0: np.ndarray
    outwidth0: np.ndarray
    outrough0: np.ndarray
    outslope0: np.ndarray
    strt: np.ndarray
    surfdep: float
    convlength: float
    convtime: float
    outdmax: float
    igwhcopt: int
    inewton: int
    maxlakit: int
    dmaxchg: float
    delh: float
    layer_stride: int
    ncells: int

    def with_conductivity(self, k_h, k_v):
        kh, kv = np.ravel(k_h), np.ravel(k_v)
        satcond = np.empty(self.nconn)
        for j, cell in enumerate(self.conn_cell):
            k = kv[cell] if self.ictype[j] in (0, 3) else kh[cell]
            satcond[j] = _conductance(self.warea0[j], self.resistance_length[j], self.bedleak[j], k)
        return replace(self, satcond=satcond)

    @classmethod
    def create(cls, *, nlakes, conn_lake, conn_cell, ictype, bedleak, belev, telev,
               connlen, connwidth, top, bot, area, icelltype, k_h, k_v=None,
               strt, outlets=None, tables=None, surfdep=0.0, convlength=1.0,
               convtime=1.0, outdmax=0.0, igwhcopt=0, inewton=0, maxlakit=100,
               dmaxchg=1.0e-5, layer_stride=0, ncells=0):
        """Build validated static LAK data from 0-based connection arrays.

        :param nlakes: Number of lakes.
        :param conn_lake: Zero-based lake index per connection.
        :param conn_cell: Zero-based flat GWF cell index per connection.
        :param ictype: Connection type codes or names per connection.
        :param bedleak: Lakebed leakance per connection ('none' or DNODATA allowed).
        :param belev: Connection bottom elevation input per connection.
        :param telev: Connection top elevation input per connection.
        :param connlen: Connection length per connection.
        :param connwidth: Connection width per connection.
        :param top: GWF cell top elevations indexed by flat cell index.
        :param bot: GWF cell bottom elevations indexed by flat cell index.
        :param area: GWF cell horizontal areas indexed by flat cell index.
        :param icelltype: GWF NPF icelltype indexed by flat cell index.
        :param k_h: GWF horizontal K11 indexed by flat cell index.
        :param k_v: GWF vertical K33 indexed by flat cell index (defaults to k_h).
        :param strt: Initial lake stage per lake (0-based lake order).
        :param outlets: Optional dict with 0-based lakein, lakeout (-1 external),
            iouttype (0/1/2 or name), invert, width, rough, slope sequences.
        :param tables: Optional sequence of nlakes entries; None or rows of
            (stage, volume, surface_area[, wetted_area]) per 0-based lake.
        """
        nl = int(nlakes)
        lc_raw = np.asarray(conn_lake, dtype=np.int64).ravel()
        cc_raw = np.asarray(conn_cell, dtype=np.int64).ravel()
        nc = len(lc_raw)
        if nl < 1 or nc < 1:
            raise ValueError("LAK requires at least one lake and one connection")
        if np.any((lc_raw < 0) | (lc_raw >= nl)) or np.any((cc_raw < 0) | (cc_raw >= len(top))):
            raise ValueError("LAK connection lake or cell index outside valid range")
        ity_raw = np.array([_TYPE_MAP[str(v).strip().lower()] if isinstance(v, str) else int(v) for v in ictype], dtype=np.int64)
        if len(ity_raw) != nc or np.any((ity_raw < 0) | (ity_raw > 3)):
            raise ValueError("LAK connection type must be 0..3")

        perm = np.argsort(lc_raw, kind="stable")
        lc, cc, ity = lc_raw[perm], cc_raw[perm], ity_raw[perm]
        offsets = np.zeros(nl + 1, dtype=np.int64)
        for n in range(nl):
            offsets[n + 1] = offsets[n] + int(np.sum(lc == n))
            if offsets[n + 1] == offsets[n]:
                raise ValueError(f"Lake {n} has zero connections")
        for n in range(nl):
            if offsets[n + 1] - offsets[n] != 1 and np.any(ity[offsets[n]:offsets[n + 1]] >= 2):
                raise ValueError("Embedded LAK lakes require exactly one connection")

        def arr(v):
            a = np.asarray(v, dtype=np.float64).ravel()[perm]
            if len(a) != nc:
                raise ValueError("LAK per-connection parameter length mismatch")
            return a

        belev_in, telev_in, clen, cwid = arr(belev), arr(telev), arr(connlen), arr(connwidth)
        bed_vals = np.asarray(bedleak, dtype=object).ravel()[perm]
        bed = np.zeros(nc)
        for j, v in enumerate(bed_vals):
            if isinstance(v, str) and v.strip().upper() in ("NONE", "DNODATA"):
                bed[j] = DNODATA
            else:
                fv = float(v)
                bed[j] = DNODATA if _is_close(fv, DNODATA) else fv
        if np.any(bed[bed != DNODATA] < 0.0):
            raise ValueError("LAK bedleak must be >= 0 or NONE")

        top_a = np.asarray(top, dtype=np.float64).ravel()
        bot_a = np.asarray(bot, dtype=np.float64).ravel()
        area_a = np.asarray(area, dtype=np.float64).ravel()
        ict_a = np.asarray(icelltype, dtype=np.int64).ravel()
        kh_a = np.asarray(k_h, dtype=np.float64).ravel()
        kv_a = kh_a if k_v is None else np.asarray(k_v, dtype=np.float64).ravel()

        telev_p, belev_p = telev_in.copy(), belev_in.copy()
        lakebot = np.full(nl, DEP20)
        laketop = np.full(nl, -DEP20)
        for j in range(nc):
            cell = int(cc[j])
            t_cell, b_cell = float(top_a[cell]), float(bot_a[cell])
            tp, n = int(ity[j]), int(lc[j])
            if tp == 0:
                telev_p[j] = t_cell + float(surfdep)
                belev_p[j] = t_cell
                lakebot[n] = min(belev_p[j], lakebot[n])
            elif tp == 1:
                if belev_in[j] == telev_in[j]:
                    telev_p[j] = t_cell
                    belev_p[j] = b_cell
                elif belev_in[j] < telev_in[j] and belev_in[j] >= b_cell and telev_in[j] <= t_cell:
                    telev_p[j], belev_p[j] = telev_in[j], belev_in[j]
                else:
                    raise ValueError(f"Invalid LAK horizontal connection elevations at index {j}")
                lakebot[n] = min(belev_p[j], lakebot[n])
                laketop[n] = max(telev_p[j], laketop[n])
            else:
                telev_p[j] = t_cell
                belev_p[j] = b_cell
                lakebot[n] = b_cell
        for n in range(nl):
            if laketop[n] == -DEP20:
                laketop[n] = lakebot[n] + 100.0

        tab_s, tab_v, tab_sa, tab_wa = [], [], [], []
        tab_offsets = np.zeros(nl + 1, dtype=np.int64)
        if tables is not None and len(tables) != nl:
            raise ValueError("LAK tables sequence must have length nlakes")
        for n in range(nl):
            rows = None if tables is None else tables[n]
            if rows is not None:
                rows = list(rows)
                if not rows:
                    raise ValueError("LAK table must have at least one row")
                embedded = bool(ity[offsets[n]] in (2, 3))
                base = len(tab_s)
                for r in rows:
                    if len(r) < 3:
                        raise ValueError("LAK table rows need stage, volume and surface area")
                    tab_s.append(float(r[0]))
                    tab_v.append(float(r[1]))
                    tab_sa.append(float(r[2]))
                    tab_wa.append(float(r[3]) if (embedded and len(r) >= 4) else 0.0)
                if np.any(np.diff(np.asarray(tab_s[base:], dtype=np.float64)) <= 0.0):
                    raise ValueError(f"LAK table stage entries not increasing for lake {n}")
            tab_offsets[n + 1] = len(tab_s)

        for n in range(nl):
            i0, i1 = int(tab_offsets[n]), int(tab_offsets[n + 1])
            if ity[offsets[n]] in (2, 3) and i1 > i0:
                for r in range(i0, i1):
                    if tab_v[r] * tab_sa[r] * tab_wa[r] > 0.0:
                        break
                    lakebot[n] = tab_s[r]
                    belev_p[offsets[n]] = tab_s[r]

        sarea0 = np.zeros(nc)
        warea0 = np.zeros(nc)
        resistance_length = np.zeros(nc)
        satcond = np.zeros(nc)
        sareamax = np.zeros(nl)
        for j in range(nc):
            cell = int(cc[j])
            tp = int(ity[j])
            t_cell, b_cell = float(top_a[cell]), float(bot_a[cell])
            if tp == 0:
                aj = float(area_a[cell])
                sarea0[j] = aj
                warea0[j] = aj
                k = float(kv_a[cell])
                length = 0.5 * (t_cell - b_cell)
            elif tp == 1:
                aj = (telev_p[j] - belev_p[j]) * cwid[j]
                if t_cell == telev_p[j] and b_cell == belev_p[j] and ict_a[cell] == 0:
                    aj = (t_cell - b_cell) * cwid[j]
                warea0[j] = aj
                k = float(kh_a[cell])
                length = float(clen[j])
            elif tp == 2:
                aj = 1.0
                warea0[j] = aj
                k = float(kh_a[cell])
                length = float(clen[j])
            else:
                aj = 1.0
                warea0[j] = aj
                k = float(kv_a[cell])
                length = float(clen[j])
            resistance_length[j] = length
            satcond[j] = _conductance(aj, length, bed[j], k)
        for n in range(nl):
            if ity[offsets[n]] in (2, 3):
                i1 = int(tab_offsets[n + 1])
                if i1 > int(tab_offsets[n]):
                    sareamax[n] = tab_sa[i1 - 1]
            else:
                for j in range(int(offsets[n]), int(offsets[n + 1])):
                    sareamax[n] += sarea0[j] if ity[j] == 0 else 0.0

        if outlets is None:
            lakein = np.zeros(0, dtype=np.int64)
            lakeout = np.zeros(0, dtype=np.int64)
            iouttype = np.zeros(0, dtype=np.int64)
            outinvert0 = outwidth0 = outrough0 = outslope0 = np.zeros(0)
        else:
            lakein = np.asarray(outlets["lakein"], dtype=np.int64).ravel()
            lakeout = np.asarray(outlets["lakeout"], dtype=np.int64).ravel()
            iouttype = np.array([_OUTTYPE_MAP[str(v).strip().lower()] if isinstance(v, str) else int(v)
                                 for v in outlets["iouttype"]], dtype=np.int64)
            if len(lakeout) != len(lakein) or len(iouttype) != len(lakein):
                raise ValueError("LAK outlet arrays length mismatch")
            if np.any((lakein < 0) | (lakein >= nl)) or np.any((lakeout < -1) | (lakeout >= nl)) or np.any(lakeout == lakein):
                raise ValueError("LAK outlet lake index invalid")
            outinvert0 = np.asarray(outlets["invert"], dtype=np.float64).ravel().copy()
            outwidth0 = np.asarray(outlets["width"], dtype=np.float64).ravel().copy()
            outrough0 = np.asarray(outlets["rough"], dtype=np.float64).ravel().copy()
            outslope0 = np.asarray(outlets["slope"], dtype=np.float64).ravel().copy()
        nout = len(lakein)
        strt_a = np.asarray(strt, dtype=np.float64).ravel()
        if len(strt_a) != nl:
            raise ValueError("LAK strt must have length nlakes")
        return cls(
            nlakes=nl, noutlets=nout, nconn=nc, conn_lake=lc,
            conn_offsets=offsets, conn_cell=cc, ictype=ity, telev=telev_p,
            belev=belev_p, warea0=warea0, sarea0=sarea0, satcond=satcond,
            bedleak=bed, connlen=clen, connwidth=cwid, resistance_length=resistance_length,
            icelltype=ict_a, lakebot=lakebot, laketop=laketop, sareamax=sareamax,
            tab_offsets=tab_offsets, tabstage=np.asarray(tab_s, dtype=np.float64),
            tabvolume=np.asarray(tab_v, dtype=np.float64), tabsarea=np.asarray(tab_sa, dtype=np.float64),
            tabwarea=np.asarray(tab_wa, dtype=np.float64), lakein=lakein, lakeout=lakeout,
            iouttype=iouttype, outinvert0=outinvert0, outwidth0=outwidth0,
            outrough0=outrough0, outslope0=outslope0, strt=strt_a,
            surfdep=float(surfdep), convlength=float(convlength), convtime=float(convtime),
            outdmax=float(outdmax), igwhcopt=int(igwhcopt), inewton=int(inewton),
            maxlakit=int(maxlakit), dmaxchg=float(dmaxchg), delh=DP999 * float(dmaxchg),
            layer_stride=int(layer_stride), ncells=int(ncells or len(top_a)),
        )


@dataclass(frozen=True)
class Lak6Forcing:
    """Per-step LAK period forcing resolved by inheritance over stress periods."""

    iboundpak: np.ndarray
    stage_spec: np.ndarray
    rainfall: np.ndarray
    evaporation: np.ndarray
    runoff: np.ndarray
    inflow: np.ndarray
    withdrawal: np.ndarray
    outrate: np.ndarray
    outinvert: np.ndarray
    outwidth: np.ndarray
    outrough: np.ndarray
    outslope: np.ndarray
    gwfiss: int
    dt: float

    @classmethod
    def create(cls, static, *, iboundpak=None, stage_spec=None, rainfall=None,
               evaporation=None, runoff=None, inflow=None, withdrawal=None,
               outrate=None, outinvert=None, outwidth=None, outrough=None,
               outslope=None, steady=False, dt=1.0, gwfiss=None):
        """Create validated per-step LAK forcing arrays.

        :param static: Lak6Static static data.
        :param iboundpak: Lake status codes (default all active).
        :param stage_spec: Specified stage for constant-status lakes.
        :param steady: GWF steady stress period flag (sets gwfiss when gwfiss None).
        :param dt: Step length delt (> 0 also on steady steps).
        """
        nl, nout = static.nlakes, static.noutlets

        def larr(v, default):
            val = default if v is None else v
            return np.array(np.broadcast_to(np.asarray(val, dtype=np.float64), (nl,)), dtype=np.float64)

        def oarr(v, default):
            val = default if v is None else v
            return np.array(np.broadcast_to(np.asarray(val, dtype=np.float64), (nout,)), dtype=np.float64)

        ib = np.array(np.broadcast_to(np.asarray(1 if iboundpak is None else iboundpak, dtype=np.int64), (nl,)), dtype=np.int64)
        if np.any((ib != 1) & (ib != 0) & (ib != -1)):
            raise ValueError("LAK iboundpak values must be 1, 0 or -1")
        dt_val = float(dt)
        if not dt_val > 0.0:
            raise ValueError("LAK requires positive step dt")
        rain, evap = larr(rainfall, 0.0), larr(evaporation, 0.0)
        ro, qin, wr = larr(runoff, 0.0), larr(inflow, 0.0), larr(withdrawal, 0.0)
        for name, a in (("rainfall", rain), ("evaporation", evap), ("runoff", ro), ("inflow", qin), ("withdrawal", wr)):
            if np.any(~np.isfinite(a)) or np.any(a < 0.0):
                raise ValueError(f"LAK {name} must be finite and nonnegative")
        rate = oarr(outrate, 0.0)
        inv = oarr(outinvert, static.outinvert0)
        wid = oarr(outwidth, static.outwidth0)
        rgh = oarr(outrough, static.outrough0)
        slp = oarr(outslope, static.outslope0)
        omat = np.column_stack((rate, inv, wid, rgh, slp)) if nout else np.zeros((0, 5))
        if not np.all(np.isfinite(omat)):
            raise ValueError("LAK outlet forcing must be finite")
        gw_iss = (1 if steady else 0) if gwfiss is None else int(gwfiss)
        return cls(ib, larr(stage_spec, 0.0), rain, evap, ro, qin, wr, rate, inv, wid, rgh, slp, gw_iss, dt_val)


@dataclass
class Lak6State:
    """Committed end-of-step LAK stages (xnewpak from previous step)."""

    stage: np.ndarray


@dataclass(frozen=True)
class Lak6Result:
    """Solved LAK stages, connection flows and lake budget terms.

    conn_flow and outflow_gw per connection are positive out of groundwater
    into the lake. tangent_cells/tangent_diag give the per-cell exchange
    diagonal on free connected cells and cross_tangent holds off-diagonal
    (row_cell, col_cell, d(outflow_gw_row)/d(h_col)) triplets. The remaining
    arrays are per-lake volumetric rates matching LAK budget terms.
    """

    stage: np.ndarray
    simoutrate: np.ndarray
    conn_flow: np.ndarray
    conn_cell: np.ndarray
    outflow_gw: np.ndarray
    tangent_cells: np.ndarray
    tangent_diag: np.ndarray
    cross_tangent: tuple
    hcof: np.ndarray
    rhs: np.ndarray
    precip: np.ndarray
    evap: np.ndarray
    withr: np.ndarray
    qsto: np.ndarray
    ext_outlet: np.ndarray
    chterm: np.ndarray
    volume: np.ndarray
    next_state: Lak6State


@dataclass(frozen=True)
class Lak6Package:
    """One LAK package step: static data, step forcing and optional start state."""

    static: Lak6Static
    forcing: Lak6Forcing
    state: Lak6State | None = None


def initial_lak6_state(static):
    """Return initial LAK state from packagedata strt.

    :param static: Lak6Static static data.
    """
    s = static.strt.astype(np.float64).copy()
    return Lak6State(stage=s)


class _LakSolver:
    """Scalar LAK stage solver mirroring gwf-lak.f90 routines for one step."""

    def __init__(self, st, f, state, h, ibound):
        self.st = st
        self.f = f
        self.delt = f.dt
        self.gwfiss = f.gwfiss
        self.nl = st.nlakes
        self.nout = st.noutlets
        self.ity = st.ictype.tolist()
        self.tele = st.telev.tolist()
        self.bel = st.belev.tolist()
        self.wa0 = st.warea0.tolist()
        self.sa0 = st.sarea0.tolist()
        self.scond = st.satcond.tolist()
        self.conn_lake = st.conn_lake.tolist()
        self.conn_off = st.conn_offsets.tolist()
        self.lakebot = st.lakebot.tolist()
        self.laketop = st.laketop.tolist()
        self.sareamax = st.sareamax.tolist()
        self.tab_off = st.tab_offsets.tolist()
        self.tab_s = st.tabstage.tolist()
        self.tab_v = st.tabvolume.tolist()
        self.tab_sa = st.tabsarea.tolist()
        self.tab_wa = st.tabwarea.tolist()
        self.lakein = st.lakein.tolist()
        self.lakeout = st.lakeout.tolist()
        self.iouttype = st.iouttype.tolist()
        self.outinvert = f.outinvert.tolist()
        self.outwidth = f.outwidth.tolist()
        self.outrough = f.outrough.tolist()
        self.outslope = f.outslope.tolist()
        self.outrate = f.outrate.tolist()
        self.rain = f.rainfall.tolist()
        self.evap_in = f.evaporation.tolist()
        self.ro = f.runoff.tolist()
        self.qin = f.inflow.tolist()
        self.wr_in = f.withdrawal.tolist()
        self.iboundpak = f.iboundpak.tolist()
        self.stage_spec = f.stage_spec.tolist()
        self.convlength = st.convlength
        self.convtime = st.convtime
        self.outdmax = st.outdmax
        self.igwhcopt = st.igwhcopt
        self.inewton = st.inewton
        self.maxlakit = st.maxlakit
        self.dmaxchg = st.dmaxchg
        self.delh = st.delh
        self.h = np.asarray(h, dtype=np.float64).ravel().tolist()
        self.ibound = np.asarray(ibound, dtype=np.int64).ravel().tolist()
        self.icelltype_np = st.icelltype

        stride = st.layer_stride
        ncells = st.ncells
        ib_arr = self.ibound
        cell_eff = []
        for j in range(st.nconn):
            c0 = int(st.conn_cell[j])
            if self.ity[j] == 0 and stride > 0 and ib_arr[c0] == 0:
                c = c0
                while True:
                    m = c + stride
                    if m >= ncells:
                        break
                    c = m
                    if ib_arr[c] != 0:
                        break
                c0 = c
            cell_eff.append(c0)
        self.cell_eff = cell_eff

        self.xoldpak = list(state.stage)
        self.xnewpak = list(state.stage)
        for n in range(self.nl):
            if self.iboundpak[n] < 0:
                self.xnewpak[n] = self.stage_spec[n]
        self.simoutrate = [0.0] * self.nout
        self.hcof = [0.0] * st.nconn
        self.rhs = [0.0] * st.nconn
        self.seep_out = [0.0] * self.nl
        self.precip_out = [0.0] * self.nl
        self.evap_out = [0.0] * self.nl
        self.withr_out = [0.0] * self.nl

    def cond_head(self, j, stage, head):
        topl = self.tele[j]
        ss = min(stage, topl)
        hh = min(head, topl)
        if self.igwhcopt > 0:
            return hh
        if self.inewton > 0:
            return max(ss, hh)
        return 0.5 * (ss + hh)

    def conn_warea(self, j, stage, head):
        topl = self.tele[j]
        botl = self.bel[j]
        vv = self.cond_head(j, stage, head)
        if self.ity[j] in (2, 3):
            if vv > topl:
                vv = topl
            n = self.conn_lake[j]
            i0, i1 = self.tab_off[n], self.tab_off[n + 1]
            if vv <= self.tab_s[i0]:
                return self.tab_wa[i0]
            if vv >= self.tab_s[i1 - 1]:
                return self.tab_wa[i1 - 1]
            return _lin_interp(self.tab_s[i0:i1], self.tab_wa[i0:i1], vv)
        cell = self.cell_eff[j]
        sat = 1.0 if int(self.icelltype_np[cell]) == 0 else quadratic_saturation(topl, botl, vv)
        return sat * self.wa0[j]

    def sarea(self, n, stage):
        i0, i1 = self.tab_off[n], self.tab_off[n + 1]
        if i1 > i0:
            if stage <= self.tab_s[i0]:
                return self.tab_sa[i0]
            if stage >= self.tab_s[i1 - 1]:
                return self.tab_sa[i1 - 1]
            return _lin_interp(self.tab_s[i0:i1], self.tab_sa[i0:i1], stage)
        s = 0.0
        for j in range(self.conn_off[n], self.conn_off[n + 1]):
            sat = quadratic_saturation(self.tele[j], self.bel[j], stage)
            s += sat * self.sa0[j]
        return s

    def vol(self, n, stage):
        i0, i1 = self.tab_off[n], self.tab_off[n + 1]
        if i1 > i0:
            if stage <= self.tab_s[i0]:
                return self.tab_v[i0]
            if stage >= self.tab_s[i1 - 1]:
                return self.tab_v[i1 - 1] + (stage - self.tab_s[i1 - 1]) * self.tab_sa[i1 - 1]
            return _lin_interp(self.tab_s[i0:i1], self.tab_v[i0:i1], stage)
        volume = 0.0
        for j in range(self.conn_off[n], self.conn_off[n + 1]):
            topl, botl = self.tele[j], self.bel[j]
            sat = quadratic_saturation(topl, botl, stage)
            sa = sat * self.sa0[j]
            if stage < botl:
                v = 0.0
            elif stage < topl:
                v = sa * (stage - botl)
            else:
                v = sa * (topl - botl) + sa * (stage - topl)
            volume += v
        return volume

    def vol2stage(self, n, target_vol):
        s0 = self.lakebot[n]
        v0 = self.vol(n, s0)
        s1 = self.laketop[n]
        v1 = self.vol(n, s1)
        if target_vol <= v0:
            return s0
        if target_vol >= v1:
            sa = self.sarea(n, s1)
            return s1 + (target_vol - v1) / sa if sa != 0.0 else s1
        en0, en1 = s0, s1
        sm = 0.0
        f0, f1 = target_vol - v0, target_vol - v1
        ibs = 0
        ds, ds0 = 0.0, 0.0
        for i in range(1, 151):
            denom = f1 - f0
            if denom != 0.0:
                ds = f1 * (s1 - s0) / denom
            else:
                ibs = 13
            if i == 1:
                ds0 = ds
            if sm < en0 or sm > en1:
                ibs = 13
            if ds * ds0 < DPREC or abs(ds) > abs(ds0):
                ibs += 1
            if ibs > 12:
                ds = 0.5 * (s1 - s0)
                ibs = 0
            sm = s1 - ds
            if abs(ds) < DEM6:
                break
            vm = self.vol(n, sm)
            fm = target_vol - vm
            s0, f0 = s1, f1
            s1, f1 = sm, fm
            ds0 = ds
        return sm

    def conn_conductance(self, j, stage, head):
        topl, botl = self.tele[j], self.bel[j]
        vv = self.cond_head(j, stage, head)
        sat = quadratic_saturation(topl, botl, vv)
        tp = self.ity[j]
        cell = self.cell_eff[j]
        if tp == 0:
            if abs(topl - botl) < DPREC:
                sat = 1.0
        elif tp == 1:
            if int(self.icelltype_np[cell]) == 0:
                sat = 1.0
        else:
            if int(self.icelltype_np[cell]) == 0:
                wa = self.conn_warea(j, topl, topl)
            else:
                wa = self.conn_warea(j, stage, head)
            sat = wa
        return sat * self.scond[j]

    def conn_exchange(self, j, stage, head):
        cond = self.conn_conductance(j, stage, head)
        botl = self.bel[j]
        ss = stage if stage >= botl else botl
        hh = head if head >= botl else botl
        flow = cond * (hh - ss)
        if head >= botl:
            gwfhcof = -cond
            gwfrhs = -cond * ss
        else:
            gwfhcof = 0.0
            gwfrhs = flow
        return flow, gwfhcof, gwfrhs

    def estimate_exchange(self, iflag, j, stage, head, source):
        flow, gwfhcof, gwfrhs = self.conn_exchange(j, stage, head)
        idry = 0
        if iflag == 1:
            if flow > 0.0:
                source = source + flow
        else:
            if -flow > source:
                flow = -source
                source = 0.0
                idry = 1
            elif flow < 0.0:
                source = source + flow
        return flow, source, idry, gwfhcof, gwfrhs

    def rainfall(self, n, stage):
        first_j = self.conn_off[n]
        embedded = first_j < len(self.ity) and self.ity[first_j] in (2, 3)
        sa = self.sareamax[n] if embedded else self.sarea(n, stage)
        return self.rain[n] * sa

    def withdrawal(self, n, avail):
        wr = self.wr_in[n]
        if wr > avail:
            wr = -avail
        elif wr > 0.0:
            wr = -wr
        return wr, avail + wr

    def evaporation(self, n, stage, avail):
        ev = self.sarea(n, stage) * self.evap_in[n]
        if ev > avail:
            ev = 0.0 if _is_close(avail, DPREC) else -avail
        else:
            ev = -ev
        return ev, avail + ev

    def outlet_inflow(self, n):
        outinf = 0.0
        for k in range(self.nout):
            if self.lakeout[k] == n:
                outinf = outinf - self.simoutrate[k]
        return outinf

    def outlet_outflow(self, n, stage, avail):
        outoutf = 0.0
        for k in range(self.nout):
            if self.lakein[k] != n:
                continue
            dst = self.lakeout[k]
            if dst >= 0 and self.iboundpak[dst] == 0:
                self.simoutrate[k] = 0.0
                continue
            rate = 0.0
            d = stage - self.outinvert[k]
            if self.outdmax > 0.0 and d > self.outdmax:
                d = self.outdmax
            g = DGRAVITY * self.convlength * self.convtime * self.convtime
            iot = self.iouttype[k]
            if iot == 0:
                rate = self.outrate[k]
                if -rate > avail:
                    rate = -avail
            elif iot == 1:
                if d > 0.0:
                    c = (self.convlength ** (1.0 / 3.0)) * self.convtime
                    gsm = 1.0 / self.outrough[k] if self.outrough[k] > 0.0 else 0.0
                    rate = -c * gsm * self.outwidth[k] * (d ** (5.0 / 3.0)) * math.sqrt(self.outslope[k])
            else:
                if d > 0.0:
                    rate = -(2.0 / 3.0) * DCD * self.outwidth[k] * d * math.sqrt(2.0 * g * d)
            self.simoutrate[k] = rate
            avail = avail + rate
            outoutf = outoutf + rate
        return outoutf, avail

    def available(self, n, hlak, hp=0.0):
        avail = 0.0
        for j in range(self.conn_off[n], self.conn_off[n + 1]):
            cell = self.cell_eff[j]
            if self.ibound[cell] == 0:
                continue
            head = self.h[cell] + hp
            _, avail, _, _, _ = self.estimate_exchange(1, j, hlak, head, avail)
        ra = self.rainfall(n, hlak)
        avail = avail + ra
        ro = self.ro[n]
        avail = avail + ro
        qinf = self.qin[n]
        avail = avail + qinf
        v0 = self.vol(n, self.xoldpak[n])
        avail = avail + v0 / self.delt
        return avail, ra, ro, qinf

    def residual(self, n, hlak, hp=0.0):
        avail, ra, ro, qinf = self.available(n, hlak, hp)
        seep = 0.0
        for j in range(self.conn_off[n], self.conn_off[n + 1]):
            cell = self.cell_eff[j]
            if self.ibound[cell] == 0:
                continue
            head = self.h[cell] + hp
            qlakgw, avail, _, _, _ = self.estimate_exchange(2, j, hlak, head, avail)
            seep = seep + qlakgw
        wr, avail = self.withdrawal(n, avail)
        ev, avail = self.evaporation(n, hlak, avail)
        sout, avail = self.outlet_outflow(n, hlak, avail)
        sin = self.outlet_inflow(n)
        resid = ra + ev + wr + ro + qinf + sin + sout + seep
        if self.gwfiss != 1:
            v0 = self.vol(n, self.xoldpak[n])
            v1 = self.vol(n, hlak)
            resid = resid + (v0 - v1) / self.delt
        return resid

    def bisection(self, n, hlak, ts):
        en1 = self.lakebot[n]
        en2 = self.laketop[n]
        self.residual(n, ts)
        if hlak > en1 and hlak < en2:
            en2 = hlak
        ts0 = hlak
        for _ in range(self.maxlakit):
            ts = 0.5 * (en1 + en2)
            residual_val = self.residual(n, ts)
            if abs(residual_val) == 0.0 or abs(ts0 - ts) < self.dmaxchg:
                break
            ra1 = self.residual(n, en1)
            if math.copysign(1.0, ra1) == math.copysign(1.0, residual_val):
                en1 = ts
            else:
                en2 = ts
            ts0 = ts
        return hlak - ts

    def solve(self):
        nl, nout, delt = self.nl, self.nout, self.delt
        gwfiss = self.gwfiss
        for n in range(nl):
            if self.xnewpak[n] < self.lakebot[n]:
                self.xnewpak[n] = self.lakebot[n]
            if gwfiss != 0:
                self.xoldpak[n] = self.xnewpak[n]
        ncncvr = [0] * nl
        iseepc = [0] * nl
        idhc = [0] * nl
        dh0 = [0.0] * nl
        seep0 = [0.0] * nl
        en1 = list(self.lakebot)
        en2 = list(self.laketop)
        for n in range(nl):
            self.residual(n, en1[n])
            self.residual(n, en2[n])
        self.simoutrate = [0.0] * nout

        surfin = [0.0] * nl
        for n in range(nl):
            surfin[n] = self.outlet_inflow(n)
        flwin = [0.0] * nl
        for n in range(nl):
            hlak0, hlak = self.xoldpak[n], self.xnewpak[n]
            v0, v1 = self.vol(n, hlak0), self.vol(n, hlak)
            flwin[n] = surfin[n] + self.ro[n] + self.qin[n] + max(v0, v1) / delt
        for n in range(nl):
            flwin[n] += self.outlet_inflow(n)

        maxiter = self.maxlakit
        for it in range(1, maxiter + 1):
            ncnv = 0 if all(ncncvr[n] != 0 for n in range(nl)) else 1
            ncncvr = [0] * nl
            iicnvg = 1 if ncnv == 0 else 0
            for n in range(nl):
                self.evap_out[n] = 0.0
                self.precip_out[n] = 0.0
                self.seep_out[n] = 0.0
                self.withr_out[n] = 0.0
            flwiter = [DEP20] * nl if gwfiss != 0 else list(flwin)
            flwiter1 = [DEP20] * nl if gwfiss != 0 else list(flwin)
            self.hcof = [0.0] * self.st.nconn
            self.rhs = [0.0] * self.st.nconn
            seep1 = [0.0] * nl

            for i_flag in (1, 2):
                for n in range(nl):
                    if self.iboundpak[n] == 0:
                        continue
                    if gwfiss != 0:
                        self.xoldpak[n] = self.xnewpak[n]
                    hlak = self.xnewpak[n]
                    for j in range(self.conn_off[n], self.conn_off[n + 1]):
                        if ncncvr[n] == 2:
                            continue
                        cell = self.cell_eff[j]
                        if self.ibound[cell] > 0:
                            qlakgw, fw, idry, ghc, grs = self.estimate_exchange(
                                i_flag, j, hlak, self.h[cell], flwiter[n],
                            )
                            flwiter[n] = fw
                            qlakgw1, fw1, idry1, _, _ = self.estimate_exchange(
                                i_flag, j, hlak + self.delh, self.h[cell], flwiter1[n],
                            )
                            flwiter1[n] = fw1
                            if ncnv == 0 and i_flag == 2:
                                if j == self.st.nconn - 1:
                                    ncncvr[n] = 2
                                if idry == 1:
                                    self.hcof[j] = 0.0
                                    self.rhs[j] = qlakgw
                                else:
                                    self.hcof[j] = ghc
                                    self.rhs[j] = grs
                            if i_flag == 2:
                                self.seep_out[n] += qlakgw
                                seep1[n] += qlakgw1

            for n in range(nl):
                if self.iboundpak[n] == 0:
                    ncncvr[n] = 1
                    continue
                ibflg = 0
                hlak = self.xnewpak[n]
                ra = self.rainfall(n, hlak)
                self.precip_out[n] = ra
                flwiter[n] = flwiter[n] + ra
                ra1 = self.rainfall(n, hlak + self.delh)
                flwiter1[n] = flwiter1[n] + ra1
                wr, flwiter[n] = self.withdrawal(n, flwiter[n])
                self.withr_out[n] = wr
                wr1, flwiter1[n] = self.withdrawal(n, flwiter1[n])
                ev, flwiter[n] = self.evaporation(n, hlak, flwiter[n])
                self.evap_out[n] = ev
                ev1, flwiter1[n] = self.evaporation(n, hlak + self.delh, flwiter1[n])
                surfout1, flwiter1[n] = self.outlet_outflow(n, hlak + self.delh, flwiter1[n])
                surfout, flwiter[n] = self.outlet_outflow(n, hlak, flwiter[n])
                surfin[n] = self.outlet_inflow(n)

                if ncnv == 1:
                    if self.iboundpak[n] > 0:
                        hlak0 = self.xoldpak[n]
                        v0, v1 = self.vol(n, hlak0), self.vol(n, hlak)
                        flwin[n] = surfin[n] + self.ro[n] + self.qin[n] + max(v0, v1) / delt
                        resid = (self.precip_out[n] + self.evap_out[n] + self.withr_out[n] +
                                 self.ro[n] + self.qin[n] + surfin[n] + surfout + self.seep_out[n])
                        resid1 = (ra1 + ev1 + wr1 + self.ro[n] + self.qin[n] +
                                  surfin[n] + surfout1 + seep1[n])
                        if gwfiss != 1:
                            resid = resid + (v0 - self.vol(n, hlak)) / delt
                            resid1 = resid1 + (v0 - self.vol(n, hlak + self.delh)) / delt
                        if abs(resid1 - resid) > 0.0:
                            derv = (resid1 - resid) / self.delh
                            dh = resid / derv if abs(derv) > DPREC else 0.0
                        else:
                            if resid < 0.0:
                                resid = 0.0
                            dh = hlak - self.vol2stage(n, resid)
                        ts = hlak - dh
                        if it == 1:
                            dh0[n] = dh
                        adh = abs(dh)
                        adh0 = abs(dh0[n])
                        if ts >= en2[n] or ts < en1[n]:
                            if adh > adh0 or (ts - self.lakebot[n]) < DPREC:
                                dh = self.bisection(n, hlak, ts)
                                ibflg = 1
                        if it == 1:
                            seep0[n] = self.seep_out[n]
                        if self.seep_out[n] * seep0[n] < DPREC:
                            iseepc[n] += 1
                        else:
                            iseepc[n] = 0
                        idhp = 1 if (dh * dh0[n] < DPREC or abs(dh) > adh0) else 0
                        if idhp == 1:
                            idhc[n] += 1
                        if ibflg == 1 and (iseepc[n] > 7 or idhc[n] > 12):
                            dh = self.bisection(n, hlak, ts)
                    else:
                        dh = 0.0

                    hlak = hlak - dh
                    if hlak < self.lakebot[n]:
                        hlak = self.lakebot[n]
                    area = self.sarea(n, hlak)
                    qtolfact = delt / area if area > 0.0 else 0.0
                    resid = self.residual(n, hlak)
                    # For independent groundwater audits, polish a converged
                    # Newton step when its stage increment remains resolvable.
                    tolerance = min(self.dmaxchg, max(1.e-13, 8 * DPREC * abs(hlak)))
                    if self.iboundpak[n] < 0 or (abs(dh) < self.delh and
                            abs(resid) * qtolfact < self.dmaxchg and
                            (abs(dh) <= tolerance or abs(resid) * qtolfact <= tolerance)):
                        ncncvr[n] = 1
                    self.xnewpak[n] = hlak
                    seep0[n] = self.seep_out[n]
                    dh0[n] = dh

            if iicnvg == 1:
                return
        raise RuntimeError(f"LAK failed to converge in {maxiter} iterations")

    def exchange_and_budget(self):
        nl, nout, delt = self.nl, self.nout, self.delt
        nconn = self.st.nconn
        outflow = np.zeros(nconn)
        conn_flow = np.zeros(nconn)
        for j in range(nconn):
            cell = self.cell_eff[j]
            n = self.conn_lake[j]
            if self.iboundpak[n] == 0 or self.ibound[cell] <= 0:
                continue
            head = self.h[cell]
            out_j = self.rhs[j] - self.hcof[j] * head
            outflow[j] = out_j
            conn_flow[j] = out_j

        precip = np.zeros(nl)
        evap = np.zeros(nl)
        withr = np.zeros(nl)
        qsto = np.zeros(nl)
        ext_out = np.zeros(nl)
        chterm = np.zeros(nl)
        volume = np.zeros(nl)
        for n in range(nl):
            v1 = self.vol(n, self.xnewpak[n])
            volume[n] = v1
            qsto_val = 0.0
            if self.iboundpak[n] == 0:
                continue
            if self.iboundpak[n] > 0 and self.gwfiss != 1:
                v0 = self.vol(n, self.xoldpak[n])
                qsto_val = -(v1 - v0) / delt
            qsto[n] = qsto_val
            routed = self.outlet_inflow(n)
            for k in range(nout):
                if self.lakein[k] == n:
                    routed += self.simoutrate[k]
                    if self.lakeout[k] < 0:
                        ext_out[n] += self.simoutrate[k]
            leak = float(np.sum(outflow[self.conn_off[n]:self.conn_off[n + 1]]))
            balance = (self.precip_out[n] + self.evap_out[n] + self.ro[n] + self.qin[n]
                       + self.withr_out[n] + qsto_val + routed + leak)
            if not math.isfinite(balance) or not math.isfinite(v1):
                raise RuntimeError("Nonfinite LAK balance")
            if self.iboundpak[n] < 0:
                chterm[n] = -balance
            elif abs(balance) > self.sarea(n, self.xnewpak[n]) * self.dmaxchg / delt:
                raise RuntimeError(f"LAK {n+1} unconverged residual {balance}")
            precip[n] = self.precip_out[n]
            evap[n] = self.evap_out[n]
            withr[n] = self.withr_out[n]
        hcof = np.asarray(self.hcof, dtype=np.float64)
        rhs = np.asarray(self.rhs, dtype=np.float64)
        stage_out = np.asarray(self.xnewpak, dtype=np.float64).copy()
        return Lak6Result(
            stage=stage_out, simoutrate=np.asarray(self.simoutrate, dtype=np.float64).copy(),
            conn_flow=conn_flow, conn_cell=np.asarray(self.cell_eff, dtype=np.int64),
            outflow_gw=outflow, tangent_cells=np.empty(0, dtype=np.int64),
            tangent_diag=np.empty(0), cross_tangent=(), hcof=hcof, rhs=rhs, precip=precip, evap=evap, withr=withr, qsto=qsto,
            ext_outlet=ext_out, chterm=chterm, volume=volume,
            next_state=Lak6State(stage=stage_out.copy()),
        )


def evaluate_lak(static, forcing, state, h, ibound=None, tangent_eps=1.0e-5, include_cross=False):
    """Solve LAK lake stages and exchange at current groundwater heads.

    :param static: Lak6Static static data.
    :param forcing: Lak6Forcing step forcing and status.
    :param state: Start-of-step committed Lak6State (xnewpak from previous step).
    :param h: Full flat groundwater head array at current Newton iterate.
    :param ibound: Flat GWF ibound array (nonzero active variable, 0 inactive or fixed);
        defaults to all 1.
    :param tangent_eps: Head perturbation for total local exchange tangent (0 disables).
    :param include_cross: Also return off-diagonal tangent triplets.
    """
    ncells = static.ncells
    if ibound is None:
        ib_arr = np.ones(ncells, dtype=np.int64)
    else:
        ib_arr = np.asarray(ibound, dtype=np.int64).ravel()
        if len(ib_arr) != ncells:
            raise ValueError("LAK ibound array must have length ncells")
    h_base = np.asarray(h, dtype=np.float64).ravel()
    solver = _LakSolver(static, forcing, state, h_base, ib_arr)
    solver.solve()
    base = solver.exchange_and_budget()
    free_cells = np.unique(base.conn_cell[ib_arr[base.conn_cell] != 0])
    tangent_diag = np.zeros(len(free_cells), dtype=np.float64)
    cross = ()
    if tangent_eps and tangent_eps > 0.0 and len(free_cells):
        if include_cross:
            # Deliberately independent, slow check for small explicit Jacobians.
            hp = h_base.copy()
            entries = []
            for k, cell in enumerate(free_cells):
                hp[cell] += tangent_eps
                pert = _solve_lak_once(static, forcing, state, hp, ib_arr)
                hp[cell] = h_base[cell]
                delta = np.bincount(base.conn_cell, weights=pert.outflow_gw - base.outflow_gw)
                tangent_diag[k] = delta[cell] / tangent_eps
                for row in np.flatnonzero(delta):
                    if row != cell:
                        entries.append((int(row), int(cell), float(delta[row] / tangent_eps)))
            cross = tuple(entries)
        else:
            # Differentiate the scalar lake balance once per lake. Sum repeated
            # connections before applying the rank-one correction.
            positions = {cell: k for k, cell in enumerate(free_cells)}
            for n, stage in enumerate(base.stage):
                if not forcing.iboundpak[n]:
                    continue
                ds = {}
                dh = {}
                for j in range(static.conn_offsets[n], static.conn_offsets[n + 1]):
                    cell = base.conn_cell[j]
                    if not ib_arr[cell]:
                        continue
                    head = h_base[cell]
                    q = solver.conn_exchange(j, stage, head)[0]
                    if abs(q - base.conn_flow[j]) > 1e-10 * (1 + abs(q)):
                        continue
                    dh[cell] = dh.get(cell, 0.) + (solver.conn_exchange(j, stage, head + tangent_eps)[0] - q) / tangent_eps
                    ds[cell] = ds.get(cell, 0.) + (solver.conn_exchange(j, stage + tangent_eps, head)[0] - q) / tangent_eps
                inverse = 0.
                if forcing.iboundpak[n] > 0:
                    r0 = solver.residual(n, stage)
                    slope = (solver.residual(n, stage + tangent_eps) - r0) / tangent_eps
                    solver.residual(n, stage)
                    if abs(slope) > DPREC:
                        inverse = -1. / slope
                for cell, direct in dh.items():
                    tangent_diag[positions[cell]] += direct * (1. + ds[cell] * inverse)
    base = replace(base, tangent_cells=free_cells, tangent_diag=tangent_diag, cross_tangent=cross)
    return base


def _solve_lak_once(static, forcing, state, h, ib_arr):
    solver = _LakSolver(static, forcing, state, h, ib_arr)
    solver.solve()
    return solver.exchange_and_budget()


def outlet_coefficients(st, f):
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

    coefficient[weir] = (
        -(2.0 / 3.0)
        * DCD
        * f.outwidth[weir]
        * np.sqrt(2.0 * DGRAVITY * st.convlength)
        * st.convtime
    )
    exponent[weir] = 1.5
    return coefficient, exponent
