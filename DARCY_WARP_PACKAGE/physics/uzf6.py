# SPDX-License-Identifier: AGPL-3.0-or-later
"""MODFLOW 6.6.2 UZF6 kinematic waves, unsaturated ET and groundwater exchange.

Implements UzfCellGroup.f90 and UzfEtUtil.f90 routing rules. Wave arrays use
one-based wave indices with index 0 unused, matching Fortran wave 1 at the
water table. Volumetric fluxes are in model L^3/T.
"""

from dataclasses import dataclass, replace

import numpy as np

from .mf6_smoothing import DPREC, scubic, scubic_linear, slinear, sscurve

_DEM3 = 1.0e-3
_DEM4 = 1.0e-4
_DEM5 = 1.0e-5
_DEM6 = 1.0e-6
_DEM7 = 1.0e-7
_DEM9 = 1.0e-9
_DEM10 = 1.0e-10
_DEM12 = 1.0e-12
_DEM14 = 1.0e-14
_DEM15 = 1.0e-15
_DEM30 = 1.0e-30
_DEP20 = 1.0e20


def _chains(below, land, area):
    """Return independent paths in routing order, retaining original object IDs."""
    parent = np.zeros(len(below), dtype=bool)
    for i, j in enumerate(below):
        if j < 0:
            continue
        if parent[j] or land[j] != 0:
            raise ValueError("UZF IVERTCON requires disjoint chains with land forcing at the root")
        if abs(area[i] - area[j]) > 1.e-6:
            raise ValueError("Unequal UZF IVERTCON areas")
        parent[j] = True
    chains = []
    for root in np.flatnonzero(~parent):
        chain = []
        i = root
        while i >= 0:
            chain.append(i)
            i = below[i]
        chains.append(chain)
    if sum(map(len, chains)) != len(below):
        raise ValueError("UZF IVERTCON chain contains a cycle")
    return chains


@dataclass(frozen=True)
class Uzf6Static:
    """Static UZF geometry, soil properties and capacity."""

    cell: np.ndarray
    landflag: np.ndarray
    below: np.ndarray
    surfdep: np.ndarray
    vks: np.ndarray
    thtr: np.ndarray
    thts: np.ndarray
    thti: np.ndarray
    eps: np.ndarray
    area: np.ndarray
    celtop: np.ndarray
    celbot: np.ndarray
    ntrail: int
    capacity: int

    @property
    def n(self):
        return len(self.cell)

    @classmethod
    def create(cls, *, cell, landflag, below, surfdep, vks, thtr, thts, thti, eps,
               area, top, bot, ntrailwaves=7, nwavesets=40):
        """Create validated static UZF columns.

        :param cell: Zero-based flat C-order GWF cell index per UZF object.
        :param landflag: 0 or 1 per UZF object.
        :param below: Zero-based underlying UZF object index, or -1 for none.
        :param area: Effective UZF area (uzfarea), positive.
        :param top: GWF cell top elevation per UZF object.
        :param bot: GWF cell bottom elevation per UZF object.
        """
        cell_a = np.asarray(cell, dtype=np.int64).ravel()
        n = len(cell_a)
        if n == 0:
            raise ValueError("UZF requires at least one column")
        if np.any((cell_a < 0)) or len(np.unique(cell_a)) != n:
            raise ValueError("UZF cell indices must be distinct and non-negative")

        def arr(value):
            return np.array(np.broadcast_to(np.asarray(value, dtype=np.float64), (n,)), dtype=np.float64)

        land_a = np.array(np.broadcast_to(np.asarray(landflag, dtype=np.int64), (n,)), dtype=np.int64)
        below_a = np.array(np.broadcast_to(np.asarray(below, dtype=np.int64), (n,)), dtype=np.int64)
        surfdep_a, vks_a, thtr_a, thts_a, thti_a, eps_a, area_a, top_a, bot_a = (
            arr(v) for v in (surfdep, vks, thtr, thts, thti, eps, area, top, bot)
        )
        if np.any((land_a != 0) & (land_a != 1)):
            raise ValueError("UZF LANDFLAG must be 0 or 1")
        if np.any((below_a < -1) | (below_a >= n)) or np.any(below_a == np.arange(n)):
            raise ValueError("UZF IVERTCON target outside columns")
        if ntrailwaves < 1 or nwavesets < 1:
            raise ValueError("UZF NTRAILWAVES and NWAVESETS must be positive")
        capacity = int(ntrailwaves * nwavesets)
        columns = np.column_stack((surfdep_a, vks_a, thtr_a, thts_a, thti_a, eps_a, area_a, top_a, bot_a))
        if not np.all(np.isfinite(columns)):
            raise ValueError("UZF static parameters must be finite")
        if np.any(surfdep_a <= 0.0) or np.any(surfdep_a >= (top_a - bot_a)) or np.any(area_a <= 0.0):
            raise ValueError("Invalid UZF SURFDEP, thickness or area")
        if np.any(vks_a <= 0.0) or np.any(thtr_a <= 0.0) or np.any(thts_a <= thtr_a):
            raise ValueError("Invalid UZF VKS, THTR or THTS")
        if np.any((thti_a < thtr_a) | (thti_a > thts_a)) or np.any((eps_a < 3.5) | (eps_a > 14.0)):
            raise ValueError("Invalid UZF THTI or EPS")

        _chains(below_a, land_a, area_a)
        celtop = np.where(land_a == 1, top_a - 0.5 * surfdep_a, top_a)
        return cls(cell=cell_a, landflag=land_a, below=below_a, surfdep=surfdep_a,
                   vks=vks_a, thtr=thtr_a, thts=thts_a, thti=thti_a, eps=eps_a,
                   area=area_a, celtop=celtop, celbot=bot_a, ntrail=int(ntrailwaves),
                   capacity=capacity)


@dataclass(frozen=True)
class Uzf6Forcing:
    """Per-step UZF period forcing and ET controls."""

    finf: np.ndarray
    pet: np.ndarray
    extdp: np.ndarray
    extwc: np.ndarray
    ha: np.ndarray
    hroot: np.ndarray
    rootact: np.ndarray
    ietflag: int
    igwetflag: int
    iseepflag: int
    steady: bool
    reset_waves: bool
    dt: float
    feps1: float
    feps2: float

    @classmethod
    def create(cls, *, n, finf, pet, extdp, extwc, ha=None, hroot=None, rootact=None,
               ietflag=0, igwetflag=0, iseepflag=0, steady=False, reset_waves=False, dt=1.0, time_units="DAYS"):
        """Create validated forcing arrays broadcast to n columns.

        :param dt: Step length delt (positive also on steady steps).
        :param time_units: MF6 TDIS TIME_UNITS string for UZF feps scaling.
        """
        def col(v):
            value = 0.0 if v is None else v
            return np.array(np.broadcast_to(np.asarray(value, dtype=np.float64), (n,)), dtype=np.float64)

        finf_a, pet_a, extdp_a, extwc_a = col(finf), col(pet), col(extdp), col(extwc)
        if ietflag not in (0, 1, 2) or igwetflag not in (0, 1, 2) or iseepflag not in (0, 1):
            raise ValueError("UZF ET flags must be 0, 1 or 2 and SEEP flag 0 or 1")
        dt_val = float(dt)
        if not dt_val > 0.0:
            raise ValueError("UZF requires positive step dt")
        mat = np.column_stack((finf_a, pet_a, extdp_a, extwc_a))
        if not np.all(np.isfinite(mat)) or np.any(mat < 0.0):
            raise ValueError("UZF period forcing must be finite and nonnegative")
        extra = np.column_stack((col(ha), col(hroot), col(rootact)))
        if not np.all(np.isfinite(extra)):
            raise ValueError("UZF head-based ET parameters must be finite")
        factors = {"SECONDS": 1.0 / 86400.0, "MINUTES": 1.0 / 1440.0,
                   "HOURS": 1.0 / 24.0, "YEARS": 365.0}
        factor1 = factors.get(str(time_units).upper(), 1.0)
        feps1 = _DEM9 * factor1 * (1.0 / 0.3048)
        feps2 = _DEM9 * factor1 * (1.0 / 0.3048)
        return cls(finf_a, pet_a, extdp_a, extwc_a, col(ha), col(hroot), col(1.0 if rootact is None else rootact),
                   int(ietflag), int(igwetflag), int(iseepflag), bool(steady), bool(reset_waves), dt_val,
                   feps1, feps2)


@dataclass
class Uzf6State:
    """Committed start-of-step UZF state."""

    dp: np.ndarray
    th: np.ndarray
    fl: np.ndarray
    sp: np.ndarray
    nwav: np.ndarray
    watabold: np.ndarray
    wcold: np.ndarray
    landtop: np.ndarray
    petmax: np.ndarray


@dataclass(frozen=True)
class Uzf6Result:
    """Per-UZF-object flows, water contents and next committed state.

    recharge is positive into groundwater (UZF-GWRCH); gwet and gwd positive out
    of groundwater; outflow_gw = rhs - hcof*h is the outward GWF residual term.
    """

    recharge: np.ndarray
    gwet: np.ndarray
    gwd: np.ndarray
    uzet: np.ndarray
    rejected: np.ndarray
    infiltration: np.ndarray
    applied: np.ndarray
    qsto: np.ndarray
    storage_volume: np.ndarray
    watab: np.ndarray
    wcnew: np.ndarray
    hcof: np.ndarray
    rhs: np.ndarray
    local_slope: np.ndarray
    outflow_gw: np.ndarray
    next_state: Uzf6State
    percolation: np.ndarray
    cross_tangent: tuple


@dataclass(frozen=True)
class Uzf6Package:
    """One UZF package step: static data, step forcing and optional start state."""

    static: Uzf6Static
    forcing: Uzf6Forcing
    state: Uzf6State | None = None


def initial_uzf6_state(static, h_init):
    """Build initial waves from groundwater initial heads using sethead/setwaves.

    :param static: Uzf6Static static data.
    :param h_init: Full flat groundwater initial head array.
    """
    n = static.n
    size = static.capacity + 8
    hg = np.asarray(h_init, dtype=np.float64).ravel()[static.cell]
    watab = np.clip(hg, static.celbot, static.celtop)
    state = Uzf6State(
        dp=np.zeros((n, size)), th=np.zeros((n, size)), fl=np.zeros((n, size)),
        sp=np.zeros((n, size)), nwav=np.ones(n, dtype=np.int64),
        watabold=watab.copy(), wcold=np.zeros(n), landtop=np.zeros(n),
        petmax=np.zeros(n),
    )
    # With one wave the integrated storage is the moisture excess
    # times the unsaturated depth. Preserve the scalar operation order.
    state.th[:] = static.thtr[:, None]
    depth = static.celtop - watab
    unsaturated = depth > 0.0
    d = depth[unsaturated]
    residual = static.thtr[unsaturated]
    theta = np.maximum(static.thti[unsaturated], residual)
    excess = theta - residual
    state.th[unsaturated, 1] = theta
    state.dp[unsaturated, 1] = d
    state.wcold[unsaturated] = (excess * d) / d + residual
    flowing = unsaturated & (static.thti > static.thtr)
    lower = static.thtr[flowing]
    saturation = (static.thti[flowing] - lower) / (static.thts[flowing] - lower)
    state.fl[flowing, 1] = static.vks[flowing] * np.float_power(saturation, static.eps[flowing])
    return state


def _wave_shift(dp, th, fl, sp, shft, strt, stp, cntr):
    if cntr > 0:
        idx = np.arange(strt, stp + 1, cntr)
    else:
        idx = np.arange(strt, stp - 1, cntr)
    if len(idx) == 0:
        return
    src = idx + shft
    th[idx] = th[src]
    dp[idx] = dp[src]
    fl[idx] = fl[src]
    sp[idx] = sp[src]


def _leadspeed(theta1, theta2, flux1, flux2, thts, thtr, eps, vks):
    comp1 = theta2 - theta1
    comp2 = abs(flux2 - flux1)
    comp3 = theta1 - thtr
    if comp2 < _DEM15:
        flux2 = flux1 + _DEM15
    if abs(comp1) < _DEM30:
        thsrinv = 1.0 / (thts - thtr)
        fhold = (comp3 * thsrinv) ** eps if comp3 > _DEM30 else 0.0
        if fhold < _DEM30:
            fhold = _DEM30
        speed = eps * vks * thsrinv * (fhold ** (eps - 1.0))
    else:
        speed = (flux2 - flux1) / (theta2 - theta1)
    return max(speed, _DEM30)


def _unsat_storage(dp, th, nw, d1, thtr):
    nw = int(nw)
    dd = min(d1, dp[1])
    j = nw + 1
    for k in range(nw, 0, -1):
        if dp[k] - dd < -_DEM30:
            j = k
    fm = 0.0
    if j > nw:
        fm += (th[nw] - thtr) * dd
    elif nw > 1:
        if j > 1:
            fm += (th[j - 1] - thtr) * (dd - dp[j])
        for jj in range(j, nw):
            fm += (th[jj] - thtr) * (dp[jj] - dp[jj + 1])
        fm += (th[nw] - thtr) * dp[nw]
    else:
        fm += (th[1] - thtr) * dd
    return fm


def _column_water_contents(static, dp, th, nwav, watab):
    wc = np.zeros(static.n)
    for i in range(static.n):
        thk = static.celtop[i] - max(static.celbot[i], watab[i])
        if thk > 0.0:
            wc[i] = _unsat_storage(dp[i], th[i], nwav[i], thk, static.thtr[i]) / thk + static.thtr[i]
    return wc


def _trailwav(dp, th, fl, sp, nw, ntrail, thtr, thts, vks, eps, surflux, cap):
    thtsrinv = 1.0 / (thts - thtr)
    nwavstm1 = nw - 1
    smoist = ((surflux / vks) ** (1.0 / eps)) * (thts - thtr) + thtr
    if th[nwavstm1] - smoist > _DEM9:
        fnuminc = float(ntrail * (ntrail + 1)) * 0.5
        smoistinc = (th[nwavstm1] - smoist) / (fnuminc - 1.0)
        jj = ntrail
        ftrail = float(ntrail) + 1.0
        nstart = nw
        for j in range(nstart, nstart + ntrail):
            if j > cap:
                raise ValueError("UZF NWAVESETS needs to be increased")
            if j > nstart:
                th[j] = th[j - 1] - ((ftrail - float(jj)) * smoistinc)
            else:
                th[j] = th[j - 1] - _DEM9
            jj -= 1
            if th[j] <= thtr + _DEM9:
                th[j] = thtr + _DEM9
            fl[j] = vks * (((th[j] - thtr) * thtsrinv) ** eps)
            sp[j] = _leadspeed(th[j], th[j - 1], fl[j], fl[j - 1], thts, thtr, eps, vks)
            dp[j] = 0.0
            if j == nstart:
                dp[j] += (ntrail + 1) * _DEM9
            else:
                dp[j] = dp[j - 1] - _DEM9
        nw = nw + ntrail - 1
        if nw >= cap:
            raise ValueError("UZF NWAVESETS needs to be increased")
    else:
        dp[nw] = 0.0
        fl[nw] = vks * (((th[nw] - thtr) * thtsrinv) ** eps)
        th[nw] = smoist
        sp[nw] = _leadspeed(th[nw], th[nw - 1], fl[nw], fl[nw - 1], thts, thtr, eps, vks)
    return nw


def _leadwav(dp, th, fl, sp, nw, thts, thtr, vks, eps, surflux, time, itester,
             itrailflg, ffcheck, feps2, delt, cap):
    totflux = 0.0
    if itrailflg == 0 and ffcheck > feps2:
        fl[nw] = surflux if surflux >= _DEM30 else 0.0
        th[nw] = ((fl[nw] / vks) ** (1.0 / eps)) * (thts - thtr) + thtr
        sp[nw] = _leadspeed(th[nw - 1], th[nw], fl[nw - 1], fl[nw], thts, thtr, eps, vks)
        dp[nw] = 0.0
    diff = 1.0
    iflx = 0
    thetab = th[1]
    fluxb = fl[1]
    fluxhld2 = fl[1]
    if nw == 0:
        itester = 1
    checktime = np.empty(cap + 8)
    more = np.zeros(cap + 8, dtype=np.int64)
    while diff > _DEM6 and itester != 1:
        n_cur = nw
        nwavp1 = n_cur + 1
        timedt = delt - time
        checktime[1:n_cur + 1] = _DEP20
        more[1:n_cur + 1] = 0
        shortest = timedt
        if n_cur > 2:
            for j in range(2, nwavp1):
                ftest = sp[j - 1] - sp[j]
                if abs(ftest) > _DEM30:
                    checktime[j] = (dp[j] - dp[j - 1]) / ftest
                    if checktime[j] < _DEM30:
                        checktime[j] = _DEP20
        bottomtime = _DEP20
        if n_cur > 1 and sp[2] > 0.0:
            bottom = max(sp[2], _DEM15)
            bottomtime = (dp[1] - dp[2]) / bottom
            if bottomtime < 0.0:
                bottomtime = _DEM12
        jshort = 0
        for j in range(n_cur, 2, -1):
            if shortest - checktime[j] > -_DEM9:
                more[j] = 1
                jshort = j
                shortest = checktime[j]
        for j in range(3, n_cur + 1):
            if shortest - checktime[j] < _DEM9 and j != jshort:
                more[j] = 0
        iremove = 0
        timenew = time
        fcheck = (time + shortest) - delt
        if shortest < _DEM7:
            fcheck = -1.0
        if bottomtime < shortest and time + bottomtime < delt:
            for j in range(2, nwavp1):
                dp[j] += sp[j] * bottomtime
            fluxb = fl[2]
            thetab = th[2]
            iflx = 1
            _wave_shift(dp, th, fl, sp, 1, 1, n_cur - 1, 1)
            iremove = 1
            timenew = time + bottomtime
            sp[1] = 0.0
        elif fcheck < 0.0 and n_cur > 2:
            for j in range(2, nwavp1):
                dp[j] += sp[j] * shortest
            j = 3
            while j < n_cur + 1:
                if more[j] == 1:
                    theta2, flux2 = th[j], fl[j]
                    if j == 3:
                        theta1, flux1 = thetab, fluxb
                    else:
                        theta1, flux1 = th[j - 2], fl[j - 2]
                    sp[j] = _leadspeed(theta1, theta2, flux1, flux2, thts, thtr, eps, vks)
                    _wave_shift(dp, th, fl, sp, 1, j - 1, n_cur - 1, 1)
                    iremove += 1
                j += 1
            timenew = timenew + shortest
        else:
            for j in range(2, nwavp1):
                dp[j] += sp[j] * timedt
            timenew = delt
        totflux += fluxhld2 * (timenew - time)
        if iflx == 1:
            fluxhld2 = fl[1]
            iflx = 0
        nw = n_cur - iremove
        time = timenew
        diff = delt - time
        if nw == 1:
            itester = 1
            break
    return totflux, time, itester, nw


def _caph(tho, thtr, thts, ha, eps):
    star = (tho - thtr) / (thts - thtr)
    if star < _DEM15:
        star = _DEM15
    lam = 2.0 / (eps - 3.0)
    caph = -_DEM6
    if star > _DEM15:
        if tho - thts < _DEM15:
            caph = ha * star ** (-1.0 / lam)
        else:
            caph = 0.0
    return caph


def _uzet(dp, th, fl, sp, nw, delt, ietflag, extdpuz, extdp, pet, rootact, extwc,
          ha, hroot, thtr, thts, vks, eps, cap):
    etact = 0.0
    if extdpuz < _DEM7 or extdp <= 0.0:
        return etact, nw
    petsub = rootact * pet * extdpuz / extdp
    thetaout = delt * petsub / extdp
    if ietflag == 1:
        thetaout = delt * pet / extdp
    if thetaout < _DEM10:
        return etact, nw
    depth = dp[1]
    st = _unsat_storage(dp, th, nw, depth, thtr)
    if st < _DEM4:
        return etact, nw
    nwv = nw
    dp0 = dp[:nwv + 1].copy()
    th0 = th[:nwv + 1].copy()
    fl0 = fl[:nwv + 1].copy()
    sp0 = sp[:nwv + 1].copy()
    factor = 1.0
    thtsrinv = 1.0 / max(thts - thtr, _DEM7)
    fmp = 0.0
    extwc1 = extwc - thtr
    if extwc1 < _DEM6:
        extwc1 = _DEM7
    numadd = 0
    fm = st
    k = 0
    itest = 0
    th_floor = thtr + extwc1
    while itest == 0:
        k += 1
        if k > 1 and petsub > 0.0 and abs(fmp - petsub) > _DEM5 * petsub and fm > 0.0:
            factor = factor / (fm / petsub)
        if nw == 1 and dp[1] <= extdpuz:
            if ietflag == 2:
                thetaout = max(factor * fl[1] * (_caph(th[1], thtr, thts, ha, eps) - hroot), 0.0)
            if th[1] - thetaout > th_floor:
                th[1] = th[1] - thetaout
                fl[1] = vks * (((th[1] - thtr) * thtsrinv) ** eps)
            elif th[1] > th_floor:
                th[1] = th_floor
                fl[1] = vks * (((th[1] - thtr) * thtsrinv) ** eps)
        elif nw > 1 and dp[nw] > extdpuz:
            if ietflag == 2:
                thetaout = max(factor * fl[nw] * (_caph(th[nw], thtr, thts, ha, eps) - hroot), 0.0)
            numadd = 0
            if th[nw] - thetaout > th_floor:
                th[nw + 1] = th[nw] - thetaout
                numadd = 1
            elif th[nw] > th_floor:
                th[nw + 1] = th_floor
                numadd = 1
            if numadd == 1:
                fl[nw + 1] = vks * (((th[nw + 1] - thtr) * thtsrinv) ** eps)
                sp[nw + 1] = _leadspeed(th[nw], th[nw + 1], fl[nw], fl[nw + 1], thts, thtr, eps, vks)
                dp[nw + 1] = extdpuz
                nw = nw + 1
                if nw > cap:
                    raise ValueError("UZF NWAVESETS needs to be increased")
        elif nw == 1:
            if ietflag == 2:
                thetaout = max(factor * fl[1] * (_caph(th[1], thtr, thts, ha, eps) - hroot), 0.0)
            if thetaout > _DEM30 and th[1] > th_floor:
                th2 = th[1] - thetaout if th[1] - thetaout > th_floor else th_floor
                th[2] = th2
                fl[2] = vks * (((th2 - thtr) * thtsrinv) ** eps)
                dp[2] = extdpuz
                sp[2] = _leadspeed(th[1], th2, fl[1], fl[2], thts, thtr, eps, vks)
                nw = nw + 1
                if nw > cap:
                    raise ValueError("UZF NWAVESETS needs to be increased")
        else:
            if dp[1] - extdpuz > _DEM7:
                j = 2
                while True:
                    diff = dp[j] - extdpuz
                    if diff > 0.0:
                        j += 1
                    else:
                        break
                kk = j
                if th[j] > th_floor:
                    if abs(diff) > _DEM5:
                        _wave_shift(dp, th, fl, sp, -1, nw + 1, j, -1)
                        dp[j] = extdpuz
                        nw = nw + 1
                        if nw > cap:
                            raise ValueError("UZF NWAVESETS needs to be increased")
                    kk = j
                else:
                    jhold = nw
                    i = j + 1
                    while i < nw:
                        if th[i] > th_floor:
                            jhold = i
                            break
                        i += 1
                    kk = jhold
            else:
                kk = 1
            while kk <= nw:
                if ietflag == 2:
                    thetaout = max(factor * fl[kk] * (_caph(th[kk], thtr, thts, ha, eps) - hroot), 0.0)
                if th[kk] > th_floor:
                    if th[kk] - thetaout > th_floor:
                        th[kk] = th[kk] - thetaout
                    else:
                        th[kk] = th_floor
                    if kk == 1:
                        fl[kk] = vks * (((th[kk] - thtr) * thtsrinv) ** eps)
                    if kk > 1:
                        flux1 = vks * (((th[kk - 1] - thtr) * thtsrinv) ** eps)
                        flux2 = vks * (((th[kk] - thtr) * thtsrinv) ** eps)
                        fl[kk] = flux2
                        sp[kk] = _leadspeed(th[kk - 1], th[kk], flux1, flux2, thts, thtr, eps, vks)
                kk += 1
        kj = 1
        while kj <= nw - 1:
            if abs(th[kj] - th[kj + 1]) < _DEM6:
                _wave_shift(dp, th, fl, sp, 1, kj + 1, nw - 1, 1)
                nw -= 1
            else:
                kj += 1
        depth = dp[1]
        fm = _unsat_storage(dp, th, nw, depth, thtr)
        etact = st - fm
        fm = etact / delt
        if etact < 0.0 or (petsub - fm < -_DEM15 and ietflag == 2):
            dp[:nwv + 1] = dp0
            th[:nwv + 1] = th0
            fl[:nwv + 1] = fl0
            sp[:nwv + 1] = sp0
            nw = nwv
            etact = 0.0
        else:
            itest = 1
        fmp = fm
        if k > 100:
            itest = 1
        elif ietflag < 2:
            fmp = petsub
            itest = 1
    return etact, nw


def _uzflow(dp, th, fl, sp, nw, thick, thickold, surflux, delt, ietflag, feps1,
            feps2, ntrail, thtr, thts, vks, eps, extdpuz, extdp, pet, rootact,
            extwc, ha, hroot, cap):
    time = 0.0
    totflux = 0.0
    itrailflg = 0
    if thick - thickold > feps1:
        if abs(th[1] - thtr) > _DEM6:
            _wave_shift(dp, th, fl, sp, -1, nw + 1, 2, -1)
            if dp[2] < _DEM30:
                dp[2] = (ntrail + 2) * _DEM6
            if th[2] > thtr:
                sp[2] = fl[2] / (th[2] - thtr)
            else:
                sp[2] = 0.0
            th[1] = thtr
            fl[1] = 0.0
            sp[1] = 0.0
            dp[1] = thick
            nw += 1
            if nw >= cap:
                raise ValueError("UZF NWAVESETS needs to be increased")
        else:
            dp[1] = thick
    ffcheck = surflux - fl[nw]
    itester = 0
    if abs(ffcheck) > feps2:
        nw += 1
        if nw >= cap:
            raise ValueError("UZF NWAVESETS needs to be increased")
    elif nw == 1:
        itester = 1
    if nw > 1:
        if ffcheck < -feps2:
            nw = _trailwav(dp, th, fl, sp, nw, ntrail, thtr, thts, vks, eps, surflux, cap)
            itrailflg = 1
        tf, time, itester, nw = _leadwav(
            dp, th, fl, sp, nw, thts, thtr, vks, eps, surflux, time, itester,
            itrailflg, ffcheck, feps2, delt, cap,
        )
        totflux += tf
    if itester == 1:
        totflux += (delt - time) * fl[1]
        time = 0.0
    etact = 0.0
    if ietflag > 0:
        etact, nw = _uzet(dp, th, fl, sp, nw, delt, ietflag, extdpuz, extdp, pet,
                          rootact, extwc, ha, hroot, thtr, thts, vks, eps, cap)
    return totflux, etact, nw, thick, thickold


def _update_wav(dp, th, fl, sp, nw, watab, watabold, celtop, thtr, thti, thts, vks, eps, surflux, delt, iss, itest):
    bot = watab
    top = celtop
    thick = top - bot
    nwavhld = nw
    if itest == 1:
        fl[1] = 0.0
        th[1] = thtr
        return nw, watabold
    if iss == 1:
        thtsrinv = 1.0 / max(thts - thtr, _DEM7)
        watabold = watab
        th[1] = thti
        fl[1] = vks * (((th[1] - thtr) * thtsrinv) ** eps)
        dp[1] = thick
        sp[1] = thick
        nw = 1
    else:
        if watab - watabold > _DEM30:
            j = 0
            for k in range(nw, 0, -1):
                if dp[k] - thick < -_DEM30:
                    j = k
            dp[1] = thick
            if j > 1:
                sp[1] = 0.0
                nw_new = nw - j + 2
                th[1] = th[j - 1]
                fl[1] = fl[j - 1]
                if j > 2:
                    _wave_shift(dp, th, fl, sp, j - 2, 2, nwavhld - (j - 2), 1)
                nw = nw_new
            elif j == 0:
                sp[1] = 0.0
                th[1] = th[nw]
                fl[1] = fl[nw]
                nw = 1
        if thick <= 0.0:
            sp[1] = 0.0
            nw = 1
            th[1] = thtr
            fl[1] = 0.0
        watabold = watab
    return nw, watabold


def _sim_gwet(igwetflag, s, x, c, b, h, celtop, celbot, area):
    if b > h or x < _DEM6 or c == 0.0:
        return 0.0, 0.0, 0.0
    if igwetflag == 1:
        if h > (s - x) and h < s:
            trhs = c - c * s / x
            thcof = -c / x
        elif h >= s:
            trhs = c
            thcof = 0.0
        else:
            return 0.0, 0.0, 0.0
        depth = min(max(h - (s - x), 0.0), celtop - celbot)
        scale, det = scubic(depth, _DEM4 * x)
        trhs = scale * trhs
        thcof = scale * thcof
        et = trhs - thcof * h
    elif igwetflag == 2:
        depth = max(h - (s - x), 0.0)
        scale, det = scubic(depth, _DEM3 * x)
        et = c * scale
        trhs = et
        thcof = 0.0
    else:
        return 0.0, 0.0, 0.0
    return (trhs - thcof * h) * area, thcof * area, trhs * area


def _uzf_solve_pass(static, forcing, state, h, active, commit, order):
    n = static.n
    delt = forcing.dt
    iss = 1 if forcing.steady else 0
    landtop = state.landtop.copy()
    petmax = state.petmax.copy()
    extdp_obj = forcing.extdp.copy()
    extdpuz = np.zeros(n)
    pet_uz = petmax.copy()
    finf_obj = np.zeros(n)
    sinf = np.zeros(n)
    extwc_obj = np.zeros(n)
    ha = np.zeros(n)
    hroot = np.zeros(n)
    rootact = np.zeros(n)

    for i in order:
        below = int(static.below[i])
        lf = static.landflag[i]
        if lf == 1:
            pet_uz[i] = forcing.pet[i]
            finf_obj[i] = forcing.finf[i]
            sinf[i] = forcing.finf[i]
        thick_col = static.celtop[i] - static.celbot[i]
        extdp_i = forcing.extdp[i]
        extdp_obj[i] = extdp_i
        if lf > 0:
            landtop[i] = static.celtop[i]
            petmax[i] = pet_uz[i]
        if landtop[i] - extdp_i < static.celbot[i]:
            extdpuz[i] = thick_col
        else:
            extdpuz[i] = static.celtop[i] - (landtop[i] - extdp_i)
        if extdpuz[i] < 0.0:
            extdpuz[i] = 0.0
        if extdpuz[i] > _DEM7 and extdp_i < _DEM7:
            extdp_obj[i] = extdpuz[i]
        extwc_obj[i] = forcing.extwc[i]
        ha[i] = forcing.ha[i]
        hroot[i] = forcing.hroot[i]
        rootact[i] = forcing.rootact[i]
        if below >= 0:
            landtop[below] = landtop[i]
            petmax[below] = petmax[i]
            extwc_obj[below] = forcing.extwc[i]
            ha[below] = forcing.ha[i]
            hroot[below] = forcing.hroot[i]
            rootact[below] = forcing.rootact[i]

    pet_uz = np.where(static.landflag == 1, petmax, 0.)
    dp = state.dp.copy()
    th = state.th.copy()
    fl = state.fl.copy()
    sp = state.sp.copy()
    nwav = state.nwav.copy()
    watabold = state.watabold.copy()
    if forcing.reset_waves:
        for i in order:
            if not active[i]:
                continue
            nwav[i] = 1
            sp[i, :] = fl[i, :] = 0.0
            dp[i, :] = 0.0
            th[i, :] = static.thtr[i]
            thick0 = static.celtop[i] - state.watabold[i]
            if thick0 > 0.0:
                dp[i, 1] = thick0
                th[i, 1] = static.thti[i]
                top0 = max(th[i, 1] - static.thtr[i], 0.0)
                bot0 = max(static.thts[i] - static.thtr[i], 0.0)
                fl[i, 1] = static.vks[i] * (top0 / bot0) ** static.eps[i]
                if th[i, 1] < static.thtr[i]:
                    th[i, 1] = static.thtr[i]
                sp[i, 1] = 0.0
                if top0 <= 0.0:
                    fl[i, 1] = 0.0
            else:
                fl[i, 1] = 0.0
                dp[i, 1] = 0.0
                sp[i, 1] = 0.0
                th[i, 1] = static.thtr[i]
    wcold = state.wcold.copy()

    rch = np.zeros(n)
    gwet = np.zeros(n)
    gwd = np.zeros(n)
    uzet = np.zeros(n)
    rejected = np.zeros(n)
    infiltration = np.zeros(n)
    applied = np.zeros(n)
    qsto = np.zeros(n)
    storage_volume = np.zeros(n)
    watab_out = np.zeros(n)
    wcnew = np.zeros(n)
    hcof = np.zeros(n)
    rhs = np.zeros(n)
    surflux_arr = np.zeros(n)

    for i in order:
        if not active[i]:
            watab_out[i] = np.clip(h[static.cell[i]], static.celbot[i], static.celtop[i])
            wcnew[i] = wcold[i]
            continue
        below = int(static.below[i])
        hgwf = float(h[static.cell[i]])
        watab_old_i = watabold[i]
        watab = min(max(hgwf, static.celbot[i]), static.celtop[i])
        surflux = finf_obj[i]
        if static.below[i] >= 0:
            finf_obj[below] = 0.0
        if surflux > static.vks[i]:
            surflux = static.vks[i]
        surflux_arr[i] = surflux
        trhs_fin = 0.0
        thcof_fin = 0.0
        if static.landflag[i] == 1:
            range_r = static.surfdep[i]
            scale, _ = slinear(static.celtop[i] - hgwf, range_r)
            q = surflux
            finfact = q
            if scale < 1.0:
                finfact = q * scale
                trhs_fin = finfact * static.area[i] * static.celtop[i] / max(range_r, DPREC)
                thcof_fin = finfact * static.area[i] / max(range_r, DPREC)
            else:
                trhs_fin = finfact * static.area[i]
            surflux = finfact
            surflux_arr[i] = surflux
        rejected[i] = (finf_obj[i] - surflux) * static.area[i]

        seep = 0.0
        trhs_seep = 0.0
        thcof_seep = 0.0
        if forcing.iseepflag > 0 and static.landflag[i] == 1:
            q_seep = static.area[i] * static.vks[i]
            range_s = static.surfdep[i]
            scale_s, _ = scubic_linear(hgwf - static.celtop[i], range_s)
            x_s = hgwf - static.celtop[i]
            seep = scale_s * q_seep * x_s / range_s
            trhs_seep = scale_s * q_seep * static.celtop[i] / range_s
            thcof_seep = -scale_s * q_seep / range_s
            if seep < 0.0:
                seep = 0.0
                trhs_seep = 0.0
                thcof_seep = 0.0

        totflux = 0.0
        etact = 0.0
        test = watab
        if watabold[i] - test < -_DEM15:
            test = watabold[i]
        dp_i = dp[i]
        th_i = th[i]
        fl_i = fl[i]
        sp_i = sp[i]
        nw_i = int(nwav[i])
        if static.celtop[i] - test > _DEM15:
            if iss == 0:
                thick = static.celtop[i] - watab
                thickold = static.celtop[i] - watabold[i]
                if thickold < 0.0:
                    for iwav in range(1, 7):
                        th_i[iwav] = static.thtr[i]
                        dp_i[iwav] = 0.0
                        sp_i[iwav] = 0.0
                        fl_i[iwav] = 0.0
                    nw_i = 1
                totflux, etact, nw_i, _, _ = _uzflow(
                    dp_i, th_i, fl_i, sp_i, nw_i, thick, thickold, surflux, delt,
                    forcing.ietflag, forcing.feps1, forcing.feps2, static.ntrail,
                    static.thtr[i], static.thts[i], static.vks[i], static.eps[i],
                    extdpuz[i], extdp_obj[i], pet_uz[i], rootact[i], extwc_obj[i],
                    ha[i], hroot[i], static.capacity,
                )
                if watab - watabold[i] > _DEM30:
                    fm1 = _unsat_storage(dp_i, th_i, nw_i, static.celtop[i] - watabold[i], static.thtr[i])
                    fm2 = _unsat_storage(dp_i, th_i, nw_i, static.celtop[i] - watab, static.thtr[i])
                    totflux += fm1 - fm2
                if below >= 0 and active[below]:
                    scale_a, _ = sscurve(hgwf - (static.celbot[i] - _DEM5), _DEM5)
                    finf_below = (1.0 - scale_a) * totflux / delt
                    fcheck = finf_below - static.vks[below]
                    if fcheck < _DEM14:
                        fcheck = 0.0
                    finf_obj[below] = finf_below - fcheck
                    totflux = scale_a * totflux + fcheck * delt
                trhs_fin = totflux * static.area[i] / delt
                thcof_fin = 0.0
                if commit:
                    nw_i, watabold[i] = _update_wav(
                        dp_i, th_i, fl_i, sp_i, nw_i, watab, watabold[i], static.celtop[i],
                        static.thtr[i], static.thti[i], static.thts[i], static.vks[i],
                        static.eps[i], surflux, delt, iss, 0,
                    )
            else:
                totflux = surflux * delt
                if commit:
                    nw_i, watabold[i] = _update_wav(
                        dp_i, th_i, fl_i, sp_i, nw_i, watab, watabold[i], static.celtop[i],
                        static.thtr[i], static.thti[i], static.thts[i], static.vks[i],
                        static.eps[i], surflux, delt, iss, 0,
                    )
                trhs_fin = totflux * static.area[i] / delt
                thcof_fin = 0.0
        else:
            totflux = surflux * delt
            if commit:
                nw_i, watabold[i] = _update_wav(
                    dp_i, th_i, fl_i, sp_i, nw_i, watab, watabold[i], static.celtop[i],
                    static.thtr[i], static.thti[i], static.thts[i], static.vks[i],
                    static.eps[i], surflux, delt, iss, 1,
                )

        nwav[i] = nw_i
        rch[i] = totflux * static.area[i] / delt
        gwd[i] = seep
        hcof1 = thcof_fin + thcof_seep
        trhs1 = trhs_fin + trhs_seep

        gwet_i = 0.0
        thcof2 = 0.0
        trhs2 = 0.0
        if forcing.igwetflag > 0:
            gwpet_i = max(pet_uz[i] - etact / delt, 0.0)
            gwet_i, thcof2, trhs2 = _sim_gwet(
                forcing.igwetflag, landtop[i], extdp_obj[i], gwpet_i,
                static.celbot[i], hgwf, static.celtop[i], static.celbot[i], static.area[i],
            )
        gwet[i] = gwet_i
        if forcing.ietflag > 0 and below >= 0:
            pet_down = 0.0
            if extdpuz[below] > _DEM3:
                pet_down = pet_uz[i] - etact / delt - gwet[i] / static.area[i]
                if pet_down < 0.0:
                    pet_down = 0.0
            pet_uz[below] = pet_down

        uzet[i] = etact * static.area[i] / delt
        thk = static.celtop[i] - max(static.celbot[i], watab)
        if thk > 0.0:
            wc = _unsat_storage(dp_i, th_i, nw_i, thk, static.thtr[i]) / thk + static.thtr[i]
        else:
            wc = 0.0
        wcnew[i] = wc
        watab_out[i] = watab
        infiltration[i] = surflux * static.area[i]
        applied[i] = sinf[i] * static.area[i]
        if not forcing.steady:
            thk_old = static.celtop[i] - max(static.celbot[i], watab_old_i)
            qval = 0.0
            if thk > 0.0:
                qval += thk * (wc - static.thtr[i])
            if thk_old > 0.0:
                qval -= thk_old * (wcold[i] - static.thtr[i])
            qsto[i] = qval * static.area[i] / delt
        storage_volume[i] = thk * (wc - static.thtr[i]) * static.area[i] if thk > 0.0 else 0.0

        hcof[i] = hcof1 + thcof2
        rhs[i] = -trhs1 + trhs2

    # Evaluate the signed physical ledger directly. The equivalent MF6
    # coefficients lose low bits when seepage begins at a high elevation.
    outflow = (gwet + gwd - rch) * active
    if commit:
        next_state = Uzf6State(
            dp=dp, th=th, fl=fl, sp=sp, nwav=nwav, watabold=watabold.copy(),
            wcold=wcnew.copy(), landtop=landtop.copy(), petmax=petmax.copy(),
        )
    else:
        next_state = state
    return outflow, next_state, (rch, gwet, gwd, uzet, rejected, infiltration,
                                 applied, qsto, storage_volume, watab_out, wcnew,
                                 hcof, rhs, surflux_arr)


def evaluate_uzf(static, forcing, state, h, active=None, tangent_eps=1.0e-6):
    """Evaluate UZF6 exchange with GWF and compute committed end-of-step state.

    During Newton iterations the returned next_state is only committed once the
    caller accepts the time step. outflow_gw is positive out of groundwater.

    :param static: Uzf6Static static data.
    :param forcing: Uzf6Forcing step forcing.
    :param state: Start-of-step committed Uzf6State.
    :param h: Flat groundwater head array at current Newton iterate.
    :param active: Per-object flags (1 on variable GWF cells with ibound > 0, 0 otherwise).
    :param tangent_eps: Head perturbation for local partial outflow tangent (0 disables).
    """
    if hasattr(state, "snapshot"):
        state = state.snapshot(static.capacity)
    h_arr = np.asarray(h, dtype=np.float64).ravel()
    act = np.ones(static.n, dtype=np.float64) if active is None else np.asarray(active, dtype=np.float64).ravel()
    chains = _chains(static.below, static.landflag, static.area)
    order = [i for chain in chains for i in chain]
    outflow, next_state, fields = _uzf_solve_pass(static, forcing, state, h_arr, act, True, order)
    slope = np.zeros(static.n, dtype=np.float64)
    cross = []
    if tangent_eps and tangent_eps > 0.0:
        # Perturb one object per independent chain simultaneously. No two
        # seeded columns can affect the same output.
        hp = h_arr.copy()
        for depth in range(max(map(len, chains))):
            paths = [path for path in chains if len(path) > depth and act[path[depth]]]
            if not paths:
                continue
            cells = static.cell[[path[depth] for path in paths]]
            increments = np.full(len(paths), tangent_eps, dtype=float)
            for index, path in enumerate(paths):
                i = path[depth]
                if static.below[i] >= 0 and abs(h_arr[cells[index]] - static.celbot[i]) <= 2 * _DEM5:
                    increments[index] = min(tangent_eps, 1e-9)
            hp[cells] += increments
            out2, _, _ = _uzf_solve_pass(static, forcing, state, hp, act, False, order)
            if np.any(increments < tangent_eps):
                hp[cells] = h_arr[cells] - increments
                back, _, _ = _uzf_solve_pass(static, forcing, state, hp, act, False, order)
            hp[cells] = h_arr[cells]
            diff = out2 - outflow
            for path, step in zip(paths, increments, strict=True):
                i = path[depth]
                if step < tangent_eps:
                    diff[path] = 0.5 * (out2[path] - back[path])
                slope[i] = diff[i] / step
                for j in path[depth + 1:]:
                    if diff[j]:
                        cross.append((int(static.cell[j]), int(static.cell[i]), float(diff[j] / step)))
    (rch, gwet, gwd, uzet, rej, inf, app, qsto, sv, watab, wcnew, hcof, rhs, _) = fields
    percolation = np.zeros(static.n)
    linked = static.below >= 0
    percolation[linked] = inf[static.below[linked]]
    return Uzf6Result(
        recharge=rch, gwet=gwet, gwd=gwd, uzet=uzet, rejected=rej, infiltration=inf,
        applied=app, qsto=qsto, storage_volume=sv, watab=watab, wcnew=wcnew,
        hcof=hcof, rhs=rhs, local_slope=slope * act, outflow_gw=outflow,
        next_state=next_state, percolation=percolation, cross_tangent=tuple(cross),
    )


def _wave_capacity(static, nwav):
    # One falling water table wave, one surface front (or NTRAILWAVES
    # trailing fronts), and at most one ET split can be added in a trial.
    # Reserve space for all three and the strict upper bound in trailwav.
    return min(static.capacity, int(nwav) + static.ntrail + 4)


def _initial_waves(static, head):
    small = replace(static, capacity=_wave_capacity(static, 1))
    return initial_uzf6_state(small, head)


def _trial_waves(static, state):
    """Grow committed rows only when the next front can exceed their capacity."""
    used = int(state.nwav.max())
    resident = hasattr(state, "wave_capacity")
    available = state.wave_capacity if resident else state.dp.shape[1] - 8
    required = _wave_capacity(static, used)
    if required > available:
        available = min(static.capacity, max(required, 2*available))
        if resident:
            # The old plane only supplies live waves. Grow the next trial
            # plane on the device when binding its scratch buffers.
            return replace(static, capacity=available), state
        arrays = {}
        for name in ("dp", "th", "fl", "sp"):
            old = getattr(state, name)
            new = np.zeros((static.n, available+8))
            new[:, :old.shape[1]] = old
            if name == "th":
                new[:, old.shape[1]:] = static.thtr[:, None]
            arrays[name] = new
        state = replace(state, **arrays)
    return replace(static, capacity=available), state


def validate_surface_checkpoint(packages, old_uzf, old_lakes, uzf_states, lak_states):
    """Check both histories before replacing either committed state."""
    if len(uzf_states) != len(packages) or len(lak_states) != len(old_lakes):
        raise ValueError("UZF/LAK state package counts")
    previous = old_uzf + old_lakes
    for index, (old, new) in enumerate(zip(previous, uzf_states + lak_states, strict=True)):
        if type(old) is not type(new):
            raise ValueError("Incorrect surface state type")
        for name, expected in vars(old).items():
            value = getattr(new, name)
            shape = expected.shape
            if isinstance(new, Uzf6State) and expected.ndim == 2:
                static = packages[index].static
                if new.dp.ndim != 2 or not 9 <= new.dp.shape[1] <= static.capacity+8:
                    raise ValueError("Invalid UZF checkpoint wave capacity")
                shape = (static.n, new.dp.shape[1])
            if value.shape != shape or value.dtype != expected.dtype or not np.isfinite(value).all():
                raise ValueError(f"Invalid surface state field {name}")
        if isinstance(new, Uzf6State) and np.any((new.nwav < 1) | (new.nwav > new.dp.shape[1] - 8)):
            raise ValueError("Invalid UZF wave count")
