// SPDX-License-Identifier: AGPL-3.0-only
//! MODFLOW 6.6.2 UZF6 kinematic-wave, ET and groundwater exchange port of
//! DARCY_WARP_PACKAGE.physics.uzf6. Wave arrays use one-based indices with
//! index 0 unused and a padded row stride capacity + 8.

use crate::smoothing::{scubic, scubic_linear, slinear, sscurve, DPREC};
use crate::{flow::Field, Result};

const DEM3: f64 = 1.0e-3;
const DEM4: f64 = 1.0e-4;
const DEM5: f64 = 1.0e-5;
const DEM6: f64 = 1.0e-6;
const DEM7: f64 = 1.0e-7;
const DEM9: f64 = 1.0e-9;
const DEM10: f64 = 1.0e-10;
const DEM12: f64 = 1.0e-12;
const DEM14: f64 = 1.0e-14;
const DEM15: f64 = 1.0e-15;
const DEM30: f64 = 1.0e-30;
const DEP20: f64 = 1.0e20;
const TANGENT_EPS: f64 = 1.0e-6;

#[derive(Clone)]
pub struct UzfConfig {
    pub cell: Vec<usize>,
    pub landflag: Vec<i32>,
    pub below: Vec<i64>,
    pub surfdep: Field,
    pub vks: Field,
    pub thtr: Field,
    pub thts: Field,
    pub thti: Field,
    pub eps: Field,
    pub area: Field,
    pub celtop: Field,
    pub celbot: Field,
    pub ntrail: usize,
    pub capacity: usize,
    pub stride: usize,
}

#[derive(Clone)]
pub struct UzfForcing {
    pub finf: Field,
    pub pet: Field,
    pub extdp: Field,
    pub extwc: Field,
    pub ha: Field,
    pub hroot: Field,
    pub rootact: Field,
    pub ietflag: i32,
    pub igwetflag: i32,
    pub iseepflag: i32,
    pub steady: bool,
    pub reset_waves: bool,
    pub dt: f64,
    pub feps1: f64,
    pub feps2: f64,
}

#[derive(Clone)]
pub struct UzfState {
    pub dp: Field,
    pub th: Field,
    pub fl: Field,
    pub sp: Field,
    pub nwav: Vec<usize>,
    pub watabold: Field,
    pub wcold: Field,
    pub landtop: Field,
    pub petmax: Field,
}

#[derive(Clone)]
pub struct UzfInput {
    pub config: UzfConfig,
    pub forcing: UzfForcing,
    pub state: UzfState,
}

#[derive(Clone)]
pub struct UzfOutput {
    pub outflow_gw: Field,
    pub local_slope: Field,
    pub recharge: Field,
    pub gwet: Field,
    pub gwd: Field,
    pub uzet: Field,
    pub qsto: Field,
    pub storage_volume: Field,
    pub next: UzfState,
}

pub fn initial_uzf_state(cfg: &UzfConfig, h_init: &[f64]) -> UzfState {
    let n = cfg.cell.len();
    let stride = cfg.stride;
    let mut st = UzfState {
        dp: vec![0.0; n * stride],
        th: vec![0.0; n * stride],
        fl: vec![0.0; n * stride],
        sp: vec![0.0; n * stride],
        nwav: vec![1; n],
        watabold: vec![0.0; n],
        wcold: vec![0.0; n],
        landtop: vec![0.0; n],
        petmax: vec![0.0; n],
    };
    for i in 0..n {
        let c = cfg.cell[i];
        let hg = if c < h_init.len() { h_init[c] } else { 0.0 };
        let watab = hg.clamp(cfg.celbot[i], cfg.celtop[i]);
        st.watabold[i] = watab;
        for k in 0..stride {
            st.th[i * stride + k] = cfg.thtr[i];
        }
        let thick = cfg.celtop[i] - watab;
        let b = i * stride;
        if thick > 0.0 {
            let t = cfg.thti[i];
            st.th[b + 1] = t;
            st.dp[b + 1] = thick;
            let top = (t - cfg.thtr[i]).max(0.0);
            let bottom = (cfg.thts[i] - cfg.thtr[i]).max(0.0);
            st.fl[b + 1] = cfg.vks[i] * (top / bottom).powf(cfg.eps[i]);
            if t < cfg.thtr[i] {
                st.th[b + 1] = cfg.thtr[i];
            }
            if top <= 0.0 {
                st.fl[b + 1] = 0.0;
            }
        } else {
            st.fl[b + 1] = 0.0;
            st.dp[b + 1] = 0.0;
            st.th[b + 1] = cfg.thtr[i];
        }
    }
    for i in 0..n {
        let thk = cfg.celtop[i] - cfg.celbot[i].max(st.watabold[i]);
        if thk > 0.0 {
            let row = &st.th[i * stride..(i + 1) * stride];
            let drow = &st.dp[i * stride..(i + 1) * stride];
            st.wcold[i] =
                unsat_storage(drow, row, st.nwav[i], thk, cfg.thtr[i]) / thk + cfg.thtr[i];
        }
    }
    st
}

pub fn validate_uzf_inputs(inputs: &[UzfInput], ncells: usize) -> Result<()> {
    for inp in inputs {
        let cfg = &inp.config;
        let f = &inp.forcing;
        let st = &inp.state;
        let n = cfg.cell.len();
        ensure!(
            n > 0
                && cfg.stride >= cfg.capacity + 2
                && cfg.capacity >= 1
                && cfg.ntrail >= 1
                && f.dt > 0.0
                && f.dt.is_finite()
                && (0..=2).contains(&f.ietflag)
                && (0..=2).contains(&f.igwetflag)
                && (0..=1).contains(&f.iseepflag),
            "invalid UZF configuration"
        );
        let cols_ok = [
            &cfg.landflag.iter().map(|v| *v as f64).collect::<Vec<_>>(),
            &cfg.surfdep,
            &cfg.vks,
            &cfg.thtr,
            &cfg.thts,
            &cfg.thti,
            &cfg.eps,
            &cfg.area,
            &cfg.celtop,
            &cfg.celbot,
        ]
        .iter()
        .all(|v| v.len() == n);
        ensure!(cols_ok, "UZF static column length mismatch");
        ensure!(
            [&f.finf, &f.pet, &f.extdp, &f.extwc, &f.ha, &f.hroot, &f.rootact,]
                .iter()
                .all(|v| v.len() == n)
                && st.dp.len() == n * cfg.stride
                && st.th.len() == n * cfg.stride
                && st.fl.len() == n * cfg.stride
                && st.sp.len() == n * cfg.stride
                && st.nwav.len() == n
                && st.watabold.len() == n
                && st.wcold.len() == n
                && st.landtop.len() == n
                && st.petmax.len() == n,
            "UZF forcing or state length mismatch"
        );
        for i in 0..n {
            ensure!(
                cfg.cell[i] < ncells
                    && (0..=1).contains(&cfg.landflag[i])
                    && cfg.below[i] >= -1
                    && cfg.below[i] < n as i64
                    && cfg.below[i] != i as i64
                    && st.nwav[i] <= cfg.capacity,
                "invalid UZF column index or wave count"
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn wave_shift(
    dp: &mut [f64],
    th: &mut [f64],
    fl: &mut [f64],
    sp: &mut [f64],
    shft: isize,
    strt: isize,
    stp: isize,
    cntr: isize,
) {
    let mut idx = Vec::new();
    let mut i = strt;
    if cntr > 0 {
        while i <= stp {
            idx.push(i as usize);
            i += cntr;
        }
    } else {
        while i >= stp {
            idx.push(i as usize);
            i += cntr;
        }
    }
    for k in idx {
        let src = (k as isize + shft) as usize;
        th[k] = th[src];
        dp[k] = dp[src];
        fl[k] = fl[src];
        sp[k] = sp[src];
    }
}

#[allow(clippy::too_many_arguments)]
fn leadspeed(
    theta1: f64,
    theta2: f64,
    flux1: f64,
    mut flux2: f64,
    thts: f64,
    thtr: f64,
    eps: f64,
    vks: f64,
) -> f64 {
    let comp1 = theta2 - theta1;
    let comp2 = (flux2 - flux1).abs();
    let comp3 = theta1 - thtr;
    if comp2 < DEM15 {
        flux2 = flux1 + DEM15;
    }
    let speed = if comp1.abs() < DEM30 {
        let thsrinv = 1.0 / (thts - thtr);
        let mut fhold = if comp3 > DEM30 {
            (comp3 * thsrinv).powf(eps)
        } else {
            0.0
        };
        if fhold < DEM30 {
            fhold = DEM30;
        }
        eps * vks * thsrinv * fhold.powf(eps - 1.0)
    } else {
        (flux2 - flux1) / (theta2 - theta1)
    };
    speed.max(DEM30)
}

fn unsat_storage(dp: &[f64], th: &[f64], nw: usize, d1: f64, thtr: f64) -> f64 {
    let dd = d1.min(dp[1]);
    let mut j = nw + 1;
    for k in (1..=nw).rev() {
        if dp[k] - dd < -DEM30 {
            j = k;
        }
    }
    let mut fm = 0.0;
    if j > nw {
        fm += (th[nw] - thtr) * dd;
    } else if nw > 1 {
        if j > 1 {
            fm += (th[j - 1] - thtr) * (dd - dp[j]);
        }
        for jj in j..nw {
            fm += (th[jj] - thtr) * (dp[jj] - dp[jj + 1]);
        }
        fm += (th[nw] - thtr) * dp[nw];
    } else {
        fm += (th[1] - thtr) * dd;
    }
    fm
}

#[allow(clippy::too_many_arguments)]
fn trailwav(
    dp: &mut [f64],
    th: &mut [f64],
    fl: &mut [f64],
    sp: &mut [f64],
    mut nw: usize,
    ntrail: usize,
    thtr: f64,
    thts: f64,
    vks: f64,
    eps: f64,
    surflux: f64,
    cap: usize,
) -> Result<usize> {
    let thtsrinv = 1.0 / (thts - thtr);
    let nwavstm1 = nw - 1;
    let smoist = (surflux / vks).powf(1.0 / eps) * (thts - thtr) + thtr;
    if th[nwavstm1] - smoist > DEM9 {
        let fnuminc = (ntrail * (ntrail + 1)) as f64 * 0.5;
        let smoistinc = (th[nwavstm1] - smoist) / (fnuminc - 1.0);
        let mut jj = ntrail as isize;
        let ftrail = ntrail as f64 + 1.0;
        let nstart = nw;
        for j in nstart..nstart + ntrail {
            ensure!(j <= cap, "UZF NWAVESETS needs to be increased");
            if j > nstart {
                th[j] = th[j - 1] - ((ftrail - jj as f64) * smoistinc);
            } else {
                th[j] = th[j - 1] - DEM9;
            }
            jj -= 1;
            if th[j] <= thtr + DEM9 {
                th[j] = thtr + DEM9;
            }
            fl[j] = vks * (((th[j] - thtr) * thtsrinv).powf(eps));
            sp[j] = leadspeed(th[j], th[j - 1], fl[j], fl[j - 1], thts, thtr, eps, vks);
            dp[j] = 0.0;
            if j == nstart {
                dp[j] += (ntrail + 1) as f64 * DEM9;
            } else {
                dp[j] = dp[j - 1] - DEM9;
            }
        }
        nw = nw + ntrail - 1;
        ensure!(nw < cap, "UZF NWAVESETS needs to be increased");
    } else {
        dp[nw] = 0.0;
        fl[nw] = vks * (((th[nw] - thtr) * thtsrinv).powf(eps));
        th[nw] = smoist;
        sp[nw] = leadspeed(th[nw], th[nw - 1], fl[nw], fl[nw - 1], thts, thtr, eps, vks);
    }
    Ok(nw)
}

#[allow(clippy::too_many_arguments)]
fn leadwav(
    dp: &mut [f64],
    th: &mut [f64],
    fl: &mut [f64],
    sp: &mut [f64],
    mut nw: usize,
    thts: f64,
    thtr: f64,
    vks: f64,
    eps: f64,
    surflux: f64,
    mut time: f64,
    mut itester: i32,
    itrailflg: i32,
    ffcheck: f64,
    feps2: f64,
    delt: f64,
    stride: usize,
) -> (f64, f64, i32, usize) {
    let mut totflux = 0.0;
    if itrailflg == 0 && ffcheck > feps2 {
        fl[nw] = if surflux >= DEM30 { surflux } else { 0.0 };
        th[nw] = (fl[nw] / vks).powf(1.0 / eps) * (thts - thtr) + thtr;
        sp[nw] = leadspeed(th[nw - 1], th[nw], fl[nw - 1], fl[nw], thts, thtr, eps, vks);
        dp[nw] = 0.0;
    }
    let mut diff = 1.0;
    let mut iflx = 0;
    let mut thetab = th[1];
    let mut fluxb = fl[1];
    let mut fluxhld2 = fl[1];
    if nw == 0 {
        itester = 1;
    }
    let mut checktime = vec![0.0; stride];
    let mut more = vec![0i32; stride];
    while diff > DEM6 && itester != 1 {
        let n_cur = nw;
        let nwavp1 = n_cur + 1;
        let timedt = delt - time;
        for j in 1..=n_cur {
            checktime[j] = DEP20;
            more[j] = 0;
        }
        let mut shortest = timedt;
        if n_cur > 2 {
            for j in 2..nwavp1 {
                let ftest = sp[j - 1] - sp[j];
                if ftest.abs() > DEM30 {
                    checktime[j] = (dp[j] - dp[j - 1]) / ftest;
                    if checktime[j] < DEM30 {
                        checktime[j] = DEP20;
                    }
                }
            }
        }
        let mut bottomtime = DEP20;
        if n_cur > 1 && sp[2] > 0.0 {
            let bottom = sp[2].max(DEM15);
            bottomtime = (dp[1] - dp[2]) / bottom;
            if bottomtime < 0.0 {
                bottomtime = DEM12;
            }
        }
        let mut jshort = 0usize;
        for j in (3..=n_cur).rev() {
            if shortest - checktime[j] > -DEM9 {
                more[j] = 1;
                jshort = j;
                shortest = checktime[j];
            }
        }
        for j in 3..=n_cur {
            if shortest - checktime[j] < DEM9 && j != jshort {
                more[j] = 0;
            }
        }
        let mut iremove = 0usize;
        let mut timenew = time;
        let mut fcheck = (time + shortest) - delt;
        if shortest < DEM7 {
            fcheck = -1.0;
        }
        if bottomtime < shortest && time + bottomtime < delt {
            for j in 2..nwavp1 {
                dp[j] += sp[j] * bottomtime;
            }
            fluxb = fl[2];
            thetab = th[2];
            iflx = 1;
            wave_shift(dp, th, fl, sp, 1, 1, n_cur as isize - 1, 1);
            iremove = 1;
            timenew = time + bottomtime;
            sp[1] = 0.0;
        } else if fcheck < 0.0 && n_cur > 2 {
            for j in 2..nwavp1 {
                dp[j] += sp[j] * shortest;
            }
            let mut j = 3usize;
            while j < n_cur + 1 {
                if more[j] == 1 {
                    let theta2 = th[j];
                    let flux2 = fl[j];
                    let (theta1, flux1) = if j == 3 {
                        (thetab, fluxb)
                    } else {
                        (th[j - 2], fl[j - 2])
                    };
                    sp[j] = leadspeed(theta1, theta2, flux1, flux2, thts, thtr, eps, vks);
                    wave_shift(dp, th, fl, sp, 1, j as isize - 1, n_cur as isize - 1, 1);
                    iremove += 1;
                }
                j += 1;
            }
            timenew += shortest;
        } else {
            for j in 2..nwavp1 {
                dp[j] += sp[j] * timedt;
            }
            timenew = delt;
        }
        totflux += fluxhld2 * (timenew - time);
        if iflx == 1 {
            fluxhld2 = fl[1];
            iflx = 0;
        }
        nw = n_cur - iremove;
        time = timenew;
        diff = delt - time;
        if nw == 1 {
            itester = 1;
            break;
        }
    }
    (totflux, time, itester, nw)
}

fn caph(tho: f64, thtr: f64, thts: f64, ha: f64, eps: f64) -> f64 {
    let mut star = (tho - thtr) / (thts - thtr);
    if star < DEM15 {
        star = DEM15;
    }
    let lam = 2.0 / (eps - 3.0);
    let mut caph = -DEM6;
    if star > DEM15 {
        if tho - thts < DEM15 {
            caph = ha * star.powf(-1.0 / lam);
        } else {
            caph = 0.0;
        }
    }
    caph
}

#[allow(clippy::too_many_arguments)]
fn uzet(
    dp: &mut [f64],
    th: &mut [f64],
    fl: &mut [f64],
    sp: &mut [f64],
    mut nw: usize,
    delt: f64,
    ietflag: i32,
    extdpuz: f64,
    extdp: f64,
    pet: f64,
    rootact: f64,
    extwc: f64,
    ha: f64,
    hroot: f64,
    thtr: f64,
    thts: f64,
    vks: f64,
    eps: f64,
    cap: usize,
) -> Result<(f64, usize)> {
    let mut etact = 0.0;
    if extdpuz < DEM7 || extdp <= 0.0 {
        return Ok((etact, nw));
    }
    let petsub = rootact * pet * extdpuz / extdp;
    let mut thetaout = delt * petsub / extdp;
    if ietflag == 1 {
        thetaout = delt * pet / extdp;
    }
    if thetaout < DEM10 {
        return Ok((etact, nw));
    }
    let depth = dp[1];
    let st = unsat_storage(dp, th, nw, depth, thtr);
    if st < DEM4 {
        return Ok((etact, nw));
    }
    let nwv = nw;
    let dp0 = dp[..nwv + 1].to_vec();
    let th0 = th[..nwv + 1].to_vec();
    let fl0 = fl[..nwv + 1].to_vec();
    let sp0 = sp[..nwv + 1].to_vec();
    let mut factor = 1.0;
    let thtsrinv = 1.0 / (thts - thtr).max(DEM7);
    let mut fmp = 0.0;
    let mut extwc1 = extwc - thtr;
    if extwc1 < DEM6 {
        extwc1 = DEM7;
    }
    let mut fm = st;
    let mut k = 0usize;
    let mut itest = 0i32;
    let th_floor = thtr + extwc1;
    let mut numadd;
    while itest == 0 {
        k += 1;
        if k > 1 && petsub > 0.0 && (fmp - petsub).abs() > DEM5 * petsub && fm > 0.0 {
            factor /= fm / petsub;
        }
        if nw == 1 && dp[1] <= extdpuz {
            if ietflag == 2 {
                thetaout = (factor * fl[1] * (caph(th[1], thtr, thts, ha, eps) - hroot)).max(0.0);
            }
            if th[1] - thetaout > th_floor {
                th[1] -= thetaout;
                fl[1] = vks * (((th[1] - thtr) * thtsrinv).powf(eps));
            } else if th[1] > th_floor {
                th[1] = th_floor;
                fl[1] = vks * (((th[1] - thtr) * thtsrinv).powf(eps));
            }
        } else if nw > 1 && dp[nw] > extdpuz {
            if ietflag == 2 {
                thetaout = (factor * fl[nw] * (caph(th[nw], thtr, thts, ha, eps) - hroot)).max(0.0);
            }
            numadd = 0;
            if th[nw] - thetaout > th_floor {
                th[nw + 1] = th[nw] - thetaout;
                numadd = 1;
            } else if th[nw] > th_floor {
                th[nw + 1] = th_floor;
                numadd = 1;
            }
            if numadd == 1 {
                fl[nw + 1] = vks * (((th[nw + 1] - thtr) * thtsrinv).powf(eps));
                sp[nw + 1] =
                    leadspeed(th[nw], th[nw + 1], fl[nw], fl[nw + 1], thts, thtr, eps, vks);
                dp[nw + 1] = extdpuz;
                nw += 1;
                ensure!(nw <= cap, "UZF NWAVESETS needs to be increased");
            }
        } else if nw == 1 {
            if ietflag == 2 {
                thetaout = (factor * fl[1] * (caph(th[1], thtr, thts, ha, eps) - hroot)).max(0.0);
            }
            if thetaout > DEM30 && th[1] > th_floor {
                let th2 = if th[1] - thetaout > th_floor {
                    th[1] - thetaout
                } else {
                    th_floor
                };
                th[2] = th2;
                fl[2] = vks * (((th2 - thtr) * thtsrinv).powf(eps));
                dp[2] = extdpuz;
                sp[2] = leadspeed(th[1], th2, fl[1], fl[2], thts, thtr, eps, vks);
                nw += 1;
                ensure!(nw <= cap, "UZF NWAVESETS needs to be increased");
            }
        } else {
            let mut kk;
            if dp[1] - extdpuz > DEM7 {
                let mut j = 2usize;
                let diff = loop {
                    let d = dp[j] - extdpuz;
                    if d > 0.0 {
                        j += 1;
                    } else {
                        kk = j;
                        break d;
                    }
                };
                if th[kk] > th_floor {
                    if diff.abs() > DEM5 {
                        wave_shift(dp, th, fl, sp, -1, nw as isize + 1, kk as isize, -1);
                        dp[kk] = extdpuz;
                        nw += 1;
                        ensure!(nw <= cap, "UZF NWAVESETS needs to be increased");
                    }
                } else {
                    let mut jhold = nw;
                    let mut i = kk + 1;
                    while i < nw {
                        if th[i] > th_floor {
                            jhold = i;
                            break;
                        }
                        i += 1;
                    }
                    kk = jhold;
                }
            } else {
                kk = 1;
            }
            while kk <= nw {
                if ietflag == 2 {
                    thetaout =
                        (factor * fl[kk] * (caph(th[kk], thtr, thts, ha, eps) - hroot)).max(0.0);
                }
                if th[kk] > th_floor {
                    if th[kk] - thetaout > th_floor {
                        th[kk] -= thetaout;
                    } else {
                        th[kk] = th_floor;
                    }
                    if kk == 1 {
                        fl[kk] = vks * (((th[kk] - thtr) * thtsrinv).powf(eps));
                    }
                    if kk > 1 {
                        let flux1 = vks * (((th[kk - 1] - thtr) * thtsrinv).powf(eps));
                        let flux2 = vks * (((th[kk] - thtr) * thtsrinv).powf(eps));
                        fl[kk] = flux2;
                        sp[kk] = leadspeed(th[kk - 1], th[kk], flux1, flux2, thts, thtr, eps, vks);
                    }
                }
                kk += 1;
            }
        }
        let mut kj = 1usize;
        while kj <= nw.saturating_sub(1) {
            if (th[kj] - th[kj + 1]).abs() < DEM6 {
                wave_shift(dp, th, fl, sp, 1, kj as isize + 1, nw as isize - 1, 1);
                nw -= 1;
            } else {
                kj += 1;
            }
        }
        let depth = dp[1];
        fm = unsat_storage(dp, th, nw, depth, thtr);
        etact = st - fm;
        fm = etact / delt;
        if etact < 0.0 || (petsub - fm < -DEM15 && ietflag == 2) {
            dp[..nwv + 1].copy_from_slice(&dp0);
            th[..nwv + 1].copy_from_slice(&th0);
            fl[..nwv + 1].copy_from_slice(&fl0);
            sp[..nwv + 1].copy_from_slice(&sp0);
            nw = nwv;
            etact = 0.0;
        } else {
            itest = 1;
        }
        fmp = fm;
        if k > 100 {
            itest = 1;
        } else if ietflag < 2 {
            fmp = petsub;
            itest = 1;
        }
    }
    Ok((etact, nw))
}

#[allow(clippy::too_many_arguments)]
fn uzflow(
    dp: &mut [f64],
    th: &mut [f64],
    fl: &mut [f64],
    sp: &mut [f64],
    mut nw: usize,
    thick: f64,
    thickold: f64,
    surflux: f64,
    delt: f64,
    ietflag: i32,
    feps1: f64,
    feps2: f64,
    ntrail: usize,
    thtr: f64,
    thts: f64,
    vks: f64,
    eps: f64,
    extdpuz: f64,
    extdp: f64,
    pet: f64,
    rootact: f64,
    extwc: f64,
    ha: f64,
    hroot: f64,
    cap: usize,
    stride: usize,
) -> Result<(f64, f64, usize)> {
    let mut time = 0.0;
    let mut totflux = 0.0;
    let mut itrailflg = 0i32;
    if thick - thickold > feps1 {
        if (th[1] - thtr).abs() > DEM6 {
            wave_shift(dp, th, fl, sp, -1, nw as isize + 1, 2, -1);
            if dp[2] < DEM30 {
                dp[2] = (ntrail + 2) as f64 * DEM6;
            }
            if th[2] > thtr {
                sp[2] = fl[2] / (th[2] - thtr);
            } else {
                sp[2] = 0.0;
            }
            th[1] = thtr;
            fl[1] = 0.0;
            sp[1] = 0.0;
            dp[1] = thick;
            nw += 1;
            ensure!(nw < cap, "UZF NWAVESETS needs to be increased");
        } else {
            dp[1] = thick;
        }
    }
    let ffcheck = surflux - fl[nw];
    let mut itester = 0i32;
    if ffcheck.abs() > feps2 {
        nw += 1;
        ensure!(nw < cap, "UZF NWAVESETS needs to be increased");
    } else if nw == 1 {
        itester = 1;
    }
    if nw > 1 {
        if ffcheck < -feps2 {
            nw = trailwav(
                dp, th, fl, sp, nw, ntrail, thtr, thts, vks, eps, surflux, cap,
            )?;
            itrailflg = 1;
        }
        let (tf, t, it, n) = leadwav(
            dp, th, fl, sp, nw, thts, thtr, vks, eps, surflux, time, itester, itrailflg, ffcheck,
            feps2, delt, stride,
        );
        time = t;
        itester = it;
        nw = n;
        totflux += tf;
    }
    if itester == 1 {
        totflux += (delt - time) * fl[1];
    }
    let mut etact = 0.0;
    if ietflag > 0 {
        let (et, n) = uzet(
            dp, th, fl, sp, nw, delt, ietflag, extdpuz, extdp, pet, rootact, extwc, ha, hroot,
            thtr, thts, vks, eps, cap,
        )?;
        etact = et;
        nw = n;
    }
    Ok((totflux, etact, nw))
}

#[allow(clippy::too_many_arguments)]
fn update_wav(
    dp: &mut [f64],
    th: &mut [f64],
    fl: &mut [f64],
    sp: &mut [f64],
    mut nw: usize,
    watab: f64,
    mut watabold: f64,
    celtop: f64,
    thtr: f64,
    thti: f64,
    thts: f64,
    vks: f64,
    eps: f64,
    _delt: f64,
    iss: i32,
    itest: i32,
) -> (usize, f64) {
    let bot = watab;
    let thick = celtop - bot;
    let nwavhld = nw;
    if itest == 1 {
        fl[1] = 0.0;
        th[1] = thtr;
        return (nw, watabold);
    }
    if iss == 1 {
        let thtsrinv = 1.0 / (thts - thtr).max(DEM7);
        watabold = watab;
        th[1] = thti;
        fl[1] = vks * (((th[1] - thtr) * thtsrinv).powf(eps));
        dp[1] = thick;
        sp[1] = thick;
        nw = 1;
    } else {
        if watab - watabold > DEM30 {
            let mut j = 0usize;
            for k in (1..=nw).rev() {
                if dp[k] - thick < -DEM30 {
                    j = k;
                }
            }
            dp[1] = thick;
            if j > 1 {
                sp[1] = 0.0;
                let nw_new = nw - j + 2;
                th[1] = th[j - 1];
                fl[1] = fl[j - 1];
                if j > 2 {
                    wave_shift(
                        dp,
                        th,
                        fl,
                        sp,
                        (j - 2) as isize,
                        2,
                        nwavhld as isize - (j - 2) as isize,
                        1,
                    );
                }
                nw = nw_new;
            } else if j == 0 {
                sp[1] = 0.0;
                th[1] = th[nw];
                fl[1] = fl[nw];
                nw = 1;
            }
        }
        if thick <= 0.0 {
            sp[1] = 0.0;
            nw = 1;
            th[1] = thtr;
            fl[1] = 0.0;
        }
        watabold = watab;
    }
    (nw, watabold)
}

#[allow(clippy::too_many_arguments)]
fn sim_gwet(
    igwetflag: i32,
    s: f64,
    x: f64,
    c: f64,
    b: f64,
    h: f64,
    celtop: f64,
    celbot: f64,
    area: f64,
) -> (f64, f64, f64) {
    if b > h || x < DEM6 || c == 0.0 {
        return (0.0, 0.0, 0.0);
    }
    if igwetflag == 1 {
        let (mut trhs, mut thcof) = if h > s - x && h < s {
            (c - c * s / x, -c / x)
        } else if h >= s {
            (c, 0.0)
        } else {
            return (0.0, 0.0, 0.0);
        };
        let depth = (h - (s - x)).clamp(0.0, celtop - celbot);
        let (scale, _) = scubic(depth, DEM4 * x);
        trhs *= scale;
        thcof *= scale;
        ((trhs - thcof * h) * area, thcof * area, trhs * area)
    } else if igwetflag == 2 {
        let depth = (h - (s - x)).max(0.0);
        let (scale, _) = scubic(depth, DEM3 * x);
        let et = c * scale;
        (et * area, 0.0, et * area)
    } else {
        (0.0, 0.0, 0.0)
    }
}

struct UzfPass {
    outflow: Field,
    next: UzfState,
    rch: Field,
    gwet: Field,
    gwd: Field,
    uzet: Field,
    qsto: Field,
    storage_volume: Field,
}

#[allow(clippy::too_many_arguments)]
fn uzf_solve_pass(
    cfg: &UzfConfig,
    forcing: &UzfForcing,
    state: &UzfState,
    h: &[f64],
    active: &[f64],
    commit: bool,
) -> Result<UzfPass> {
    let n = cfg.cell.len();
    let stride = cfg.stride;
    let delt = forcing.dt;
    let iss = if forcing.steady { 1i32 } else { 0i32 };
    let mut landtop = state.landtop.clone();
    let mut petmax = state.petmax.clone();
    let mut extdp_obj = forcing.extdp.clone();
    let mut extdpuz = vec![0.0; n];
    let mut finf_obj = vec![0.0; n];
    let mut sinf = vec![0.0; n];
    let mut extwc_obj = vec![0.0; n];
    let mut ha = vec![0.0; n];
    let mut hroot = vec![0.0; n];
    let mut rootact = vec![0.0; n];

    for i in 0..n {
        let below = cfg.below[i];
        let lf = cfg.landflag[i];
        if lf == 1 {
            finf_obj[i] = forcing.finf[i];
            sinf[i] = forcing.finf[i];
        }
        let thick_col = cfg.celtop[i] - cfg.celbot[i];
        let extdp_i = forcing.extdp[i];
        extdp_obj[i] = extdp_i;
        if lf > 0 {
            landtop[i] = cfg.celtop[i];
            petmax[i] = forcing.pet[i];
        }
        if landtop[i] - extdp_i < cfg.celbot[i] {
            extdpuz[i] = thick_col;
        } else {
            extdpuz[i] = cfg.celtop[i] - (landtop[i] - extdp_i);
        }
        if extdpuz[i] < 0.0 {
            extdpuz[i] = 0.0;
        }
        if extdpuz[i] > DEM7 && extdp_i < DEM7 {
            extdp_obj[i] = extdpuz[i];
        }
        extwc_obj[i] = forcing.extwc[i];
        ha[i] = forcing.ha[i];
        hroot[i] = forcing.hroot[i];
        rootact[i] = forcing.rootact[i];
        if below >= 0 {
            let b = below as usize;
            landtop[b] = landtop[i];
            petmax[b] = petmax[i];
            extwc_obj[b] = forcing.extwc[i];
            ha[b] = forcing.ha[i];
            hroot[b] = forcing.hroot[i];
            rootact[b] = forcing.rootact[i];
        }
    }

    let mut pet_uz = petmax.clone();
    let mut dp = state.dp.clone();
    let mut th = state.th.clone();
    let mut fl = state.fl.clone();
    let mut sp = state.sp.clone();
    let mut nwav = state.nwav.clone();
    let mut watabold = state.watabold.clone();
    if forcing.reset_waves {
        for i in 0..n {
            let b = i * stride;
            nwav[i] = 1;
            for k in 0..stride {
                dp[b + k] = 0.0;
                th[b + k] = cfg.thtr[i];
            }
            let thick0 = cfg.celtop[i] - state.watabold[i];
            if thick0 > 0.0 {
                dp[b + 1] = thick0;
                th[b + 1] = cfg.thti[i];
                let top0 = (th[b + 1] - cfg.thtr[i]).max(0.0);
                let bot0 = (cfg.thts[i] - cfg.thtr[i]).max(0.0);
                fl[b + 1] = cfg.vks[i] * (top0 / bot0).powf(cfg.eps[i]);
                if th[b + 1] < cfg.thtr[i] {
                    th[b + 1] = cfg.thtr[i];
                }
                sp[b + 1] = 0.0;
                if top0 <= 0.0 {
                    fl[b + 1] = 0.0;
                }
            } else {
                fl[b + 1] = 0.0;
                dp[b + 1] = 0.0;
                sp[b + 1] = 0.0;
                th[b + 1] = cfg.thtr[i];
            }
        }
    }
    let wcold = state.wcold.clone();

    let mut rch = vec![0.0; n];
    let mut gwet = vec![0.0; n];
    let mut gwd = vec![0.0; n];
    let mut uzet_out = vec![0.0; n];
    let mut qsto = vec![0.0; n];
    let mut storage_volume = vec![0.0; n];
    let mut watab_out = vec![0.0; n];
    let mut wcnew = vec![0.0; n];
    let mut hcof = vec![0.0; n];
    let mut rhs = vec![0.0; n];

    for i in 0..n {
        let b = i * stride;
        let hgwf = h[cfg.cell[i]];
        if active[i] == 0.0 {
            watab_out[i] = hgwf.clamp(cfg.celbot[i], cfg.celtop[i]);
            wcnew[i] = wcold[i];
            continue;
        }
        let below = cfg.below[i];
        let watab_old_i = watabold[i];
        let watab = hgwf.clamp(cfg.celbot[i], cfg.celtop[i]);
        let mut surflux = finf_obj[i];
        if cfg.below[i] >= 0 {
            finf_obj[below as usize] = 0.0;
        }
        if surflux > cfg.vks[i] {
            surflux = cfg.vks[i];
        }
        let mut trhs_fin = 0.0;
        let mut thcof_fin = 0.0;
        if cfg.landflag[i] == 1 {
            let range_r = cfg.surfdep[i];
            let (scale, _) = slinear(cfg.celtop[i] - hgwf, range_r);
            let q = surflux;
            let mut finfact = q;
            if scale < 1.0 {
                finfact = q * scale;
                trhs_fin = finfact * cfg.area[i] * cfg.celtop[i] / range_r.max(DPREC);
                thcof_fin = finfact * cfg.area[i] / range_r.max(DPREC);
            } else {
                trhs_fin = finfact * cfg.area[i];
            }
            surflux = finfact;
        }

        let mut seep = 0.0;
        let mut trhs_seep = 0.0;
        let mut thcof_seep = 0.0;
        if forcing.iseepflag > 0 && cfg.landflag[i] == 1 {
            let q_seep = cfg.area[i] * cfg.vks[i];
            let range_s = cfg.surfdep[i];
            let (scale_s, _) = scubic_linear(hgwf - cfg.celtop[i], range_s);
            let x_s = hgwf - cfg.celtop[i];
            seep = scale_s * q_seep * x_s / range_s;
            trhs_seep = scale_s * q_seep * cfg.celtop[i] / range_s;
            thcof_seep = -scale_s * q_seep / range_s;
            if seep < 0.0 {
                seep = 0.0;
                trhs_seep = 0.0;
                thcof_seep = 0.0;
            }
        }

        let mut totflux;
        let mut etact = 0.0;
        let mut test = watab;
        if watabold[i] - test < -DEM15 {
            test = watabold[i];
        }
        let mut nw_i = nwav[i];
        let dp_i = &mut dp[b..b + stride];
        let th_i = &mut th[b..b + stride];
        let fl_i = &mut fl[b..b + stride];
        let sp_i = &mut sp[b..b + stride];
        if cfg.celtop[i] - test > DEM15 {
            if iss == 0 {
                let thick = cfg.celtop[i] - watab;
                let thickold = cfg.celtop[i] - watabold[i];
                if thickold < 0.0 {
                    for iwav in 1..7 {
                        th_i[iwav] = cfg.thtr[i];
                        dp_i[iwav] = 0.0;
                        sp_i[iwav] = 0.0;
                        fl_i[iwav] = 0.0;
                    }
                    nw_i = 1;
                }
                let (tf, et, n_out) = uzflow(
                    dp_i,
                    th_i,
                    fl_i,
                    sp_i,
                    nw_i,
                    thick,
                    thickold,
                    surflux,
                    delt,
                    forcing.ietflag,
                    forcing.feps1,
                    forcing.feps2,
                    cfg.ntrail,
                    cfg.thtr[i],
                    cfg.thts[i],
                    cfg.vks[i],
                    cfg.eps[i],
                    extdpuz[i],
                    extdp_obj[i],
                    pet_uz[i],
                    rootact[i],
                    extwc_obj[i],
                    ha[i],
                    hroot[i],
                    cfg.capacity,
                    stride,
                )?;
                totflux = tf;
                etact = et;
                nw_i = n_out;
                if watab - watabold[i] > DEM30 {
                    let fm1 =
                        unsat_storage(dp_i, th_i, nw_i, cfg.celtop[i] - watabold[i], cfg.thtr[i]);
                    let fm2 = unsat_storage(dp_i, th_i, nw_i, cfg.celtop[i] - watab, cfg.thtr[i]);
                    totflux += fm1 - fm2;
                }
                if below >= 0 {
                    let bi = below as usize;
                    let (scale_a, _) = sscurve(hgwf - (cfg.celbot[i] - DEM5), DEM5);
                    let finf_below = (1.0 - scale_a) * totflux / delt;
                    let mut fcheck = finf_below - cfg.vks[bi];
                    if fcheck < DEM14 {
                        fcheck = 0.0;
                    }
                    finf_obj[bi] = finf_below - fcheck;
                    totflux = scale_a * totflux + fcheck * delt;
                }
                trhs_fin = totflux * cfg.area[i] / delt;
                thcof_fin = 0.0;
                if commit {
                    let (n2, wb) = update_wav(
                        dp_i,
                        th_i,
                        fl_i,
                        sp_i,
                        nw_i,
                        watab,
                        watabold[i],
                        cfg.celtop[i],
                        cfg.thtr[i],
                        cfg.thti[i],
                        cfg.thts[i],
                        cfg.vks[i],
                        cfg.eps[i],
                        delt,
                        iss,
                        0,
                    );
                    nw_i = n2;
                    watabold[i] = wb;
                }
            } else {
                totflux = surflux * delt;
                if commit {
                    let (n2, wb) = update_wav(
                        dp_i,
                        th_i,
                        fl_i,
                        sp_i,
                        nw_i,
                        watab,
                        watabold[i],
                        cfg.celtop[i],
                        cfg.thtr[i],
                        cfg.thti[i],
                        cfg.thts[i],
                        cfg.vks[i],
                        cfg.eps[i],
                        delt,
                        iss,
                        0,
                    );
                    nw_i = n2;
                    watabold[i] = wb;
                }
                trhs_fin = totflux * cfg.area[i] / delt;
                thcof_fin = 0.0;
            }
        } else {
            totflux = surflux * delt;
            if commit {
                let (n2, wb) = update_wav(
                    dp_i,
                    th_i,
                    fl_i,
                    sp_i,
                    nw_i,
                    watab,
                    watabold[i],
                    cfg.celtop[i],
                    cfg.thtr[i],
                    cfg.thti[i],
                    cfg.thts[i],
                    cfg.vks[i],
                    cfg.eps[i],
                    delt,
                    iss,
                    1,
                );
                nw_i = n2;
                watabold[i] = wb;
            }
        }

        nwav[i] = nw_i;
        rch[i] = totflux * cfg.area[i] / delt;
        gwd[i] = seep;
        let hcof1 = thcof_fin + thcof_seep;
        let trhs1 = trhs_fin + trhs_seep;

        let mut gwet_i = 0.0;
        let mut thcof2 = 0.0;
        let mut trhs2 = 0.0;
        if forcing.igwetflag > 0 {
            let gwpet_i = (pet_uz[i] - etact / delt).max(0.0);
            let (g, t2, r2) = sim_gwet(
                forcing.igwetflag,
                landtop[i],
                extdp_obj[i],
                gwpet_i,
                cfg.celbot[i],
                hgwf,
                cfg.celtop[i],
                cfg.celbot[i],
                cfg.area[i],
            );
            gwet_i = g;
            thcof2 = t2;
            trhs2 = r2;
        }
        gwet[i] = gwet_i;
        if forcing.ietflag > 0 && below >= 0 {
            let mut pet_down = 0.0;
            if extdpuz[below as usize] > DEM3 {
                pet_down = pet_uz[i] - etact / delt - gwet[i] / cfg.area[i];
                if pet_down < 0.0 {
                    pet_down = 0.0;
                }
            }
            pet_uz[below as usize] = pet_down;
        }

        uzet_out[i] = etact * cfg.area[i] / delt;
        let thk = cfg.celtop[i] - cfg.celbot[i].max(watab);
        let wc = if thk > 0.0 {
            unsat_storage(dp_i, th_i, nw_i, thk, cfg.thtr[i]) / thk + cfg.thtr[i]
        } else {
            0.0
        };
        wcnew[i] = wc;
        watab_out[i] = watab;
        if !forcing.steady {
            let thk_old = cfg.celtop[i] - cfg.celbot[i].max(watab_old_i);
            let mut qval = 0.0;
            if thk > 0.0 {
                qval += thk * (wc - cfg.thtr[i]);
            }
            if thk_old > 0.0 {
                qval -= thk_old * (wcold[i] - cfg.thtr[i]);
            }
            qsto[i] = qval * cfg.area[i] / delt;
        }
        storage_volume[i] = if thk > 0.0 {
            thk * (wc - cfg.thtr[i]) * cfg.area[i]
        } else {
            0.0
        };

        hcof[i] = hcof1 + thcof2;
        rhs[i] = -trhs1 + trhs2;
    }

    let mut outflow = vec![0.0; n];
    for i in 0..n {
        outflow[i] = (rhs[i] - hcof[i] * h[cfg.cell[i]]) * active[i];
    }
    let next = if commit {
        UzfState {
            dp,
            th,
            fl,
            sp,
            nwav,
            watabold,
            wcold: wcnew.clone(),
            landtop,
            petmax,
        }
    } else {
        state.clone()
    };
    Ok(UzfPass {
        outflow,
        next,
        rch,
        gwet,
        gwd,
        uzet: uzet_out,
        qsto,
        storage_volume,
    })
}

pub fn evaluate_uzf(
    cfg: &UzfConfig,
    forcing: &UzfForcing,
    state: &UzfState,
    h: &[f64],
    active: &[f64],
) -> Result<UzfOutput> {
    let pass = uzf_solve_pass(cfg, forcing, state, h, active, true)?;
    let mut slope = vec![0.0; active.len()];
    for i in 0..active.len() {
        if active[i] == 0.0 {
            continue;
        }
        let mut hp = h.to_vec();
        hp[cfg.cell[i]] += TANGENT_EPS;
        let pass2 = uzf_solve_pass(cfg, forcing, state, &hp, active, false)?;
        slope[i] = (pass2.outflow[i] - pass.outflow[i]) / TANGENT_EPS;
    }
    Ok(UzfOutput {
        outflow_gw: pass.outflow,
        local_slope: slope,
        recharge: pass.rch,
        gwet: pass.gwet,
        gwd: pass.gwd,
        uzet: pass.uzet,
        qsto: pass.qsto,
        storage_volume: pass.storage_volume,
        next: pass.next,
    })
}
