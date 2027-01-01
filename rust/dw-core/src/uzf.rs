// SPDX-License-Identifier: AGPL-3.0-only
//! MODFLOW 6.6.2 UZF6 kinematic-wave, ET and groundwater exchange port of
//! DARCY_WARP_PACKAGE.physics.uzf6. Wave arrays use one-based indices with
//! index 0 unused and a padded row stride capacity + 8.

use crate::smoothing::{scubic, scubic_linear, slinear, sscurve, DPREC};
use crate::{flow::Field, Result};
use rayon::prelude::*;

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
    pub cross_tangent: Vec<(usize, usize, f64)>,
    pub applied: Field,
    pub infiltration: Field,
    pub rejected: Field,
    pub percolation: Field,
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
                && cfg.below.len() == n
                && cfg.stride >= cfg.capacity + 8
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

// Each IVERTCON edge has one writer. Walk from roots, preserving external
// object numbers for storage, diagnostic records and restart.
fn chain_order(cfg: &UzfConfig) -> Result<(Vec<usize>, Vec<usize>)> {
    let n = cfg.cell.len();
    let mut parent = vec![false; n];
    for (i, &b) in cfg.below.iter().enumerate() {
        if b < 0 {
            continue;
        }
        let j = b as usize;
        ensure!(
            j < n && !parent[j],
            "UZF IVERTCON must form disjoint chains"
        );
        ensure!(
            (cfg.area[i] - cfg.area[j]).abs() <= DEM6,
            "unequal UZF IVERTCON areas"
        );
        ensure!(
            cfg.landflag[j] == 0,
            "UZF IVERTCON target cannot receive land forcing"
        );
        parent[j] = true;
    }
    let mut order = Vec::with_capacity(n);
    let mut offsets = vec![0];
    for i in 0..n {
        if parent[i] {
            continue;
        }
        let mut j = i as i64;
        while j >= 0 {
            order.push(j as usize);
            j = cfg.below[j as usize];
        }
        offsets.push(order.len());
    }
    ensure!(order.len() == n, "UZF IVERTCON cycle");
    Ok((order, offsets))
}

#[derive(Default, Copy, Clone)]
struct Input {
    landtop: f64,
    petmax: f64,
    water: f64,
    pet: f64,
}

#[derive(Default, Copy, Clone)]
struct Row {
    outflow: f64,
    recharge: f64,
    gwet: f64,
    gwd: f64,
    uzet: f64,
    qsto: f64,
    storage_volume: f64,
    infiltration: f64,
    rejected: f64,
    percolation: f64,
    nwav: usize,
    watab: f64,
    wc: f64,
    slope: f64,
    incoming: Input,
}

fn root_depth(c: &UzfConfig, f: &UzfForcing, i: usize, landtop: f64) -> f64 {
    (c.celtop[i] - (landtop - f.extdp[i])).clamp(0., c.celtop[i] - c.celbot[i])
}

struct Waves<'a> {
    dp: &'a mut [f64],
    th: &'a mut [f64],
    fl: &'a mut [f64],
    sp: &'a mut [f64],
}
#[derive(Clone, Copy)]
struct Trial<'a> {
    cfg: &'a UzfConfig,
    forcing: &'a UzfForcing,
    state: &'a UzfState,
    h: &'a [f64],
    active: &'a [f64],
}

fn advance(
    trial: Trial,
    i: usize,
    incoming: Input,
    delta: f64,
    waves: Waves,
) -> Result<(Row, Input)> {
    let Trial {
        cfg,
        forcing,
        state,
        h,
        active,
    } = trial;
    let mut result = Row {
        incoming,
        watab: state.watabold[i],
        wc: state.wcold[i],
        nwav: state.nwav[i],
        ..Row::default()
    };
    let mut next = Input {
        landtop: incoming.landtop,
        petmax: incoming.petmax,
        ..Input::default()
    };
    let stride = cfg.stride;
    let Waves {
        dp: dp_i,
        th: th_i,
        fl: fl_i,
        sp: sp_i,
    } = waves;
    let b = i * stride;
    dp_i.copy_from_slice(&state.dp[b..b + stride]);
    th_i.copy_from_slice(&state.th[b..b + stride]);
    fl_i.copy_from_slice(&state.fl[b..b + stride]);
    sp_i.copy_from_slice(&state.sp[b..b + stride]);
    if active[i] == 0. {
        return Ok((result, next));
    }
    let hgwf = h[cfg.cell[i]] + delta;
    let commit = delta == 0.;
    let below = cfg.below[i];
    let watab_old_i = state.watabold[i];
    let mut wb_old = watab_old_i;
    let watab = hgwf.clamp(cfg.celbot[i], cfg.celtop[i]);
    let mut nw_i = state.nwav[i];
    if forcing.reset_waves {
        nw_i = 1;
        dp_i.fill(0.);
        th_i.fill(cfg.thtr[i]);
        fl_i.fill(0.);
        sp_i.fill(0.);
        let depth = cfg.celtop[i] - wb_old;
        if depth > 0. {
            dp_i[1] = depth;
            th_i[1] = cfg.thti[i];
            fl_i[1] = cfg.vks[i]
                * ((cfg.thti[i] - cfg.thtr[i]) / (cfg.thts[i] - cfg.thtr[i])).powf(cfg.eps[i]);
        }
    }
    let ext_depth = root_depth(cfg, forcing, i, incoming.landtop);
    let extdp = if ext_depth > DEM7 && forcing.extdp[i] < DEM7 {
        ext_depth
    } else {
        forcing.extdp[i]
    };
    let mut surflux = incoming.water;
    let delt = forcing.dt;
    let iss = i32::from(forcing.steady);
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
    if wb_old - test < -DEM15 {
        test = wb_old;
    }
    if cfg.celtop[i] - test > DEM15 {
        if iss == 0 {
            let thick = cfg.celtop[i] - watab;
            let thickold = cfg.celtop[i] - wb_old;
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
                ext_depth,
                extdp,
                incoming.pet,
                forcing.rootact[i],
                forcing.extwc[i],
                forcing.ha[i],
                forcing.hroot[i],
                cfg.capacity,
                stride,
            )?;
            totflux = tf;
            etact = et;
            nw_i = n_out;
            if watab - wb_old > DEM30 {
                let fm1 = unsat_storage(dp_i, th_i, nw_i, cfg.celtop[i] - wb_old, cfg.thtr[i]);
                let fm2 = unsat_storage(dp_i, th_i, nw_i, cfg.celtop[i] - watab, cfg.thtr[i]);
                totflux += fm1 - fm2;
            }
            if below >= 0 && active[below as usize] != 0. {
                let bi = below as usize;
                let (scale_a, _) = sscurve(hgwf - (cfg.celbot[i] - DEM5), DEM5);
                let finf_below = (1.0 - scale_a) * totflux / delt;
                let mut fcheck = finf_below - cfg.vks[bi];
                if fcheck < DEM14 {
                    fcheck = 0.0;
                }
                next.water = finf_below - fcheck;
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
                    wb_old,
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
                wb_old = wb;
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
                    wb_old,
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
                wb_old = wb;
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
                wb_old,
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
            wb_old = wb;
        }
    }

    result.nwav = nw_i;
    result.watab = wb_old;
    result.recharge = totflux * cfg.area[i] / delt;
    result.gwd = seep;
    let hcof1 = thcof_fin + thcof_seep;
    let trhs1 = trhs_fin + trhs_seep;

    let mut gwet_i = 0.0;
    let mut thcof2 = 0.0;
    let mut trhs2 = 0.0;
    if forcing.igwetflag > 0 {
        let gwpet_i = (incoming.pet - etact / delt).max(0.0);
        let (g, t2, r2) = sim_gwet(
            forcing.igwetflag,
            incoming.landtop,
            extdp,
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
    result.gwet = gwet_i;
    if forcing.ietflag > 0 && below >= 0 {
        let mut pet_down = 0.0;
        if root_depth(cfg, forcing, below as usize, incoming.landtop) > DEM3 {
            pet_down = incoming.pet - etact / delt - result.gwet / cfg.area[i];
            if pet_down < 0.0 {
                pet_down = 0.0;
            }
        }
        next.pet = pet_down;
    }

    result.uzet = etact * cfg.area[i] / delt;
    let thk = cfg.celtop[i] - cfg.celbot[i].max(watab);
    let wc = if thk > 0.0 {
        unsat_storage(dp_i, th_i, nw_i, thk, cfg.thtr[i]) / thk + cfg.thtr[i]
    } else {
        0.0
    };
    result.wc = wc;

    if !forcing.steady {
        let thk_old = cfg.celtop[i] - cfg.celbot[i].max(watab_old_i);
        let mut qval = 0.0;
        if thk > 0.0 {
            qval += thk * (wc - cfg.thtr[i]);
        }
        if thk_old > 0.0 {
            qval -= thk_old * (state.wcold[i] - cfg.thtr[i]);
        }
        result.qsto = qval * cfg.area[i] / delt;
    }
    result.storage_volume = if thk > 0.0 {
        thk * (wc - cfg.thtr[i]) * cfg.area[i]
    } else {
        0.0
    };

    result.outflow = (-trhs1 + trhs2) - (hcof1 + thcof2) * hgwf;
    result.infiltration = surflux * cfg.area[i];
    result.rejected = (incoming.water - surflux) * cfg.area[i];
    result.percolation = next.water * cfg.area[i];
    Ok((result, next))
}

// Hand each worker disjoint output slices and one scratch wave row. A
// perturbation starts at the changed object and stops when routing is unchanged.
struct Job<'a> {
    trial: Trial<'a>,
    ids: &'a [usize],
    rows: &'a mut [Row],
    waves: Vec<Waves<'a>>,
    cross: Vec<(usize, usize, f64)>,
}
fn solve_chains(job: &mut Job) -> Result<()> {
    let t = job.trial;
    let c = t.cfg;
    let mut scratch = vec![0.; 4 * c.stride];
    let mut incoming = Input::default();
    for (k, w) in job.waves.drain(..).enumerate() {
        let i = job.ids[k];
        if k == 0 || c.below[job.ids[k - 1]] < 0 {
            incoming = Input {
                landtop: t.state.landtop[i],
                petmax: t.state.petmax[i],
                ..Input::default()
            };
        }
        if c.landflag[i] == 1 {
            incoming = Input {
                landtop: c.celtop[i],
                petmax: t.forcing.pet[i],
                pet: t.forcing.pet[i],
                water: t.forcing.finf[i],
            };
        }
        (job.rows[k], incoming) = advance(t, i, incoming, 0., w)?;
    }
    for k in 0..job.ids.len() {
        let i = job.ids[k];
        if t.active[i] == 0. {
            continue;
        }
        // Resolve the narrow cubic transition immediately below the cell bottom.
        let eps = if c.below[i] >= 0 && (t.h[c.cell[i]] - c.celbot[i]).abs() <= 2. * DEM5 {
            1e-9
        } else {
            TANGENT_EPS
        };
        let mut input = job.rows[k].incoming;
        let mut minus = input;
        for l in k..job.ids.len() {
            let j = job.ids[l];
            let (dp, rest) = scratch.split_at_mut(c.stride);
            let (th, rest) = rest.split_at_mut(c.stride);
            let (fl, sp) = rest.split_at_mut(c.stride);
            let shift = if k == l { eps } else { 0. };
            let (row, next) = advance(t, j, input, shift, Waves { dp, th, fl, sp })?;
            let slope = if eps < TANGENT_EPS {
                let (dp, rest) = scratch.split_at_mut(c.stride);
                let (th, rest) = rest.split_at_mut(c.stride);
                let (fl, sp) = rest.split_at_mut(c.stride);
                let (back, routed) = advance(t, j, minus, -shift, Waves { dp, th, fl, sp })?;
                minus = routed;
                (row.outflow - back.outflow) / (2. * eps)
            } else {
                (row.outflow - job.rows[l].outflow) / eps
            };
            if k == l {
                job.rows[l].slope = slope
            } else if slope != 0. {
                job.cross.push((c.cell[j], c.cell[i], slope))
            }
            if c.below[j] < 0 {
                break;
            }
            let base = job.rows[l + 1].incoming;
            if next.water == base.water
                && next.pet == base.pet
                && (eps == TANGENT_EPS || (minus.water == base.water && minus.pet == base.pet))
            {
                break;
            }
            input = next;
        }
    }
    Ok(())
}

pub(crate) fn evaluate_on_pool(
    pool: &crate::ThreadPool,
    u: &UzfInput,
    forcing: &UzfForcing,
    h: &[f64],
    active: &[f64],
) -> Result<UzfOutput> {
    if active.len() <= 256 {
        return evaluate_uzf(&u.config, forcing, &u.state, h, active);
    }
    pool.install(|| evaluate_uzf(&u.config, forcing, &u.state, h, active))
}

pub fn evaluate_uzf(
    cfg: &UzfConfig,
    forcing: &UzfForcing,
    state: &UzfState,
    h: &[f64],
    active: &[f64],
) -> Result<UzfOutput> {
    let trial = Trial {
        cfg,
        forcing,
        state,
        h,
        active,
    };
    let (ids, offsets) = chain_order(cfg)?;
    let n = ids.len();
    let stride = cfg.stride;
    let mut next = UzfState {
        dp: vec![0.; n * stride],
        th: vec![0.; n * stride],
        fl: vec![0.; n * stride],
        sp: vec![0.; n * stride],
        nwav: vec![0; n],
        watabold: vec![0.; n],
        wcold: vec![0.; n],
        landtop: vec![0.; n],
        petmax: vec![0.; n],
    };
    let mut slots = Vec::with_capacity(n);
    for (((dp, th), fl), sp) in next
        .dp
        .chunks_exact_mut(stride)
        .zip(next.th.chunks_exact_mut(stride))
        .zip(next.fl.chunks_exact_mut(stride))
        .zip(next.sp.chunks_exact_mut(stride))
    {
        slots.push(Some(Waves { dp, th, fl, sp }));
    }
    let mut rows = vec![Row::default(); n];
    let mut tail = rows.as_mut_slice();
    let mut jobs = Vec::new();
    let mut start = 0;
    for &end in &offsets[1..] {
        if end - start < 256 && end < n {
            continue;
        }
        let mut waves = Vec::with_capacity(end - start);
        for &i in &ids[start..end] {
            waves.push(slots[i].take().unwrap())
        }
        let (chunk, rest) = tail.split_at_mut(end - start);
        tail = rest;
        jobs.push(Job {
            trial,
            ids: &ids[start..end],
            rows: chunk,
            waves,
            cross: Vec::new(),
        });
        start = end;
    }
    if jobs.len() > 1 {
        jobs.par_iter_mut().try_for_each(solve_chains)?;
    } else if let Some(job) = jobs.first_mut() {
        solve_chains(job)?
    }
    let mut cross_tangent = Vec::new();
    for job in jobs {
        cross_tangent.extend(job.cross)
    }
    let mut out = UzfOutput {
        outflow_gw: vec![0.; n],
        local_slope: vec![0.; n],
        cross_tangent,
        recharge: vec![0.; n],
        gwet: vec![0.; n],
        gwd: vec![0.; n],
        uzet: vec![0.; n],
        qsto: vec![0.; n],
        storage_volume: vec![0.; n],
        applied: vec![0.; n],
        infiltration: vec![0.; n],
        rejected: vec![0.; n],
        percolation: vec![0.; n],
        next,
    };
    for (&i, r) in ids.iter().zip(rows) {
        out.outflow_gw[i] = r.outflow;
        out.local_slope[i] = r.slope;
        out.next.watabold[i] = r.watab;
        out.next.wcold[i] = r.wc;
        out.next.nwav[i] = r.nwav;
        out.next.landtop[i] = r.incoming.landtop;
        out.next.petmax[i] = r.incoming.petmax;
        if cfg.landflag[i] == 1 && active[i] != 0. {
            out.applied[i] = forcing.finf[i] * cfg.area[i]
        }
        out.recharge[i] = r.recharge;
        out.gwet[i] = r.gwet;
        out.gwd[i] = r.gwd;
        out.uzet[i] = r.uzet;
        out.qsto[i] = r.qsto;
        out.storage_volume[i] = r.storage_volume;
        out.infiltration[i] = r.infiltration;
        out.rejected[i] = r.rejected;
        out.percolation[i] = r.percolation;
    }
    Ok(out)
}
