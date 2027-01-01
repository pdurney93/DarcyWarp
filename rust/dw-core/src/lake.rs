// SPDX-License-Identifier: AGPL-3.0-only
//! MODFLOW 6.6.2 LAK6 stage balance, outlets and groundwater exchange port of
//! DARCY_WARP_PACKAGE.physics.lak6 (_LakSolver and gwf-lak.f90 lak_solve).

use crate::smoothing::{quadratic_saturation, DPREC};
use crate::{flow::Field, Result};

const DSAME: f64 = 100.0 * DPREC;
const DEM6: f64 = 1.0e-6;
const DEP20: f64 = 1.0e20;
const DGRAVITY: f64 = 9.80665;
const DCD: f64 = 0.61;

#[derive(Clone)]
pub struct LakConfig {
    pub nlakes: usize,
    pub noutlets: usize,
    pub conn_lake: Vec<usize>,
    pub conn_cell: Vec<usize>,
    pub conn_offsets: Vec<usize>,
    pub ictype: Vec<i32>,
    pub telev: Field,
    pub belev: Field,
    pub warea0: Field,
    pub sarea0: Field,
    pub satcond: Field,
    pub icelltype: Vec<i32>,
    pub lakebot: Field,
    pub laketop: Field,
    pub sareamax: Field,
    pub tab_offsets: Vec<usize>,
    pub tabstage: Field,
    pub tabvolume: Field,
    pub tabsarea: Field,
    pub tabwarea: Field,
    pub lakein: Vec<usize>,
    pub lakeout: Vec<i64>,
    pub iouttype: Vec<i32>,
    pub convlength: f64,
    pub convtime: f64,
    pub outdmax: f64,
    pub igwhcopt: i32,
    pub inewton: i32,
    pub maxlakit: usize,
    pub dmaxchg: f64,
    pub delh: f64,
    pub layer_stride: usize,
    pub ncells: usize,
}

#[derive(Clone)]
pub struct LakForcing {
    pub iboundpak: Vec<i32>,
    pub stage_spec: Field,
    pub rainfall: Field,
    pub evaporation: Field,
    pub runoff: Field,
    pub inflow: Field,
    pub withdrawal: Field,
    pub outrate: Field,
    pub outinvert: Field,
    pub outwidth: Field,
    pub outrough: Field,
    pub outslope: Field,
    pub gwfiss: i32,
    pub dt: f64,
}

#[derive(Clone)]
pub struct LakInput {
    pub config: LakConfig,
    pub forcing: LakForcing,
    pub stage: Field,
}

#[derive(Clone)]
pub struct LakOutput {
    pub stage: Field,
    pub conn_cell: Vec<usize>,
    pub simoutrate: Field,
    pub conn_flow: Field,
    pub outflow_gw: Field,
    pub tangent_diag: Field,
    pub stage_action: StageAction,
    pub precip: Field,
    pub evap: Field,
    pub withr: Field,
    pub qsto: Field,
    pub ext_outlet: Field,
    pub chterm: Field,
    pub residual: Field,
    pub volume: Field,
}

pub fn validate_lak_inputs(inputs: &[LakInput], ncells: usize) -> Result<()> {
    for inp in inputs {
        let c = &inp.config;
        let f = &inp.forcing;
        let nconn = c.conn_lake.len();
        ensure!(
            c.icelltype.len() == c.ncells
                && c.ncells == ncells
                && c.conn_cell.len() == nconn
                && c.ictype.len() == nconn
                && c.telev.len() == nconn
                && c.belev.len() == nconn
                && c.warea0.len() == nconn
                && c.sarea0.len() == nconn
                && c.satcond.len() == nconn
                && c.conn_offsets.len() == c.nlakes + 1
                && c.tab_offsets.len() == c.nlakes + 1
                && c.lakebot.len() == c.nlakes
                && c.laketop.len() == c.nlakes
                && c.sareamax.len() == c.nlakes
                && c.lakein.len() == c.noutlets
                && c.lakeout.len() == c.noutlets
                && c.iouttype.len() == c.noutlets
                && c.maxlakit > 0
                && c.delh > 0.0
                && c.dmaxchg > 0.0
                && inp.stage.len() == c.nlakes
                && f.iboundpak.len() == c.nlakes
                && f.dt > 0.0
                && f.dt.is_finite(),
            "invalid LAK configuration"
        );
        for v in [
            &f.stage_spec,
            &f.rainfall,
            &f.evaporation,
            &f.runoff,
            &f.inflow,
            &f.withdrawal,
        ] {
            ensure!(v.len() == c.nlakes, "LAK forcing lake length mismatch");
        }
        for v in [
            &f.outrate,
            &f.outinvert,
            &f.outwidth,
            &f.outrough,
            &f.outslope,
        ] {
            ensure!(v.len() == c.noutlets, "LAK forcing outlet length mismatch");
        }
        for j in 0..nconn {
            let lk = c.conn_lake[j];
            ensure!(
                lk < c.nlakes
                    && c.conn_cell[j] < ncells
                    && (0..=3).contains(&c.ictype[j])
                    && c.conn_offsets[lk] <= c.conn_offsets[lk + 1],
                "invalid LAK connection entry"
            );
            if c.ictype[j] == 2 || c.ictype[j] == 3 {
                ensure!(
                    c.tab_offsets[lk + 1] > c.tab_offsets[lk],
                    "LAK embedded connection requires a TAB6 table"
                );
            }
        }
        ensure!(
            c.conn_offsets[0] == 0 && c.conn_offsets[c.nlakes] == nconn,
            "invalid LAK connection offsets"
        );
        for k in 0..c.noutlets {
            ensure!(
                c.lakein[k] < c.nlakes
                    && c.lakeout[k] >= -1
                    && c.lakeout[k] < c.nlakes as i64
                    && (0..=2).contains(&c.iouttype[k]),
                "invalid LAK outlet entry"
            );
        }
    }
    Ok(())
}

fn is_close(a: f64, b: f64) -> bool {
    if a == b {
        return true;
    }
    (a - b).abs() <= DSAME * a.abs().max(b.abs())
}

fn lin_interp(x: &[f64], y: &[f64], z: f64) -> f64 {
    let n = x.len();
    if z <= x[0] {
        return y[0];
    }
    if z > x[n - 1] {
        let dx = x[n - 1] - x[n - 2];
        let dydx = if dx.abs() > 0.0 {
            (y[n - 1] - y[n - 2]) / dx
        } else {
            0.0
        };
        return y[n - 1] + dydx * (z - x[n - 1]);
    }
    for i in 1..n {
        if x[i - 1] <= z && z <= x[i] {
            let dx = x[i] - x[i - 1];
            let dydx = if dx.abs() > 0.0 {
                (y[i] - y[i - 1]) / dx
            } else {
                0.0
            };
            return y[i - 1] + dydx * (z - x[i - 1]);
        }
    }
    y[n - 1]
}

struct LakSolver<'a> {
    c: &'a LakConfig,
    f: &'a LakForcing,
    h: &'a [f64],
    ibound: &'a [i32],
    outgoing: Vec<Vec<usize>>,
    incoming: Vec<Vec<usize>>,
    cell_eff: Vec<usize>,
    xoldpak: Vec<f64>,
    xnewpak: Vec<f64>,
    simoutrate: Field,
    hcof: Field,
    rhs: Field,
    seep: Field,
    precip: Field,
    evap: Field,
    withr: Field,
}

struct EstExchange {
    flow: f64,
    source: f64,
    idry: i32,
    gwfhcof: f64,
    gwfrhs: f64,
}

impl<'a> LakSolver<'a> {
    fn new(
        c: &'a LakConfig,
        f: &'a LakForcing,
        stage: &[f64],
        h: &'a [f64],
        ibound: &'a [i32],
    ) -> Self {
        let mut cell_eff = Vec::with_capacity(c.conn_lake.len());
        for (j, &c0) in c.conn_cell.iter().enumerate() {
            let mut cell = c0;
            if c.ictype[j] == 0 && c.layer_stride > 0 && ibound[c0] == 0 {
                loop {
                    let m = cell + c.layer_stride;
                    if m >= c.ncells {
                        break;
                    }
                    cell = m;
                    if ibound[cell] != 0 {
                        break;
                    }
                }
            }
            cell_eff.push(cell);
        }
        let nl = c.nlakes;
        let mut xnewpak = stage.to_vec();
        for n in 0..nl {
            if xnewpak[n] < c.lakebot[n] {
                xnewpak[n] = c.lakebot[n];
            }
            if f.iboundpak[n] < 0 {
                xnewpak[n] = f.stage_spec[n];
            }
        }
        let mut outgoing = vec![Vec::new(); nl];
        let mut incoming = vec![Vec::new(); nl];
        for k in 0..c.noutlets {
            outgoing[c.lakein[k]].push(k);
            if c.lakeout[k] >= 0 {
                incoming[c.lakeout[k] as usize].push(k);
            }
        }
        Self {
            c,
            f,
            h,
            ibound,
            outgoing,
            incoming,
            cell_eff,
            xoldpak: stage.to_vec(),
            xnewpak,
            simoutrate: vec![0.0; c.noutlets],
            hcof: vec![0.0; c.conn_lake.len()],
            rhs: vec![0.0; c.conn_lake.len()],
            seep: vec![0.0; nl],
            precip: vec![0.0; nl],
            evap: vec![0.0; nl],
            withr: vec![0.0; nl],
        }
    }

    fn cond_head(&self, j: usize, stage: f64, head: f64) -> f64 {
        let topl = self.c.telev[j];
        let ss = stage.min(topl);
        let hh = head.min(topl);
        if self.c.igwhcopt > 0 {
            hh
        } else if self.c.inewton > 0 {
            ss.max(hh)
        } else {
            0.5 * (ss + hh)
        }
    }

    fn conn_warea(&self, j: usize, stage: f64, head: f64) -> f64 {
        let topl = self.c.telev[j];
        let botl = self.c.belev[j];
        let vv = self.cond_head(j, stage, head);
        let tp = self.c.ictype[j];
        if tp == 2 || tp == 3 {
            let v = vv.min(topl);
            let n = self.c.conn_lake[j];
            let i0 = self.c.tab_offsets[n];
            let i1 = self.c.tab_offsets[n + 1];
            let ts = &self.c.tabstage[i0..i1];
            let tw = &self.c.tabwarea[i0..i1];
            if v <= ts[0] {
                return tw[0];
            }
            if v >= ts[ts.len() - 1] {
                return tw[tw.len() - 1];
            }
            return lin_interp(ts, tw, v);
        }
        let cell = self.cell_eff[j];
        let sat = if self.c.icelltype[cell] == 0 {
            1.0
        } else {
            quadratic_saturation(topl, botl, vv)
        };
        sat * self.c.warea0[j]
    }

    fn sarea(&self, n: usize, stage: f64) -> f64 {
        let i0 = self.c.tab_offsets[n];
        let i1 = self.c.tab_offsets[n + 1];
        if i1 > i0 {
            let ts = &self.c.tabstage[i0..i1];
            let ta = &self.c.tabsarea[i0..i1];
            if stage <= ts[0] {
                return ta[0];
            }
            if stage >= ts[ts.len() - 1] {
                return ta[ta.len() - 1];
            }
            return lin_interp(ts, ta, stage);
        }
        let mut s = 0.0;
        for j in self.c.conn_offsets[n]..self.c.conn_offsets[n + 1] {
            let sat = quadratic_saturation(self.c.telev[j], self.c.belev[j], stage);
            s += sat * self.c.sarea0[j];
        }
        s
    }

    fn vol(&self, n: usize, stage: f64) -> f64 {
        let i0 = self.c.tab_offsets[n];
        let i1 = self.c.tab_offsets[n + 1];
        if i1 > i0 {
            let ts = &self.c.tabstage[i0..i1];
            let tv = &self.c.tabvolume[i0..i1];
            if stage <= ts[0] {
                return tv[0];
            }
            if stage >= ts[ts.len() - 1] {
                return tv[tv.len() - 1] + (stage - ts[ts.len() - 1]) * self.c.tabsarea[i1 - 1];
            }
            return lin_interp(ts, tv, stage);
        }
        let mut volume = 0.0;
        for j in self.c.conn_offsets[n]..self.c.conn_offsets[n + 1] {
            let topl = self.c.telev[j];
            let botl = self.c.belev[j];
            let sat = quadratic_saturation(topl, botl, stage);
            let sa = sat * self.c.sarea0[j];
            let v = if stage < botl {
                0.0
            } else if stage < topl {
                sa * (stage - botl)
            } else {
                sa * (topl - botl) + sa * (stage - topl)
            };
            volume += v;
        }
        volume
    }

    fn vol2stage(&self, n: usize, target_vol: f64) -> f64 {
        let s0 = self.c.lakebot[n];
        let v0 = self.vol(n, s0);
        let s1 = self.c.laketop[n];
        let v1 = self.vol(n, s1);
        if target_vol <= v0 {
            return s0;
        }
        if target_vol >= v1 {
            let sa = self.sarea(n, s1);
            return if sa != 0.0 {
                s1 + (target_vol - v1) / sa
            } else {
                s1
            };
        }
        let en0 = s0;
        let en1 = s1;
        let mut s0 = s0;
        let mut s1 = s1;
        let mut sm = 0.0;
        let mut f0 = target_vol - v0;
        let mut f1 = target_vol - v1;
        let mut ibs = 0i32;
        let mut ds = 0.0;
        let mut ds0 = 0.0;
        for i in 1..=150 {
            let denom = f1 - f0;
            if denom != 0.0 {
                ds = f1 * (s1 - s0) / denom;
            } else {
                ibs = 13;
            }
            if i == 1 {
                ds0 = ds;
            }
            if sm < en0 || sm > en1 {
                ibs = 13;
            }
            if ds * ds0 < DPREC || ds.abs() > ds0.abs() {
                ibs += 1;
            }
            if ibs > 12 {
                ds = 0.5 * (s1 - s0);
                ibs = 0;
            }
            sm = s1 - ds;
            if ds.abs() < DEM6 {
                break;
            }
            let vm = self.vol(n, sm);
            let fm = target_vol - vm;
            s0 = s1;
            f0 = f1;
            s1 = sm;
            f1 = fm;
            ds0 = ds;
        }
        sm
    }

    fn conn_conductance(&self, j: usize, stage: f64, head: f64) -> f64 {
        let topl = self.c.telev[j];
        let botl = self.c.belev[j];
        let vv = self.cond_head(j, stage, head);
        let mut sat = quadratic_saturation(topl, botl, vv);
        let tp = self.c.ictype[j];
        let cell = self.cell_eff[j];
        if tp == 0 {
            if (topl - botl).abs() < DPREC {
                sat = 1.0;
            }
        } else if tp == 1 {
            if self.c.icelltype[cell] == 0 {
                sat = 1.0;
            }
        } else {
            let wa = if self.c.icelltype[cell] == 0 {
                self.conn_warea(j, topl, topl)
            } else {
                self.conn_warea(j, stage, head)
            };
            sat = wa;
        }
        sat * self.c.satcond[j]
    }

    fn conn_exchange(&self, j: usize, stage: f64, head: f64) -> (f64, f64, f64) {
        let cond = self.conn_conductance(j, stage, head);
        let botl = self.c.belev[j];
        let ss = if stage >= botl { stage } else { botl };
        let hh = if head >= botl { head } else { botl };
        let flow = cond * (hh - ss);
        if head >= botl {
            (flow, -cond, -cond * ss)
        } else {
            (flow, 0.0, flow)
        }
    }

    fn estimate_exchange(
        &self,
        iflag: i32,
        j: usize,
        stage: f64,
        head: f64,
        mut source: f64,
    ) -> EstExchange {
        let (mut flow, gwfhcof, gwfrhs) = self.conn_exchange(j, stage, head);
        let mut idry = 0;
        if iflag == 1 {
            if flow > 0.0 {
                source += flow;
            }
        } else if -flow > source {
            flow = -source;
            source = 0.0;
            idry = 1;
        } else if flow < 0.0 {
            source += flow;
        }
        EstExchange {
            flow,
            source,
            idry,
            gwfhcof,
            gwfrhs,
        }
    }

    fn rainfall(&self, n: usize, stage: f64) -> f64 {
        let first_j = self.c.conn_offsets[n];
        let embedded = first_j < self.c.ictype.len()
            && (self.c.ictype[first_j] == 2 || self.c.ictype[first_j] == 3);
        let sa = if embedded {
            self.c.sareamax[n]
        } else {
            self.sarea(n, stage)
        };
        self.f.rainfall[n] * sa
    }

    fn withdrawal(&self, n: usize, avail: f64) -> (f64, f64) {
        let mut wr = self.f.withdrawal[n];
        if wr > avail {
            wr = -avail;
        } else if wr > 0.0 {
            wr = -wr;
        }
        (wr, avail + wr)
    }

    fn evaporation(&self, n: usize, stage: f64, avail: f64) -> (f64, f64) {
        let mut ev = self.sarea(n, stage) * self.f.evaporation[n];
        if ev > avail {
            ev = if is_close(avail, DPREC) { 0.0 } else { -avail };
        } else {
            ev = -ev;
        }
        (ev, avail + ev)
    }

    fn outlet_inflow(&self, n: usize) -> f64 {
        let mut outinf = 0.0;
        for &k in &self.incoming[n] {
            outinf -= self.simoutrate[k];
        }
        outinf
    }

    fn outlet_outflow(&mut self, n: usize, stage: f64, mut avail: f64) -> (f64, f64) {
        let mut outoutf = 0.0;
        for &k in &self.outgoing[n] {
            let dst = self.c.lakeout[k];
            if dst >= 0 && self.f.iboundpak[dst as usize] == 0 {
                self.simoutrate[k] = 0.;
                continue;
            }
            let mut rate = 0.0;
            let mut d = stage - self.f.outinvert[k];
            if self.c.outdmax > 0.0 && d > self.c.outdmax {
                d = self.c.outdmax;
            }
            let g = DGRAVITY * self.c.convlength * self.c.convtime * self.c.convtime;
            match self.c.iouttype[k] {
                0 => {
                    rate = self.f.outrate[k];
                    if -rate > avail {
                        rate = -avail;
                    }
                }
                1 => {
                    if d > 0.0 {
                        let c = self.c.convlength.powf(1.0 / 3.0) * self.c.convtime;
                        let gsm = if self.f.outrough[k] > 0.0 {
                            1.0 / self.f.outrough[k]
                        } else {
                            0.0
                        };
                        rate = -c
                            * gsm
                            * self.f.outwidth[k]
                            * d.powf(5.0 / 3.0)
                            * self.f.outslope[k].sqrt();
                    }
                }
                _ => {
                    if d > 0.0 {
                        rate = -(2.0 / 3.0) * DCD * self.f.outwidth[k] * d * (2.0 * g * d).sqrt();
                    }
                }
            }
            self.simoutrate[k] = rate;
            avail += rate;
            outoutf += rate;
        }
        (outoutf, avail)
    }

    fn available(&self, n: usize, hlak: f64, hp: f64) -> (f64, f64, f64, f64) {
        let mut avail = 0.0;
        for j in self.c.conn_offsets[n]..self.c.conn_offsets[n + 1] {
            let cell = self.cell_eff[j];
            if self.ibound[cell] == 0 {
                continue;
            }
            let head = self.h[cell] + hp;
            let est = self.estimate_exchange(1, j, hlak, head, avail);
            avail = est.source;
        }
        let ra = self.rainfall(n, hlak);
        avail += ra;
        let ro = self.f.runoff[n];
        avail += ro;
        let qinf = self.f.inflow[n];
        avail += qinf;
        let v0 = self.vol(n, self.xoldpak[n]);
        avail += v0 / self.f.dt;
        (avail, ra, ro, qinf)
    }

    fn residual(&mut self, n: usize, hlak: f64) -> f64 {
        let (mut avail, ra, ro, qinf) = self.available(n, hlak, 0.0);
        let mut seep = 0.0;
        for j in self.c.conn_offsets[n]..self.c.conn_offsets[n + 1] {
            let cell = self.cell_eff[j];
            if self.ibound[cell] == 0 {
                continue;
            }
            let head = self.h[cell];
            let est = self.estimate_exchange(2, j, hlak, head, avail);
            avail = est.source;
            seep += est.flow;
        }
        let (wr, avail1) = self.withdrawal(n, avail);
        avail = avail1;
        let (ev, avail2) = self.evaporation(n, hlak, avail);
        avail = avail2;
        let (sout, _) = self.outlet_outflow(n, hlak, avail);
        let sin = self.outlet_inflow(n);
        let mut resid = ra + ev + wr + ro + qinf + sin + sout + seep;
        if self.f.gwfiss != 1 {
            let v0 = self.vol(n, self.xoldpak[n]);
            let v1 = self.vol(n, hlak);
            resid += (v0 - v1) / self.f.dt;
        }
        resid
    }

    fn bisection(&mut self, n: usize, hlak: f64, mut ts: f64) -> f64 {
        let mut en1 = self.c.lakebot[n];
        let mut en2 = self.c.laketop[n];
        self.residual(n, ts);
        if hlak > en1 && hlak < en2 {
            en2 = hlak;
        }
        let mut ts0 = hlak;
        for _ in 0..self.c.maxlakit {
            ts = 0.5 * (en1 + en2);
            let residual_val = self.residual(n, ts);
            if residual_val.abs() == 0.0 || (ts0 - ts).abs() < self.c.dmaxchg {
                break;
            }
            let ra1 = self.residual(n, en1);
            if ra1.signum() == residual_val.signum() {
                en1 = ts;
            } else {
                en2 = ts;
            }
            ts0 = ts;
        }
        hlak - ts
    }

    fn solve(&mut self) -> Result<()> {
        let nl = self.c.nlakes;
        let nout = self.c.noutlets;
        let delt = self.f.dt;
        let gwfiss = self.f.gwfiss;
        for n in 0..nl {
            if self.xnewpak[n] < self.c.lakebot[n] {
                self.xnewpak[n] = self.c.lakebot[n];
            }
            if gwfiss != 0 {
                self.xoldpak[n] = self.xnewpak[n];
            }
        }
        let mut ncncvr = vec![0i32; nl];
        let mut iseepc = vec![0i32; nl];
        let mut idhc = vec![0i32; nl];
        let mut dh0 = vec![0.0; nl];
        let mut seep0 = vec![0.0; nl];
        let en1 = self.c.lakebot.clone();
        let en2 = self.c.laketop.clone();
        for n in 0..nl {
            self.residual(n, en1[n]);
            self.residual(n, en2[n]);
        }
        self.simoutrate = vec![0.0; nout];

        let mut surfin = vec![0.0; nl];
        for n in 0..nl {
            surfin[n] = self.outlet_inflow(n);
        }
        let mut flwin = vec![0.0; nl];
        for n in 0..nl {
            let v0 = self.vol(n, self.xoldpak[n]);
            let v1 = self.vol(n, self.xnewpak[n]);
            flwin[n] = surfin[n] + self.f.runoff[n] + self.f.inflow[n] + v0.max(v1) / delt;
        }
        for n in 0..nl {
            flwin[n] += self.outlet_inflow(n);
        }

        let maxiter = self.c.maxlakit;
        for it in 1..=maxiter {
            let ncnv = if ncncvr.iter().all(|&v| v != 0) {
                0i32
            } else {
                1i32
            };
            // Only publish a sweep evaluated at the common converged stages.
            ncncvr.fill(0);
            let iicnvg = i32::from(ncnv == 0);
            for n in 0..nl {
                self.evap[n] = 0.0;
                self.precip[n] = 0.0;
                self.seep[n] = 0.0;
                self.withr[n] = 0.0;
            }
            let mut flwiter = if gwfiss != 0 {
                vec![DEP20; nl]
            } else {
                flwin.clone()
            };
            let mut flwiter1 = if gwfiss != 0 {
                vec![DEP20; nl]
            } else {
                flwin.clone()
            };
            self.hcof = vec![0.0; self.c.conn_lake.len()];
            self.rhs = vec![0.0; self.c.conn_lake.len()];
            let mut seep1 = vec![0.0; nl];

            for i_flag in [1i32, 2] {
                for n in 0..nl {
                    if self.f.iboundpak[n] == 0 {
                        continue;
                    }
                    if gwfiss != 0 {
                        self.xoldpak[n] = self.xnewpak[n];
                    }
                    let hlak = self.xnewpak[n];
                    for j in self.c.conn_offsets[n]..self.c.conn_offsets[n + 1] {
                        if ncncvr[n] == 2 {
                            continue;
                        }
                        let cell = self.cell_eff[j];
                        if self.ibound[cell] > 0 {
                            let e1 =
                                self.estimate_exchange(i_flag, j, hlak, self.h[cell], flwiter[n]);
                            flwiter[n] = e1.source;
                            let e2 = self.estimate_exchange(
                                i_flag,
                                j,
                                hlak + self.c.delh,
                                self.h[cell],
                                flwiter1[n],
                            );
                            flwiter1[n] = e2.source;
                            if ncnv == 0 && i_flag == 2 {
                                if j + 1 == self.c.conn_lake.len() {
                                    ncncvr[n] = 2;
                                }
                                if e1.idry == 1 {
                                    self.hcof[j] = 0.0;
                                    self.rhs[j] = e1.flow;
                                } else {
                                    self.hcof[j] = e1.gwfhcof;
                                    self.rhs[j] = e1.gwfrhs;
                                }
                            }
                            if i_flag == 2 {
                                self.seep[n] += e1.flow;
                                seep1[n] += e2.flow;
                            }
                        }
                    }
                }
            }

            for n in 0..nl {
                if self.f.iboundpak[n] == 0 {
                    ncncvr[n] = 1;
                    continue;
                }
                let mut ibflg = 0i32;
                let mut hlak = self.xnewpak[n];
                let ra = self.rainfall(n, hlak);
                self.precip[n] = ra;
                flwiter[n] += ra;
                let ra1 = self.rainfall(n, hlak + self.c.delh);
                flwiter1[n] += ra1;
                let (wr, fw) = self.withdrawal(n, flwiter[n]);
                flwiter[n] = fw;
                self.withr[n] = wr;
                let (wr1, fw1) = self.withdrawal(n, flwiter1[n]);
                flwiter1[n] = fw1;
                let (ev, fw2) = self.evaporation(n, hlak, flwiter[n]);
                flwiter[n] = fw2;
                self.evap[n] = ev;
                let (ev1, fw3) = self.evaporation(n, hlak + self.c.delh, flwiter1[n]);
                flwiter1[n] = fw3;
                let (surfout1, fw4) = self.outlet_outflow(n, hlak + self.c.delh, flwiter1[n]);
                flwiter1[n] = fw4;
                let (surfout, fw5) = self.outlet_outflow(n, hlak, flwiter[n]);
                flwiter[n] = fw5;
                surfin[n] = self.outlet_inflow(n);

                if ncnv == 1 {
                    let mut dh;
                    if self.f.iboundpak[n] > 0 {
                        let v0 = self.vol(n, self.xoldpak[n]);
                        let mut resid = self.precip[n]
                            + self.evap[n]
                            + self.withr[n]
                            + self.f.runoff[n]
                            + self.f.inflow[n]
                            + surfin[n]
                            + surfout
                            + self.seep[n];
                        let mut resid1 = ra1
                            + ev1
                            + wr1
                            + self.f.runoff[n]
                            + self.f.inflow[n]
                            + surfin[n]
                            + surfout1
                            + seep1[n];
                        if gwfiss != 1 {
                            resid += (v0 - self.vol(n, hlak)) / delt;
                            resid1 += (v0 - self.vol(n, hlak + self.c.delh)) / delt;
                        }
                        if (resid1 - resid).abs() > 0.0 {
                            let derv = (resid1 - resid) / self.c.delh;
                            dh = if derv.abs() > DPREC {
                                resid / derv
                            } else {
                                0.0
                            };
                        } else {
                            if resid < 0.0 {
                                resid = 0.0;
                            }
                            dh = hlak - self.vol2stage(n, resid);
                        }
                        let ts = hlak - dh;
                        if it == 1 {
                            dh0[n] = dh;
                        }
                        let adh = dh.abs();
                        let adh0 = dh0[n].abs();
                        if (ts >= en2[n] || ts < en1[n])
                            && (adh > adh0 || (ts - self.c.lakebot[n]) < DPREC)
                        {
                            dh = self.bisection(n, hlak, ts);
                            ibflg = 1;
                        }
                        if it == 1 {
                            seep0[n] = self.seep[n];
                        }
                        if self.seep[n] * seep0[n] < DPREC {
                            iseepc[n] += 1;
                        } else {
                            iseepc[n] = 0;
                        }
                        if dh * dh0[n] < DPREC || dh.abs() > adh0 {
                            idhc[n] += 1;
                        }
                        if ibflg == 1 && (iseepc[n] > 7 || idhc[n] > 12) {
                            dh = self.bisection(n, hlak, ts);
                        }
                    } else {
                        dh = 0.0;
                    }

                    hlak -= dh;
                    if hlak < self.c.lakebot[n] {
                        hlak = self.c.lakebot[n];
                    }
                    let area = self.sarea(n, hlak);
                    let qtolfact = if area > 0.0 { delt / area } else { 0.0 };
                    let resid = self.residual(n, hlak);
                    // Keep stage iteration noise below the groundwater row tolerance.
                    let polish = self
                        .c
                        .dmaxchg
                        .min(1e-13_f64.max(8. * f64::EPSILON * hlak.abs()));
                    if self.f.iboundpak[n] < 0
                        || (dh.abs() < self.c.delh
                            && resid.abs() * qtolfact < self.c.dmaxchg
                            && (dh.abs() <= polish || resid.abs() * qtolfact <= polish))
                    {
                        ncncvr[n] = 1;
                    }
                    self.xnewpak[n] = hlak;
                    seep0[n] = self.seep[n];
                    dh0[n] = dh;
                }
            }

            if iicnvg == 1 {
                return Ok(());
            }
        }
        Err(format!("LAK failed to converge in {maxiter} iterations"))
    }

    fn exchange_and_budget(&self) -> Result<LakOutput> {
        let nl = self.c.nlakes;
        let nout = self.c.noutlets;
        let nconn = self.c.conn_lake.len();
        let mut outflow = vec![0.0; nconn];
        let mut conn_flow = vec![0.0; nconn];
        for j in 0..nconn {
            let cell = self.cell_eff[j];
            let n = self.c.conn_lake[j];
            if self.f.iboundpak[n] == 0 || self.ibound[cell] <= 0 {
                continue;
            }
            let out_j = self.rhs[j] - self.hcof[j] * self.h[cell];
            outflow[j] = out_j;
            conn_flow[j] = out_j;
        }

        let mut precip = vec![0.0; nl];
        let mut evap = vec![0.0; nl];
        let mut withr = vec![0.0; nl];
        let mut qsto = vec![0.0; nl];
        let mut ext_out = vec![0.0; nl];
        let mut chterm = vec![0.0; nl];
        let mut residual = vec![0.0; nl];
        let mut volume = vec![0.0; nl];
        let mut routed = vec![0.; nl];
        for k in 0..nout {
            let src = self.c.lakein[k];
            let dst = self.c.lakeout[k];
            let rate = self.simoutrate[k];
            routed[src] += rate;
            if dst < 0 {
                ext_out[src] += rate;
            } else {
                routed[dst as usize] -= rate;
            }
        }
        for n in 0..nl {
            let stage = self.xnewpak[n];
            volume[n] = self.vol(n, stage);
            ensure!(
                stage.is_finite() && volume[n].is_finite(),
                "nonfinite LAK state"
            );
            if self.f.iboundpak[n] == 0 {
                continue;
            }
            if self.f.iboundpak[n] > 0 && self.f.gwfiss != 1 {
                qsto[n] = (self.vol(n, self.xoldpak[n]) - volume[n]) / self.f.dt;
            }
            let range = self.c.conn_offsets[n]..self.c.conn_offsets[n + 1];
            let leak: f64 = outflow[range].iter().sum();
            let balance = self.precip[n]
                + self.evap[n]
                + self.f.runoff[n]
                + self.f.inflow[n]
                + self.withr[n]
                + qsto[n]
                + routed[n]
                + leak;
            ensure!(balance.is_finite(), "nonfinite LAK balance");
            if self.f.iboundpak[n] < 0 {
                chterm[n] = -balance;
            } else {
                let tolerance = self.sarea(n, stage) * self.c.dmaxchg / self.f.dt;
                ensure!(
                    balance.abs() <= tolerance,
                    format!(
                        "LAK {} unconverged residual {balance:e} exceeds {tolerance:e}",
                        n + 1
                    )
                );
            }
            precip[n] = self.precip[n];
            evap[n] = self.evap[n];
            withr[n] = self.withr[n];
            residual[n] = balance + chterm[n];
        }

        Ok(LakOutput {
            stage: self.xnewpak.clone(),
            conn_cell: self.cell_eff.clone(),
            simoutrate: self.simoutrate.clone(),
            conn_flow,
            outflow_gw: outflow,
            tangent_diag: vec![0.; nconn],
            stage_action: StageAction::default(),
            precip,
            evap,
            withr,
            qsto,
            ext_outlet: ext_out,
            chterm,
            residual,
            volume,
        })
    }
}

// Eliminate the lake unknowns, never the groundwater contacts. For a lake
// residual R and contact flow Q, ds = -R_s^-1 R_h dh. The fixed-stage
// Q_h is already on the packed diagonal. This action contributes Q_s ds.
#[derive(Clone, Default)]
pub struct StageAction {
    contacts: Vec<(usize, usize, f64, f64)>,
    inverse: Field,
    edges: Vec<Vec<(usize, f64)>>,
    order: Vec<usize>,
}
impl StageAction {
    pub fn apply(&self, slots: &[usize], x: &[f64], y: &mut [f64], transpose: bool) {
        let mut rhs = vec![0.; self.inverse.len()];
        for &(cell, lake, dh, ds) in &self.contacts {
            rhs[lake] += x[slots[cell]] * if transpose { ds } else { dh };
        }
        if transpose {
            for &i in self.order.iter().rev() {
                for &(j, weight) in &self.edges[i] {
                    rhs[i] += weight * rhs[j];
                }
                rhs[i] *= self.inverse[i];
            }
        } else {
            for &i in &self.order {
                rhs[i] *= self.inverse[i];
                for &(j, weight) in &self.edges[i] {
                    rhs[j] += weight * rhs[i];
                }
            }
        }
        for &(cell, lake, dh, ds) in &self.contacts {
            y[slots[cell]] += rhs[lake] * if transpose { dh } else { ds };
        }
    }
}

pub fn evaluate_lak(
    cfg: &LakConfig,
    forcing: &LakForcing,
    stage: &[f64],
    h: &[f64],
    ibound: &[i32],
) -> Result<LakOutput> {
    let mut solver = LakSolver::new(cfg, forcing, stage, h, ibound);
    solver.solve()?;
    let mut out = solver.exchange_and_budget()?;
    let a = &mut out.stage_action;
    let nl = cfg.nlakes;
    a.inverse.resize(nl, 0.);
    a.edges.resize_with(nl, Vec::new);
    let mut indegree = vec![0; nl];
    for n in 0..nl {
        if forcing.iboundpak[n] == 0 {
            continue;
        }
        let s = out.stage[n];
        let eps = 1e-6_f64;
        for j in cfg.conn_offsets[n]..cfg.conn_offsets[n + 1] {
            let cell = solver.cell_eff[j];
            if ibound[cell] <= 0 {
                continue;
            }
            let head = h[cell];
            let q = solver.conn_exchange(j, s, head).0;
            // A supply-limited contact stays fixed in this Newton plane.
            // The physical residual always re-evaluates the limiter.
            if (out.conn_flow[j] - q).abs() > 1e-10 * (1. + q.abs()) {
                continue;
            }
            let dh = (solver.conn_exchange(j, s, head + eps).0 - q) / eps;
            out.tangent_diag[j] = dh;
            if forcing.iboundpak[n] > 0 {
                let ds = (solver.conn_exchange(j, s + eps, head).0 - q) / eps;
                a.contacts.push((cell, n, dh, ds));
            }
        }
        if forcing.iboundpak[n] < 0 {
            continue;
        }
        let base = solver.residual(n, s);
        let high = solver.residual(n, s + eps);
        let slope = (high - base) / eps;
        if slope.abs() > DPREC {
            a.inverse[n] = -1. / slope;
        }
        for &k in &solver.outgoing[n] {
            let dst = cfg.lakeout[k];
            let weight = (out.simoutrate[k] - solver.simoutrate[k]) / eps;
            solver.simoutrate[k] = out.simoutrate[k];
            if dst >= 0 && forcing.iboundpak[dst as usize] > 0 && weight != 0. {
                a.edges[n].push((dst as usize, weight));
                indegree[dst as usize] += 1;
            }
        }
    }
    for i in 0..nl {
        if indegree[i] == 0 {
            a.order.push(i)
        }
    }
    let mut pos = 0;
    while pos < a.order.len() {
        for &(j, _) in &a.edges[a.order[pos]] {
            indegree[j] -= 1;
            if indegree[j] == 0 {
                a.order.push(j)
            }
        }
        pos += 1;
    }
    ensure!(
        pos == nl,
        "cyclic stage-dependent LAK outlets require a coupled stage solve"
    );
    Ok(out)
}
