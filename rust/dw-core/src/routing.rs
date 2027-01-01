// SPDX-License-Identifier: AGPL-3.0-only
//! Implicit reach balances. Derivatives are of the accepted root, independent
//! of how many bisections were needed to bracket it.
use crate::Result;
use std::array::from_fn;
use std::ops::{Add, Div, Mul, Neg, Sub};

// h, inflow, runoff, rain, bed K, n, old upstream, old downstream, local root
type Slope = [f64; 9];
#[derive(Clone, Copy, Default)]
struct D(f64, Slope);
fn c(v: f64) -> D {
    D(v, [0.; 9])
}
fn var(v: f64, i: usize) -> D {
    let mut a = c(v);
    a.1[i] = 1.;
    a
}
impl Add for D {
    type Output = D;
    fn add(self, b: D) -> D {
        D(self.0 + b.0, from_fn(|i| self.1[i] + b.1[i]))
    }
}
impl Sub for D {
    type Output = D;
    fn sub(self, b: D) -> D {
        D(self.0 - b.0, from_fn(|i| self.1[i] - b.1[i]))
    }
}
impl Neg for D {
    type Output = D;
    fn neg(self) -> D {
        c(0.) - self
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl Mul for D {
    type Output = D;
    fn mul(self, b: D) -> D {
        D(self.0 * b.0, from_fn(|i| self.1[i] * b.0 + self.0 * b.1[i]))
    }
}
#[allow(clippy::suspicious_arithmetic_impl)]
impl Div for D {
    type Output = D;
    fn div(self, b: D) -> D {
        let v = self.0 / b.0;
        D(v, from_fn(|i| (self.1[i] - v * b.1[i]) / b.0))
    }
}
impl D {
    fn pow(self, p: f64) -> D {
        if self.0 <= 0. {
            return c(0.);
        }
        let v = self.0.powf(p);
        D(v, self.1.map(|x| p * v / self.0 * x))
    }
    fn max(self, b: D) -> D {
        if self.0 > b.0 {
            self
        } else {
            b
        }
    }
}

#[derive(Default, Clone)]
pub struct Network {
    pub reaches: Vec<Reach>,
}
/// Reaches must be topologically ordered. Each upstream pair gives the
/// index of its parent and fraction of that parent's discharge.
#[derive(Clone)]
pub struct Reach {
    pub fixed_stage: Option<f64>,
    pub cell: Option<usize>,
    pub geometry: [f64; 7],
    pub parents: Vec<(usize, f64)>,
    pub forcing: [f64; 3],
    pub conversion: f64,
    pub old: [f64; 2],
    pub dt: f64,
    pub weight: f64,
    pub depth_tolerance: f64,
    pub section: Vec<[f64; 3]>,
}
#[derive(Default)]
pub struct Route {
    pub reaches: Vec<Endpoint>,
}
pub struct Endpoint {
    pub cell: Option<usize>,
    pub parents: Vec<(usize, f64)>,
    pub upstream: f64,
    pub depth: f64,
    pub gain: f64,
    pub out: f64,
    pub release: f64,
    pub courant: f64,
    pub dgain: Slope,
    pub dout: Slope,
    pub ddepth: Slope,
}
impl Network {
    pub fn validate(&self, status: &[i32]) -> Result<()> {
        let mut fractions = vec![0.; self.reaches.len()];
        for (j, r) in self.reaches.iter().enumerate() {
            if let Some(i) = r.cell {
                ensure!(status.get(i) == Some(&1), "invalid reach cell");
            }
            let [len, width, _, thick, k, slope, n] = r.geometry;
            ensure!(
                r.geometry
                    .iter()
                    .chain(&r.forcing)
                    .chain(&r.old)
                    .all(|x| x.is_finite())
                    && len > 0.
                    && width > 0.
                    && thick > 0.
                    && k >= 0.
                    && slope > 0.
                    && n > 0.
                    && r.conversion > 0.
                    && r.conversion.is_finite()
                    && r.depth_tolerance > 0.
                    && r.depth_tolerance.is_finite()
                    && r.old.iter().all(|&v| v >= 0.)
                    && r.dt.is_finite()
                    && r.fixed_stage.is_none_or(|s| s.is_finite() && r.dt == 0.)
                    && r.section
                        .iter()
                        .all(|p| p.iter().all(|x| x.is_finite()) && p[2] > 0.)
                    && r.section.windows(2).all(|p| p[1][0] >= p[0][0])
                    && r.forcing[0] >= 0.
                    && r.dt >= 0.
                    && (0.0..=1.).contains(&r.weight),
                "invalid stream data"
            );
            for &(i, w) in &r.parents {
                ensure!(i < j && w >= 0. && w.is_finite(), "invalid routing graph");
                fractions[i] += w;
            }
        }
        ensure!(
            fractions.iter().all(|&w| w == 0. || (w - 1.).abs() < 1e-10),
            "non-conservative reach split"
        );
        Ok(())
    }
    pub(crate) fn route_transfers(
        &self,
        h: &[f64],
        receipts: &[f64],
        sent: &[f64],
    ) -> Result<Route> {
        self.schedule(h, Some((receipts, sent)))
    }

    pub fn route(&self, h: &[f64]) -> Result<Route> {
        self.schedule(h, None)
    }

    fn schedule(&self, heads: &[f64], mover: Transfers) -> Result<Route> {
        let task = Channel {
            begin: 0,
            reaches: &self.reaches,
            heads,
            mover,
            first: None,
        };
        if self.reaches.len() < 256 || rayon::current_num_threads() == 1 {
            return task.serial();
        }
        task.parallel()
    }
}

type Transfers<'a> = Option<(&'a [f64], &'a [f64])>;

/// Keep dependent stretches on one core. At a fork, independent stretches
/// may run concurrently. Their outlets are gathered in original edge order.
struct Channel<'a> {
    begin: usize,
    reaches: &'a [Reach],
    heads: &'a [f64],
    mover: Transfers<'a>,
    first: Option<f64>,
}

impl Channel<'_> {
    fn inlet(&self, i: usize, parents: &[Endpoint], offset: usize) -> f64 {
        let reach = &self.reaches[i];
        let mut flow = reach.forcing[0];
        if let Some((received, sent)) = self.mover {
            flow += received[self.begin + i];
            for &(p, w) in &reach.parents {
                flow += w * (parents[p - offset].out - sent[p]).max(0.);
            }
        } else {
            for &(p, w) in &reach.parents {
                flow += w * parents[p - offset].out;
            }
        }
        flow
    }

    fn serial(self) -> Result<Route> {
        let mut reaches = Vec::with_capacity(self.reaches.len());
        for (i, r) in self.reaches.iter().enumerate() {
            let flow = match (i, self.first) {
                (0, Some(value)) => value,
                _ => self.inlet(i, &reaches, self.begin),
            };
            let head = match r.cell {
                Some(cell) => self.heads[cell],
                None => 0.,
            };
            reaches.push(r.solve(flow, head)?);
        }
        Ok(Route { reaches })
    }

    fn parallel(self) -> Result<Route> {
        use rayon::prelude::*;
        // Cut immediately before starts and junctions. The interior of
        // every stretch has precisely one edge from the preceding record.
        let mut cuts = vec![0];
        for i in 1..self.reaches.len() {
            let edges = &self.reaches[i].parents;
            if edges.len() != 1 || edges[0].0 != i - 1 {
                cuts.push(i);
            }
        }
        if cuts.len() == 1 {
            return self.serial();
        }
        cuts.push(self.reaches.len());
        let mut reaches: Vec<Endpoint> = Vec::with_capacity(self.reaches.len());
        let mut next = 0;
        while next + 1 < cuts.len() {
            let mut group = Vec::new();
            while next + 1 < cuts.len() {
                let i = cuts[next];
                let mut ready = true;
                for &(parent, _) in &self.reaches[i].parents {
                    if parent >= reaches.len() {
                        ready = false;
                        break;
                    }
                }
                if !ready {
                    break;
                }
                group.push(Channel {
                    begin: i,
                    reaches: &self.reaches[i..cuts[next + 1]],
                    heads: self.heads,
                    mover: self.mover,
                    first: Some(self.inlet(i, &reaches, 0)),
                });
                next += 1;
            }
            ensure!(!group.is_empty(), "unresolved reach dependency");
            if group.len() == 1 {
                reaches.extend(group.pop().unwrap().serial()?.reaches);
            } else {
                let chunks: Vec<Result<Route>> =
                    group.into_par_iter().map(Channel::serial).collect();
                for chunk in chunks {
                    reaches.extend(chunk?.reaches);
                }
            }
        }
        Ok(Route { reaches })
    }
}
fn smooth(d: D) -> D {
    if d.0 <= 0. {
        c(0.)
    } else if d.0 >= 1e-5 {
        c(1.)
    } else {
        let x = d * c(1e5);
        x * (c(2.) - x)
    }
}
impl Reach {
    // Flow, wetted perimeter and area.
    #[inline(always)]
    fn section_terms(&self, d: D, n: D) -> (D, D, D) {
        let [_, w, _, _, _, s, _] = self.geometry;
        let k = c(self.conversion * s.sqrt()) / n;
        if self.section.len() < 2 {
            return (k * c(w) * d.pow(5. / 3.) * smooth(d), c(w), c(w) * d);
        }
        self.tabulated(d, k)
    }
    fn tabulated(&self, d: D, k: D) -> (D, D, D) {
        let (mut q, mut per, mut area) = (c(0.), c(0.), c(0.));
        for (i, p) in self.section.windows(2).enumerate() {
            let [x, y, m] = p[0];
            let [xx, yy, _] = p[1];
            let (lo, hi) = (y.min(yy), y.max(yy));
            if d.0 <= lo {
                continue;
            }
            let sub = if d.0 >= hi { c(hi - lo) } else { d - c(lo) };
            let width = if hi > lo {
                sub * c((xx - x) / (hi - lo))
            } else {
                c(xx - x)
            };
            let a = width * ((d - c(hi)).max(c(0.)) + sub * c(0.5));
            let mut l = (width * width + sub * sub).pow(0.5);
            for (j, z, e) in [(i.wrapping_sub(1), x, y), (i + 2, xx, yy)] {
                if let Some(pt) = self.section.get(j) {
                    if pt[0] == z && pt[1] > e {
                        l = l + if d.0 < pt[1] { d - c(e) } else { c(pt[1] - e) };
                    }
                }
            }
            if l.0 > 0. {
                q = q + a * (a / l).pow(2. / 3.) / c(m);
            }
            area = area + a;
            per = per + l;
        }
        (q * k * smooth(d), per, area)
    }
    #[inline]
    fn depth(&self, q: D, n: D) -> D {
        if q.0 <= 0. {
            return c(0.);
        }
        if self.section.len() < 2 {
            return (q * n / c(self.conversion * self.geometry[1] * self.geometry[5].sqrt()))
                .pow(0.6);
        }
        let (mut l, mut h) = (0., 1.);
        for _ in 0..60 {
            if self.section_terms(c(h), n).0 .0 >= q.0 {
                break;
            }
            h *= 2.;
        }
        for _ in 0..62 {
            let m = (l + h) * 0.5;
            if self.section_terms(c(m), n).0 .0 > q.0 {
                h = m;
            } else {
                l = m;
            }
        }
        let f = self.section_terms(var(h, 8), c(n.0)).0;
        let df = self.section_terms(c(h), n).0;
        D(h, from_fn(|i| (q.1[i] - df.1[i]) / f.1[8]))
    }
    /// MF6 sfr_calc_steady bisects the depth bracket whenever bed loss
    /// consumes the entire supply. In that regime continuity alone does
    /// not determine a stage. Follow the exhausted branch with dual
    /// numbers so that reported depth and depth sensitivities agree.
    fn depleted_depth(&self, mid: D, total: D, bed: D, h: D, n: D, hydraulic: D) -> D {
        let top = c(self.geometry[2]);
        let conductance = bed * c(self.geometry[1]);
        let initial = self.depth(mid, n);
        let mut upper = if h.0 < top.0 {
            c(0.9) * initial
        } else {
            c(1.1) * initial + (h - top)
        };
        let limited = self.depth(mid - total * c(0.5), n);
        upper = upper.max(limited);
        let mut depth = upper * c(0.5);
        let mut lower = c(0.);
        loop {
            let loss = smooth(depth) * conductance * (top + depth - h);
            if loss.0 < total.0 {
                // The bracket re-entered the ordinary Manning branch.
                return hydraulic;
            }
            upper = depth;
            depth = c(0.5) * (lower + upper);
            let next_loss = smooth(depth) * conductance * (top + depth - h);
            if next_loss.0 < total.0 {
                return hydraulic;
            }
            let residual = depth.0 - limited.0;
            if residual <= 0. {
                lower = depth;
            } else {
                upper = depth;
            }
            if residual.abs().min(upper.0 - lower.0) < self.depth_tolerance {
                return depth;
            }
        }
    }
    fn solve(&self, up: f64, head: f64) -> Result<Endpoint> {
        let [len, _, top, thick, k, _, rough] = self.geometry;
        let u = var(up, 1);
        let rain = var(self.forcing[2], 3);
        let lateral = rain + var(self.forcing[1], 2).max(-u - rain);
        let total = u + lateral;
        let n = var(rough, 5);
        let h = var(head, 0).max(c(top - thick));
        let bed = if self.cell.is_some() {
            var(k, 4) * c(len / thick)
        } else {
            c(0.)
        };
        let exchange =
            |d: D| (smooth(d) * bed * self.section_terms(d, n).1 * (h - c(top) - d)).max(-total);
        // SIMPLE reaches specify the water surface. Conserve the incoming
        // supply through losing reaches, including the fully depleted branch.
        if let Some(stage) = self.fixed_stage {
            let mut d = c((stage - top).max(0.));
            let mut g = smooth(d) * bed * self.section_terms(d, n).1 * (h - (c(top) + d));
            if g.0 < -total.0 {
                g = -total;
                d = c(0.);
            }
            let out = total + g;
            ensure!(out.0 >= 0. && out.0.is_finite(), "invalid fixed-stage flow");
            return Ok(Endpoint {
                cell: self.cell,
                parents: self.parents.clone(),
                upstream: up,
                depth: d.0,
                out: out.0,
                gain: g.0,
                release: 0.,
                courant: 0.,
                dgain: g.1,
                dout: out.1,
                ddepth: d.1,
            });
        }
        let half = c(0.5);
        let qa = var(self.old[0], 6);
        let qb = var(self.old[1], 7);
        let du = self.depth(u, n);
        let area = |d: D| self.section_terms(d, n).2;
        let mut courant = 0.;
        let mut delta = c(0.);
        let mut old_area = c(0.);
        if self.dt > 0. {
            let guess = if qb.0 > 0. { qb } else { (u + qb) * half };
            let q = total + exchange((du + self.depth(guess, n)) * half);
            if q.0 > 0. {
                // Match the MF6 discrete branch test, including its finite
                // discharge increment. Hold this branch fixed for the VJP.
                let dq = 0.999 * self.depth_tolerance;
                let change = area(self.depth(q + c(dq), n)).0 - area(self.depth(q, n)).0;
                if change > 0. {
                    courant = dq / change * self.dt / len;
                }
            }
            delta = (area(du) - area(self.depth(qa, n))) * c(len / self.dt);
            if courant <= 1. {
                old_area = area(self.depth(qb, n));
            }
        }
        // The root is midpoint depth at steady state, downstream flow otherwise.
        let balance = |z: D| {
            if self.dt == 0. {
                let g = exchange(z);
                let q = self.section_terms(z, n).0;
                (q - u - (lateral + g) * half, z, total + g, g, c(0.))
            } else {
                let dd = self.depth(z, n);
                let depth = (du + dd) * half;
                let g = exchange(depth);
                let (flow, storage) = if courant > 1. {
                    (z - u, delta)
                } else {
                    (
                        (z - u) * c(self.weight) + (qb - qa) * c(1. - self.weight),
                        (delta + (area(dd) - old_area) * c(len / self.dt)) * half,
                    )
                };
                (flow + storage - lateral - g, depth, z, g, -storage)
            }
        };
        let mut lo = 0.;
        let mut hi = if self.dt == 0. {
            (head - top).max(1.)
        } else {
            total.0.max(1.)
        };
        for _ in 0..90 {
            if balance(c(hi)).0 .0 > 0. {
                break;
            }
            hi *= 2.;
        }
        ensure!(
            balance(c(hi)).0 .0 > 0. && balance(c(0.)).0 .0 < 1e-9,
            "unbracketed channel balance"
        );
        for _ in 0..88 {
            let m = 0.5 * (lo + hi);
            if m == lo || m == hi {
                break;
            }
            if balance(c(m)).0 .0 > 0. {
                hi = m;
            } else {
                lo = m;
            }
        }
        let root = if balance(c(lo)).0 .0.abs() < balance(c(hi)).0 .0.abs() {
            lo
        } else {
            hi
        };
        let f = balance(var(root, 8)).0;
        ensure!(
            f.0.abs() < 1e-10 * (1. + total.0.abs() + root.abs()),
            "reach continuity tolerance"
        );
        let z = if f.1[8] > 0. {
            D(root, from_fn(|i| if i < 8 { -f.1[i] / f.1[8] } else { 0. }))
        } else {
            c(root)
        };
        let (_, mut d, out, g, release) = balance(z);
        if self.dt == 0. && self.section.len() < 2 && out.0 == 0. && total.0 > 0. {
            d = self.depleted_depth(u + lateral * half, total, bed, h, n, d);
        }
        ensure!(out.0 >= 0. && out.0.is_finite(), "invalid routed flow");
        Ok(Endpoint {
            cell: self.cell,
            parents: self.parents.clone(),
            upstream: up,
            depth: d.0,
            out: out.0,
            gain: g.0,
            release: release.0,
            courant,
            dgain: g.1,
            dout: out.1,
            ddepth: d.1,
        })
    }
}
impl Route {
    pub(crate) fn action(&self, slots: &[usize], x: &[f64], y: &mut [f64], transpose: bool) {
        if self.reaches.is_empty() {
            return;
        }
        let mut q = vec![0.; self.reaches.len()];
        if transpose {
            for (i, r) in self.reaches.iter().enumerate().rev() {
                let g = r.cell.map_or(0., |p| x[slots[p]]);
                if let Some(p) = r.cell {
                    y[slots[p]] += r.dgain[0] * g + r.dout[0] * q[i];
                }
                let u = r.dgain[1] * g + r.dout[1] * q[i];
                for &(p, w) in &r.parents {
                    q[p] += w * u;
                }
            }
        } else {
            for (i, r) in self.reaches.iter().enumerate() {
                let h = r.cell.map_or(0., |p| x[slots[p]]);
                let u = r.parents.iter().map(|&(p, w)| w * q[p]).sum::<f64>();
                q[i] = r.dout[0] * h + r.dout[1] * u;
                if let Some(p) = r.cell {
                    y[slots[p]] += r.dgain[0] * h + r.dgain[1] * u;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_paths_preserve_endpoints_and_tangents() {
        let mut reaches = Vec::new();
        for i in 0..330 {
            let parents = match i {
                0 | 160 => vec![],
                80 => vec![(39, 0.4)],
                40 => vec![(39, 0.6)],
                120 => vec![(79, 1.), (119, 1.)],
                240 => vec![(159, 1.), (239, 1.)],
                _ => vec![(i - 1, 1.)],
            };
            let supply = if parents.is_empty() { 100. } else { 0. };
            reaches.push(Reach {
                fixed_stage: None,
                cell: Some(0),
                geometry: [20., 3., 9., 0.5, 0.0005, 0.0001, 0.03],
                parents,
                forcing: [supply, 0., 0.],
                conversion: 86400.,
                old: [100., 100.],
                dt: 1.,
                weight: 1.,
                depth_tolerance: 1e-9,
                section: vec![],
            });
        }
        let mut sent = vec![0.; 330];
        let mut received = vec![0.; 330];
        sent[10] = 0.1;
        received[161] = 0.1;
        for mover in [None, Some((received.as_slice(), sent.as_slice()))] {
            let serial = Channel {
                begin: 0,
                heads: &[10.],
                reaches: &reaches,
                mover,
                first: None,
            };
            let parallel = Channel { ..serial };
            let expected = serial.serial().unwrap();
            let actual = parallel.parallel().unwrap();
            assert_eq!(expected.reaches.len(), actual.reaches.len());
            for (a, b) in expected.reaches.iter().zip(&actual.reaches) {
                assert_eq!(
                    (a.upstream, a.depth, a.out, a.release, a.gain),
                    (b.upstream, b.depth, b.out, b.release, b.gain)
                );
                assert_eq!((a.ddepth, a.dout, a.dgain), (b.ddepth, b.dout, b.dgain));
            }
        }
    }

    #[test]
    fn depleted_rectangular_depth_and_tangent() {
        // Sagehen reach 2 at period 366. The MF6 bed loss is limited by
        // inflow at both the first and second bisection points.
        let reach = Reach {
            fixed_stage: None,
            cell: Some(0),
            geometry: [90., 3., 2449., 1., 0.6, 0.12, 0.04],
            parents: vec![],
            forcing: [0.; 3],
            conversion: 86400.,
            old: [0.; 2],
            dt: 0.,
            weight: 1.,
            depth_tolerance: 1e-5,
            section: vec![],
        };
        let u = 162.02840582523675;
        let r = reach.solve(u, 2400.).unwrap();
        assert_eq!(r.out, 0.);
        assert_eq!(r.gain, -u);
        assert!((r.depth - 0.0007366103829770968).abs() < 1e-14);
        let plus = reach.solve(u + 0.001, 2400.).unwrap();
        let minus = reach.solve(u - 0.001, 2400.).unwrap();
        let fd = (plus.depth - minus.depth) / 0.002;
        assert!((r.ddepth[1] - fd).abs() < 1e-13);
        assert_eq!(r.dgain[1], -1.);
        assert_eq!(r.dout[1], 0.);
        let wet = reach.solve(500., 2400.).unwrap();
        assert!(wet.out > 0.);
        assert!((500. + wet.gain - wet.out).abs() < 1e-12);
    }
}
