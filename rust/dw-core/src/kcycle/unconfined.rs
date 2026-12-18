// SPDX-License-Identifier: AGPL-3.0-only
//! Native steady and transient 2D water table solve on a square finite-volume mesh.
//! All arrays are row-major. Outside and inactive faces are impermeable.
use super::{each, Cycle, CycleKind, Field, Grid, Result};

pub struct Model {
    pub shape: [usize; 2],
    pub dx: f64,
    pub active: Vec<i32>,
    pub fixed: Vec<i32>,
    pub values: Field,
    pub conductivity: Field,
    pub bottom: Field,
    pub top: Field,
    pub recharge: Field,
    pub initial_head: Field,
}

/// One backward Euler step. Specific storage is per unit thickness.
#[derive(Clone, Copy, Debug)]
pub struct Storage {
    pub dt: f64,
    pub sy: f64,
    pub ss: f64,
}

impl Storage {
    // Exact integral of Sy * 1{bottom < h < top} + Ss * saturated_thickness.
    // Split the path at the two contacts to avoid cancellation in Phi(h)-Phi(old).
    fn change(self, h: f64, old: f64, bottom: f64, top: f64) -> (f64, f64) {
        let a = old.clamp(bottom, top);
        let b = h.clamp(bottom, top);
        let ds = b - a;
        let partial = 0.5 * ((b - bottom) + (a - bottom)) * ds;
        let full = (top - bottom) * (h.max(top) - old.max(top));
        (self.sy * ds, self.ss * (partial + full))
    }

    fn coefficient(self, h: f64, old: f64, bottom: f64, top: f64) -> f64 {
        if h == old {
            let yield_term = if bottom < h && h < top { self.sy } else { 0. };
            return yield_term + self.ss * (h.clamp(bottom, top) - bottom);
        }
        let (sy, ss) = self.change(h, old, bottom, top);
        (sy + ss) / (h - old)
    }
}

#[derive(Clone, Debug)]
pub struct Controls {
    pub kind: CycleKind,
    pub max_levels: usize,
    pub min_coarse_cells: usize,
    pub max_cycles: usize,
    pub max_outer_iterations: usize,
    pub check_every_no: usize,
    /// Use weighted Jacobi with omega instead of the Chebyshev sequence.
    pub jacobi: bool,
    pub nu_pre: usize,
    pub nu_post: usize,
    pub nu_coarse: usize,
    pub rel_tol: f64,
    pub abs_tol_min: f64,
    pub dh_rms_tol: f64,
    pub inner_forcing_eta: f64,
    pub inner_head_residual_tol_min: f64,
    pub inner_head_residual_tol_max: f64,
    pub hclose: f64,
    pub omega: f64,
    pub omega_min: f64,
    pub omega_max: f64,
    pub max_head_change_per_outer_iteration: f64,
    pub min_saturated_thickness: f64,
    pub chebyshev_enabled: bool,
    pub chebyshev_order: usize,
    pub chebyshev_rejection_factor: f64,
    pub chebyshev_reset_factor: f64,
    pub cheby_lambda_min: f64,
    pub cheby_lambda_max: f64,
}

impl Default for Controls {
    fn default() -> Self {
        Self {
            kind: CycleKind::V,
            max_levels: 5,
            min_coarse_cells: 500,
            max_cycles: 80,
            max_outer_iterations: 60,
            check_every_no: 5,
            jacobi: false,
            nu_pre: 2,
            nu_post: 2,
            nu_coarse: 30,
            rel_tol: 5e-7,
            abs_tol_min: 5e-7,
            dh_rms_tol: 1e-4,
            inner_forcing_eta: 0.1,
            inner_head_residual_tol_min: 1e-4,
            inner_head_residual_tol_max: 1e-2,
            hclose: 1e-4,
            omega: 0.7,
            omega_min: 0.1,
            omega_max: 0.9,
            max_head_change_per_outer_iteration: 10.,
            min_saturated_thickness: 0.1,
            chebyshev_enabled: true,
            chebyshev_order: 3,
            chebyshev_rejection_factor: 1.2,
            chebyshev_reset_factor: 1.2,
            cheby_lambda_min: 0.1,
            cheby_lambda_max: 2.,
        }
    }
}

#[derive(Debug)]
pub struct Balance {
    /// Gross free-cell fluxes from prescribed heads, recharge and storage, in volume/time.
    pub inflow: f64,
    pub outflow: f64,
    /// Positive rates correspond to water entering storage.
    pub sy_rate: f64,
    pub ss_rate: f64,
    pub residual_rms: f64,
    pub max_head_residual: f64,
}

// Independent totals can exceed the residual by many orders of magnitude.
// Compensate each gross sum before computing the net water balance.
#[derive(Default)]
struct Total {
    sum: f64,
    correction: f64,
}
impl Total {
    fn add(&mut self, value: f64) {
        let y = value - self.correction;
        let t = self.sum + y;
        self.correction = (t - self.sum) - y;
        self.sum = t;
    }
}

pub struct Solution {
    pub head: Field,
    pub balance: Balance,
    pub outer_iterations: usize,
    pub cycles: usize,
    pub max_change: f64,
}

struct Inner {
    head: Field,
    cycles: usize,
    usable: bool,
}

fn weights(order: usize, lo: f64, hi: f64) -> Field {
    (0..order)
        .map(|i| {
            let angle = std::f64::consts::PI * (2 * i + 1) as f64 / (2 * order) as f64;
            1. / (0.5 * (hi + lo) - 0.5 * (hi - lo) * angle.cos())
        })
        .collect()
}

impl Controls {
    /// Release CPU profile. Leave all acceptance thresholds unchanged.
    pub fn use_cpu_v(&mut self, transient: bool) {
        self.kind = CycleKind::V;
        self.max_levels = 6;
        self.min_coarse_cells = 64;
        self.nu_pre = 2;
        self.nu_post = if transient { 2 } else { 3 };
        self.nu_coarse = 30;
        self.check_every_no = 2;
        self.jacobi = false;
        self.cheby_lambda_min = 0.1;
        self.cheby_lambda_max = 2.;
        self.omega = 1.;
        self.omega_max = 1.;
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.max_levels > 0
                && self.max_cycles > 0
                && self.max_outer_iterations > 0
                && self.check_every_no > 0
                && self.nu_coarse > 0
                && (1..=64).contains(&self.nu_pre)
                && (1..=64).contains(&self.nu_post)
                && (1..=64).contains(&self.chebyshev_order),
            "invalid iteration controls"
        );
        ensure!(
            [
                self.abs_tol_min,
                self.dh_rms_tol,
                self.inner_forcing_eta,
                self.inner_head_residual_tol_min,
                self.inner_head_residual_tol_max,
                self.hclose,
                self.omega,
                self.omega_min,
                self.omega_max,
                self.max_head_change_per_outer_iteration,
                self.min_saturated_thickness,
                self.chebyshev_rejection_factor,
                self.chebyshev_reset_factor,
                self.cheby_lambda_min,
                self.cheby_lambda_max
            ]
            .iter()
            .all(|&v| v.is_finite() && v > 0.)
                && (0.0..1.).contains(&self.rel_tol)
                && self.omega_min <= self.omega
                && self.omega <= self.omega_max
                && self.omega_max <= 1.
                && self.inner_head_residual_tol_min <= self.inner_head_residual_tol_max
                && self.cheby_lambda_min < self.cheby_lambda_max,
            "invalid convergence or relaxation controls"
        );
        Ok(())
    }
}

fn neighbours(i: usize, w: usize, n: usize) -> impl Iterator<Item = usize> {
    [
        (i % w != w - 1).then_some(i + 1),
        (!i.is_multiple_of(w)).then(|| i - 1),
        (i >= w).then(|| i - w),
        (i < n - w).then_some(i + w),
    ]
    .into_iter()
    .flatten()
}

impl Model {
    // Each connected component needs a prescribed head or positive
    // storage at the previous state. Storage anchors closed basins.
    fn validate(&self, c: &Controls, storage: Option<Storage>) -> Result<usize> {
        c.validate()?;
        let [height, w] = self.shape;
        let n = height.checked_mul(w).ok_or("mesh dimensions overflow")?;
        ensure!(
            n > 0
                && self.dx > 0.
                && (self.dx * self.dx).is_finite()
                && self.active.len() == n
                && self.fixed.len() == n
                && [
                    &self.values,
                    &self.conductivity,
                    &self.bottom,
                    &self.top,
                    &self.recharge,
                    &self.initial_head
                ]
                .iter()
                .all(|v| v.len() == n),
            "invalid geometry or field dimensions"
        );
        let mut reached = vec![false; n];
        let mut stack = vec![];
        let mut free = 0;
        let mut count = 0;
        for i in 0..n {
            ensure!(
                matches!(self.active[i], 0 | 1)
                    && matches!(self.fixed[i], 0 | 1)
                    && self.active[i] >= self.fixed[i],
                "invalid boundary or active mask"
            );
            if self.active[i] == 0 {
                continue;
            }
            let thick = self.top[i] - self.bottom[i];
            ensure!(
                self.conductivity[i] > 0.
                    && thick >= c.min_saturated_thickness
                    && (self.conductivity[i] * thick).is_finite()
                    && (self.recharge[i] * self.dx * self.dx).is_finite()
                    && self.initial_head[i].is_finite(),
                "invalid active cell"
            );
            if self.fixed[i] != 0 {
                ensure!(self.values[i].is_finite(), "invalid prescribed head");
                reached[i] = true;
                stack.push(i);
            } else {
                free += 1;
                let h = self.initial_head[i];
                if storage
                    .is_some_and(|sto| sto.coefficient(h, h, self.bottom[i], self.top[i]) > 0.)
                {
                    reached[i] = true;
                } else {
                    count += 1;
                }
            }
        }
        ensure!(free > 0, "no free cells");
        if count == 0 {
            return Ok(free);
        }
        if storage.is_some() {
            stack.extend((0..n).filter(|&i| self.fixed[i] == 0 && reached[i]));
        }
        while let Some(i) = stack.pop() {
            for j in neighbours(i, w, n) {
                if self.active[j] != 0 && !reached[j] {
                    reached[j] = true;
                    count -= 1;
                    stack.push(j);
                }
            }
        }
        ensure!(count == 0, "unanchored active component");
        Ok(free)
    }

    fn transmissivity(&self, h: &[f64], c: &Controls) -> Field {
        let mut t = vec![0.; h.len()];
        each(&mut t, |i, v| {
            if self.active[i] != 0 {
                let sat = (h[i] - self.bottom[i])
                    .clamp(c.min_saturated_thickness, self.top[i] - self.bottom[i]);
                *v = self.conductivity[i] * sat;
            }
        });
        t
    }

    // Reassemble from the accepted nonlinear heads. Sum each face as
    // C * (h_neighbour - h_cell), independently of the matrix-vector kernel.
    fn balance(
        &self,
        h: &[f64],
        c: &Controls,
        free: usize,
        storage: Option<Storage>,
    ) -> Result<Balance> {
        let t = self.transmissivity(h, c);
        let (mut sum, mut max) = (0., 0_f64);
        let (mut incoming, mut outgoing) = (Total::default(), Total::default());
        let (mut sy_rate, mut ss_rate) = (Total::default(), Total::default());
        let mut book = |q: f64| {
            if q > 0. {
                incoming.add(q);
            } else {
                outgoing.add(-q);
            }
        };
        for i in 0..h.len() {
            if self.active[i] == 0 || self.fixed[i] != 0 {
                continue;
            }
            let mut r = self.recharge[i] * self.dx * self.dx;
            book(r);
            let mut d = 0.;
            if let Some(sto) = storage {
                let old = self.initial_head[i];
                let (sy, ss) = sto.change(h[i], old, self.bottom[i], self.top[i]);
                let scale = self.dx * self.dx / sto.dt;
                sy_rate.add(sy * scale);
                ss_rate.add(ss * scale);
                r -= (sy + ss) * scale;
                book(-sy * scale);
                book(-ss * scale);
                d += sto.coefficient(h[i], old, self.bottom[i], self.top[i]) * scale;
            }
            for j in neighbours(i, self.shape[1], h.len()) {
                if self.active[j] == 0 {
                    continue;
                }
                let face = 2. / (1. / t[i] + 1. / t[j]);
                let flux = face * (h[j] - h[i]);
                if self.fixed[j] != 0 {
                    book(flux);
                }
                r += flux;
                d += face;
            }
            ensure!(
                d > 0. && d.is_finite() && r.is_finite(),
                "invalid face flux"
            );
            sum += r * r;
            max = max.max(r.abs() / d);
        }
        let (inflow, outflow) = (incoming.sum, outgoing.sum);
        ensure!(
            sum.is_finite() && inflow.is_finite() && outflow.is_finite(),
            "invalid budget"
        );
        Ok(Balance {
            inflow,
            outflow,
            sy_rate: sy_rate.sum,
            ss_rate: ss_rate.sum,
            residual_rms: (sum / free as f64).sqrt(),
            max_head_residual: max,
        })
    }

    fn linear(
        &self,
        h: &[f64],
        rhs: &[f64],
        c: &Controls,
        limit: usize,
        free: usize,
        storage: Option<Storage>,
    ) -> Result<Inner> {
        let smooth = |m| {
            if c.jacobi {
                return vec![c.omega as f32; m];
            }
            weights(m, c.cheby_lambda_min, c.cheby_lambda_max)
                .iter()
                .map(|v| *v as f32)
                .collect()
        };
        let mut cycle = Cycle::new(smooth(c.nu_pre), smooth(c.nu_post), c.nu_coarse);
        cycle.sweeps.kind = c.kind;
        let mut grid = Grid::steady(
            self.shape,
            self.transmissivity(h, c),
            self.active.clone(),
            self.fixed.clone(),
            self.values.clone(),
        );
        let mut b = rhs.to_vec();
        if let Some(sto) = storage {
            let mut diagonal = vec![0.; h.len()];
            each(&mut diagonal, |i, v| {
                if self.active[i] != 0 && self.fixed[i] == 0 {
                    *v = sto.coefficient(h[i], self.initial_head[i], self.bottom[i], self.top[i])
                        * self.dx
                        * self.dx
                        / sto.dt;
                }
            });
            each(&mut b, |i, v| {
                if diagonal[i] != 0. {
                    *v += diagonal[i] * self.initial_head[i];
                }
            });
            grid.storage = Some(diagonal);
        }
        let mut state = Some((h.to_vec(), b));
        loop {
            let [ny, nx] = grid.shape.map(|d| d.div_ceil(2));
            let next = (cycle.levels.len() + 1 < c.max_levels
                && nx.min(ny) >= 4
                && nx * ny >= c.min_coarse_cells)
                .then(|| grid.coarsen([ny, nx]));
            cycle.push(grid, state.take())?;
            let a = &mut cycle.levels.last_mut().unwrap().a;
            each(&mut a.inv, |i, v| {
                if a.free[i] && a.diag[i] > 0. {
                    *v = 1. / a.diag[i]
                }
            });
            match next {
                Some(g) => grid = g,
                None => break,
            }
        }
        let rms = |v: &[f64]| (v.iter().map(|x| x * x).sum::<f64>() / free as f64).sqrt();
        let fine = &mut cycle.levels[0];
        fine.residual();
        let initial = rms(&fine.tmp);
        ensure!(initial.is_finite(), "non-finite initial residual");
        let mut abs = c.abs_tol_min;
        if initial > 0. && initial <= abs {
            abs /= fine.a.inv.iter().copied().fold(1., f64::max);
        }
        let tol = abs.max(initial * c.rel_tol);
        let mut count = 0;
        let mut checked = h.to_vec();
        loop {
            let batch = c.check_every_no.min(limit - count);
            cycle.advance(batch)?;
            count += batch;
            let f = &mut cycle.levels[0];
            f.residual();
            let norm = rms(&f.tmp);
            ensure!(norm.is_finite(), "non-finite linear residual");
            // Dev requires both head change gates on a successful
            // residual check, including the confined startup solve.
            let converged = norm <= tol && {
                let mut peak = 0_f64;
                let mut sum = 0.;
                for (&x, &old) in f.x.iter().zip(&checked) {
                    let change = x - old;
                    peak = peak.max(change.abs());
                    sum += change * change;
                }
                peak <= 5. * c.dh_rms_tol && (sum / free as f64).sqrt() <= c.dh_rms_tol
            };
            if converged || count == limit {
                let mut usable = converged;
                if !converged {
                    let (mut dh2, mut err2, mut delta2, mut peak) = (0., 0., 0., 0_f64);
                    for i in 0..h.len() {
                        if f.a.free[i] {
                            dh2 += (f.x[i] - checked[i]).powi(2);
                            err2 += (f.tmp[i] * f.a.inv[i]).powi(2);
                            let delta = f.x[i] - h[i];
                            peak = peak.max(delta.abs());
                            delta2 += delta * delta;
                        }
                    }
                    let scale = (delta2 / free as f64).sqrt().max(0.1 * peak);
                    let eta = (c.inner_forcing_eta * scale)
                        .clamp(c.inner_head_residual_tol_min, c.inner_head_residual_tol_max);
                    usable = (dh2 / free as f64).sqrt() <= c.dh_rms_tol
                        || (err2 / free as f64).sqrt() <= eta;
                }
                return Ok(Inner {
                    head: std::mem::take(&mut f.x),
                    cycles: count,
                    usable,
                });
            }
            checked.copy_from_slice(&f.x);
        }
    }

    /// Assemble, solve, and independently check the final fluxes. To use
    /// multiple workers call inside `dw_core::worker_pool(n)?.install(...)`.
    pub fn solve(&self, c: &Controls) -> Result<Solution> {
        self.run(c, None)
    }

    /// Use initial_head as the accepted previous state. Storage is evaluated
    /// at each Picard iterate, with the same old head for the entire step.
    pub fn solve_step(&self, c: &Controls, storage: Storage) -> Result<Solution> {
        ensure!(
            storage.dt.is_finite()
                && storage.dt > 0.
                && (0.0..=1.).contains(&storage.sy)
                && storage.ss.is_finite()
                && storage.ss >= 0.,
            "invalid storage or step length"
        );
        self.run(c, Some(storage))
    }

    fn run(&self, c: &Controls, storage: Option<Storage>) -> Result<Solution> {
        let free = self.validate(c, storage)?;
        let n = self.active.len();
        let mut h = self.initial_head.clone();
        let mut rhs = vec![0.; n];
        for i in 0..n {
            if self.active[i] == 0 {
                h[i] = 0.;
            } else if self.fixed[i] != 0 {
                h[i] = self.values[i];
                rhs[i] = h[i];
            } else {
                rhs[i] = self.recharge[i] * self.dx * self.dx;
            }
        }
        let start = self.linear(&h, &rhs, c, c.max_cycles, free, storage)?;
        let mut cycles = start.cycles;
        h = start.head;
        for i in 0..n {
            if self.active[i] != 0 && self.fixed[i] == 0 {
                h[i] = h[i].clamp(self.bottom[i] + c.min_saturated_thickness, self.top[i]);
            }
        }
        let weight = weights(c.chebyshev_order, 0.1, 1.);
        let mut prev = vec![0.; n];
        let mut update = vec![0.; n];
        let mut last = f64::INFINITY;
        let mut accepted = 0;
        let mut streak = 0;
        let mut increases = 0;
        let mut omega = c.omega;
        let cap = c.max_head_change_per_outer_iteration;
        for outer in 1..=c.max_outer_iterations {
            let limit = if last > 1. {
                10
            } else if last > 1e-2 {
                25
            } else {
                60
            };
            let inner = self.linear(&h, &rhs, c, limit, free, storage)?;
            cycles += inner.cycles;
            if inner.usable {
                accepted += 1;
            } else {
                prev.fill(0.);
            }
            let accelerated = c.chebyshev_enabled && accepted >= 2 && inner.usable;
            let mut alpha = omega;
            if accelerated {
                alpha =
                    (omega * weight[(outer - 2) % weight.len()]).clamp(c.omega_min, c.omega_max);
            }
            let (change, clipped) = loop {
                let beta = 0.2 * (alpha - omega).max(0.);
                let mut max = 0_f64;
                let mut clipped = false;
                for i in 0..n {
                    let v = alpha * (inner.head[i] - h[i]) + beta * prev[i];
                    ensure!(v.is_finite(), "non-finite nonlinear update");
                    update[i] = v.clamp(-cap, cap);
                    clipped |= v != update[i];
                    max = max.max(((h[i] + update[i]) - h[i]).abs());
                }
                if alpha != omega && (clipped || max > c.chebyshev_rejection_factor * last) {
                    alpha = omega;
                    continue;
                }
                break (max, clipped);
            };
            if change > c.chebyshev_rejection_factor * last {
                omega = c.omega_min.max(0.5 * omega);
                streak = 0;
            } else {
                streak += 1;
                if streak >= 3 {
                    omega = c.omega_max.min(1.1 * omega);
                    streak = 0;
                }
            }
            each(&mut h, |i, v| *v += update[i]);
            std::mem::swap(&mut prev, &mut update);
            if change > last {
                increases += 1;
            } else {
                increases = 0;
            }
            if change > c.chebyshev_reset_factor * last || increases > 2 {
                prev.fill(0.);
                increases = 0;
            } else if clipped {
                prev.fill(0.);
            }
            last = change;
            if change < c.hclose && inner.usable {
                let balance = self.balance(&h, c, free, storage)?;
                let threshold = c.hclose.min(1e-6);
                if balance.max_head_residual <= threshold {
                    return Ok(Solution {
                        head: h,
                        balance,
                        outer_iterations: outer,
                        cycles,
                        max_change: change,
                    });
                }
            }
        }
        Err(format!(
            "Picard did not converge in {} iterations, last change {last:e}",
            c.max_outer_iterations
        ))
    }
}

impl Grid {
    fn steady(
        shape: [usize; 2],
        transmissivity: Field,
        active: Vec<i32>,
        fixed: Vec<i32>,
        values: Field,
    ) -> Self {
        let n = transmissivity.len();
        Self {
            shape,
            transmissivity,
            active,
            fixed,
            values,
            ghb: vec![0; n],
            factor: vec![0.; n],
            inverse: vec![1.; n],
            storage: None,
        }
    }

    fn coarsen(&self, shape: [usize; 2]) -> Self {
        let [h, w] = self.shape;
        let [ch, cw] = shape;
        let n = ch * cw;
        let mut active = vec![0; n];
        let mut fixed = vec![0; n];
        let mut t = vec![0.; n];
        let mut storage = self.storage.as_ref().map(|_| vec![0.; n]);
        for j in 0..ch {
            for k in 0..cw {
                let i = j * cw + k;
                let (mut count, mut valid, mut denom) = (0, 0, 0.);
                for y in 2 * j..h.min(2 * j + 2) {
                    let mut row = 0.;
                    for x in 2 * k..w.min(2 * k + 2) {
                        let f = y * w + x;
                        valid += 1;
                        if self.active[f] != 0 {
                            count += 1;
                            fixed[i] |= self.fixed[f];
                            row += 1. / self.transmissivity[f];
                            // Sum integrated storage over the children.
                            if let (Some(s), Some(coarse)) = (&self.storage, &mut storage) {
                                coarse[i] += s[f];
                            }
                        }
                    }
                    denom += row;
                }
                if 2 * count >= valid {
                    active[i] = 1;
                    t[i] = f64::from(count) / denom;
                } else {
                    fixed[i] = 0;
                }
            }
        }
        let mut grid = Self::steady(shape, t, active, fixed, vec![0.; n]);
        grid.storage = storage;
        grid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v_transfer_is_adjoint_at_even_and_odd_edges() {
        for shape in [[22, 24], [23, 24], [22, 25], [23, 25]] {
            let [h, w] = shape;
            let n = h * w;
            let mut g = Grid::steady(shape, vec![1.; n], vec![1; n], vec![0; n], vec![0.; n]);
            g.active[7] = 0;
            g.fixed[w + 2] = 1;
            let coarse = g.coarsen([h.div_ceil(2), w.div_ceil(2)]);
            let mut cycle = Cycle::new(vec![0.7], vec![0.7], 4);
            cycle.push(g, Some((vec![0.; n], vec![0.; n]))).unwrap();
            cycle.push(coarse, None).unwrap();
            let (fine, rest) = cycle.levels.split_first_mut().unwrap();
            let coarse = &mut rest[0];
            for (i, r) in fine.tmp.iter_mut().enumerate() {
                if fine.a.free[i] {
                    *r = (13 * i % 17) as f64 - 8.;
                }
            }
            for (i, x) in coarse.x.iter_mut().enumerate() {
                if coarse.a.free[i] {
                    *x = (7 * i % 19) as f64 - 9.;
                }
            }
            fine.restrict_v(coarse);
            fine.correct(coarse, CycleKind::V);
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            assert_eq!(dot(&fine.x, &fine.tmp), dot(&coarse.x, &coarse.rhs));
        }
    }
}
