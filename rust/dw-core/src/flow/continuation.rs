// SPDX-License-Identifier: AGPL-3.0-only
//! Steady convertible planes starting on a drain switch. This is the
//! correction-only shift used by the MF6 importer. No storage, source,
//! starting head, physical residual or accepted derivative is modified.
use super::{Field, Model, State, Step};

pub(super) struct Continuation {
    initial_shift: f64,
    weights: Field,
    pub(super) cap: f64,
}

/// Knuth TwoSum retains the part lost on adding a small correction
/// to a large absolute head. Keep the two terms separate until the
/// subtraction of the cell bottom, boundary level or neighbouring head.
pub(super) fn two_sum(x: f64, y: f64) -> (f64, f64) {
    let h = x + y;
    let applied = h - x;
    (h, (x - (h - applied)) + (y - applied))
}

fn median(mut values: Field) -> f64 {
    let n = values.len();
    if n == 0 {
        return 0.;
    }
    let (lower, middle, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n.is_multiple_of(2) {
        0.5 * lower.iter().copied().fold(0., f64::max) + 0.5 * *middle
    } else {
        *middle
    }
}

impl Continuation {
    /// Single-layer steady flow with only fixed heads and nonnegative
    /// recharge can lose a lateral face anywhere above the lowest boundary
    /// head. Use the current directed slopes and the same correction-only
    /// continuation. No physical term is added to a dry equation.
    fn fixed_heads(m: &Model, s: &Step) -> bool {
        if m.grid.shape[0] != 1
            || s.dt != 0.
            || !s.stresses.is_empty()
            || !s.streams.reaches.is_empty()
            || !s.uzf.is_empty()
            || !s.lak.is_empty()
            || !s.mvr.is_empty()
        {
            return false;
        }
        let mut lowest = f64::INFINITY;
        for (i, &kind) in m.grid.status.iter().enumerate() {
            if kind == 2 {
                lowest = lowest.min(s.fixed[i]);
            }
        }
        let mut risk = false;
        for &i in m.ids.iter() {
            if s.convertible[i] == 0
                || s.ghb[i] != 0.
                || s.source[i] < 0.
                || m.dry_seed(s, i).is_some()
            {
                return false;
            }
            risk |= m.grid.interfaces[m.size() + i] >= lowest;
        }
        risk
    }

    pub fn eligible(m: &Model, s: &Step) -> bool {
        if Self::fixed_heads(m, s) {
            return true;
        }
        let [nz, ny, nx] = m.grid.shape;
        // Restrict the continuation to steady planes with drains as the
        // only switching package. Keep dry-start and storage seeding intact.
        nz == 1
            && s.dt == 0.
            && s.streams.reaches.is_empty()
            && s.stresses.iter().all(|t| {
                t.kind == 0
                    && t.values[1] >= m.grid.interfaces[nx * ny + t.cell]
                    && s.initial[t.cell] == t.values[1]
            })
            && s.stresses
                .iter()
                .any(|t| t.values[0] > 0. && s.source[t.cell] > 0.)
            && m.ids
                .iter()
                .all(|&i| s.convertible[i] != 0 && m.dry_seed(s, i).is_none())
    }

    pub fn new(m: &Model, s: &Step) -> Option<Self> {
        if !Self::eligible(m, s) {
            return None;
        }
        let [_, ny, nx] = m.grid.shape;
        let mut principal = vec![0.; m.size()];
        for (link, face) in m.links.iter().zip(m.faces.iter()) {
            let (i, j, _) = link.indices();
            principal[i] += face.c;
            principal[j] += face.c;
        }
        let typical = median(
            m.ids
                .iter()
                .map(|&i| principal[i])
                .filter(|v| *v > 0.)
                .collect(),
        );
        // Scale the numerical shift by the initially mobile thickness
        // on a wet fixed-head recharge plane. Retain the geometric cap.
        let use_wet = s.stresses.is_empty()
            && m.ids.iter().any(|&i| s.source[i] > 0.)
            && m.ids
                .iter()
                .all(|&i| s.initial[i] > m.grid.interfaces[m.size() + i]);
        let mut samples = Vec::with_capacity(m.rows());
        let mut weights = Vec::with_capacity(m.rows());
        for &i in m.ids.iter() {
            let ratio = m.grid.dy[i / nx % ny] / m.grid.dx[i % nx];
            let mut depth = m.height[i];
            if use_wet {
                depth = depth.min(s.initial[i] - m.grid.interfaces[m.size() + i]);
            }
            samples.push((0.5 * m.k[i * 3] * ratio + 0.5 * m.k[i * 3 + 1] / ratio) * depth);
            weights.push(if typical > 0. {
                (principal[i] / typical).max(1.)
            } else {
                1.
            });
        }
        Some(Self {
            initial_shift: 0.08 * median(samples),
            cap: 5. * median(m.ids.iter().map(|&i| m.height[i]).collect()),
            weights,
        })
    }

    // At equality the drain has two directional derivatives. Use the open
    // side for a local inflow deficit only on the first correction. Require
    // a real hydraulic path before adding any numerical shift.
    pub fn open_inflow_drains(s: &Step, a: &mut State) {
        for t in &s.stresses {
            let i = t.cell;
            if a.head[i] == t.values[1] && a.residual[i] < 0. && s.source[i] > 0. {
                a.diag[i] += t.values[0];
            }
        }
    }

    pub fn shift(&self, m: &Model, a: &mut State, initial: f64) -> bool {
        let ratio = a.physical / initial.max(m.opts.absolute);
        if ratio <= 1e-10 || a.relative <= m.opts.relative {
            return false;
        }
        let shift = self.initial_shift * ratio.min(1.);
        for (&i, w) in m.ids.iter().zip(&self.weights) {
            a.diag[i] += shift * w;
        }
        true
    }
}

impl Model {
    /// The quadratic saturation cap has a double root at zero depth.
    /// Newton can halve the depth indefinitely while flow/conductance
    /// remains a finite head difference. In a compensated trial only,
    /// test the exact endpoint for an unforced row that is draining.
    /// Every possible wet donor must be strictly below this bottom.
    /// Re-evaluate all fluxes and tangents before any line search decision.
    pub(super) fn perched_endpoint(&self, s: &Step, i: usize, trial: &[f64], low: &[f64]) -> bool {
        let [_, ny, nx] = self.grid.shape;
        let n = self.size();
        let bottom = self.grid.interfaces[n + i];
        let col = i % nx;
        for j in [
            if col > 0 { i - 1 } else { n },
            if col + 1 < nx { i + 1 } else { n },
            if i >= nx { i - nx } else { n },
            if i + nx < ny * nx { i + nx } else { n },
        ] {
            if j == n || self.grid.status[j] <= 0 {
                continue;
            }
            if (trial[j] - bottom) + low[j] >= 0.
                && (s.convertible[j] == 0 || (trial[j] - self.grid.interfaces[n + j]) + low[j] > 0.)
            {
                return false;
            }
        }
        true
    }

    /// A newly dry unforced plane row can lose *both* its equation and
    /// its column. Its head then has no unique continuation. Use the
    /// bottom datum only when all physical fluxes are unchanged and the
    /// full matrix really has an exact zero row and column. Never classify
    /// a weak connection by tolerance.
    pub(super) fn dry_datum(&self, s: &Step, a: &mut State) -> super::Result<()> {
        let n = self.size();
        let mut possible = Vec::new();
        for &i in self.ids.iter() {
            let bottom = self.grid.interfaces[n + i];
            if (s.initial[i] > bottom || s.stresses.is_empty())
                && (a.head[i] - bottom) + a.tail(i) <= 0.
                && s.source[i] == 0.
                && a.diag[i] == 0.
                && a.residual[i] == 0.
                && a.storage[i] == 0.
            {
                possible.push(i);
            }
        }
        if possible.is_empty() {
            return Ok(());
        }
        let mut connected = vec![false; n];
        for (e, link) in self.links.iter().enumerate() {
            if a.flux[e] != 0. || a.linear_faces[e].slope != [0., 0.] {
                let (i, j, _) = link.indices();
                connected[i] = true;
                connected[j] = true;
            }
        }
        possible.retain(|&i| !connected[i]);
        if possible.is_empty() {
            return Ok(());
        }
        if possible
            .iter()
            .any(|&i| a.head[i] != self.grid.interfaces[n + i] || a.tail(i) != 0.)
        {
            let mut heads = a.head.clone();
            let mut low = a.head_low.clone();
            for &i in &possible {
                heads[i] = self.grid.interfaces[n + i];
                if !low.is_empty() {
                    low[i] = 0.;
                }
            }
            let trial = self.evaluate_parts(s, heads, low)?;
            ensure!(
                trial.flux == a.flux
                    && trial.stress == a.stress
                    && trial.residual == a.residual
                    && trial.diag == a.diag
                    && trial
                        .linear_faces
                        .iter()
                        .zip(&a.linear_faces)
                        .all(|(b, c)| b.slope == c.slope),
                "dry datum changed physical equations"
            );
            *a = trial;
        }
        a.dry_rows = possible;
        Ok(())
    }
}
