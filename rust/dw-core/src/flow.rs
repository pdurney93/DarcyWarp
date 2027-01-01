// SPDX-License-Identifier: AGPL-3.0-only
mod continuation;
use crate::{
    linear::{fgmres, Hierarchy, Solution},
    routing::{Network, Route},
    Result,
};
use continuation::Continuation;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, Weak};

pub type Field = Vec<f64>;

#[inline]
pub(crate) fn half_resistance(d: usize, dx: f64, dy: f64, height: f64, k: f64) -> f64 {
    let length = match d {
        0 => dx / height,
        1 => dy / height,
        _ => height,
    };
    length * 0.5 / k
}
#[derive(Clone)]
pub struct Grid {
    pub shape: [usize; 3],
    pub dx: Field,
    pub dy: Field,
    pub interfaces: Field,
    /// 0 inactive, 1 unknown, 2 prescribed, -1 pass-through.
    pub status: Vec<i32>,
    pub barriers: Vec<(usize, usize, f64)>,
}
#[derive(Clone)]
pub struct Step {
    pub initial: Field,
    pub fixed: Field,
    pub source: Field,
    pub ghb: Field,
    pub ghb_head: Field,
    pub convertible: Vec<i32>,
    pub previous: Field,
    /// Optional remainder of the accepted transient storage head.
    pub previous_low: Field,
    pub ss: Field,
    pub sy: Field,
    pub dt: f64,
    pub stresses: Vec<Stress>,
    pub streams: Network,
    pub uzf: Vec<crate::uzf::UzfInput>,
    pub lak: Vec<crate::lake::LakInput>,
    pub mvr: Vec<crate::mover::Transfer>,
}
#[derive(Clone)]
pub struct Stress {
    pub cell: usize,
    pub kind: usize,
    pub values: [f64; 4],
    pub knots: Vec<(f64, f64)>,
}
impl Stress {
    // Returns outward flow, head tangent and direct parameter partials.
    pub fn eval(&self, h: f64) -> (f64, f64, [f64; 4]) {
        self.eval_paired(h, 0.)
    }
    fn eval_paired(&self, h: f64, low: f64) -> (f64, f64, [f64; 4]) {
        let [c, a, b, f] = self.values;
        let mut p = [0.; 4];
        let slope = match self.kind {
            0 if b != 0. && h > a && h - a < b.abs() => {
                let t = (h - a) / b.abs();
                let (factor, deriv) = if b > 0. {
                    (t * t * (2. - t), t * (4. - 3. * t))
                } else {
                    (t, 1.)
                };
                p[0] = (h - a) * factor;
                p[1] = -c * (factor + t * deriv);
                p[2] = -c * (h - a) * deriv * t / b;
                -p[1]
            }
            0 => {
                p[0] = (h - a).max(0.);
                p[1] = if h > a { -c } else { 0. };
                -p[1]
            }
            1 => {
                p[0] = h.max(b) - a;
                p[1] = -c;
                p[2] = if h > b { 0. } else { c };
                c - p[2]
            }
            2 => {
                let t = (((h - a) + low) / (b - a)).clamp(0., 1.);
                p[0] = t * t * (3. - 2. * t);
                let s = c * 6. * t * (1. - t) / (b - a);
                p[1] = -s * (1. - t);
                p[2] = -s * t;
                s
            }
            _ => {
                if h >= a {
                    return (c * f, 0., [f, 0., 0., c]);
                }
                if a - h >= b {
                    return (0., 0., p);
                }
                let t = (a - h) / b;
                // MF6 linear EVT uses the full maximum below the surface.
                if self.knots.is_empty() {
                    return (c * (1. - t), c / b, [1. - t, -c / b, c * t / b, 0.]);
                }
                let (mut left, mut right) = ((0., f), (1., 0.));
                for &k in &self.knots {
                    if a - h <= b * k.0 {
                        right = k;
                        break;
                    }
                    left = k;
                }
                let m = (right.1 - left.1) / (right.0 - left.0);
                p[0] = if t <= 0. {
                    f
                } else if t >= 1. {
                    0.
                } else {
                    left.1 + (t - left.0) * m
                };
                let s = if t > 0. && t < 1. { -c * m / b } else { 0. };
                p[1] = -s;
                p[2] = s * t;
                if left.0 == 0. {
                    p[3] = c * (1. - t.max(0.) / right.0).max(0.);
                }
                s
            }
        };
        (c * p[0], slope, p)
    }
}
#[derive(Clone, Copy)]
pub struct Controls {
    /// Imported outer change, inner change, residual and IMS norm code.
    pub ims: Option<[f64; 4]>,
    pub max_outer: usize,
    pub max_linear: usize,
    pub restart: usize,
    pub relative: f64,
    pub absolute: f64,
    pub head_tol: f64,
    /// Relative tolerance for sensitivity solves.
    pub linear_tol: f64,
    /// Explicit forward tolerance. None selects the inexact Newton target.
    pub forward_tol: Option<f64>,
    pub force_gmres: bool,
    /// After acceptance, try to improve relative balance to this fraction
    /// of the threshold. Retain the accepted iterate on roundoff stagnation.
    pub polish_fraction: f64,
}
impl Default for Controls {
    fn default() -> Self {
        Self {
            ims: None,
            max_outer: 80,
            max_linear: 400,
            restart: 24,
            relative: 1e-10,
            absolute: 1e-12,
            head_tol: 1e-8,
            linear_tol: 1e-10,
            forward_tol: None,
            force_gmres: false,
            polish_fraction: 0.9,
        }
    }
}
// The grid has at most i32::MAX cells. Keep endpoint IDs compact and
// share immutable connectivity even across conductivity replacements.
#[derive(Clone, Copy)]
pub(crate) struct Link {
    cells: [u32; 2],
    axis: u8,
    long: bool,
    barrier: u32,
}
impl Link {
    #[inline]
    pub fn indices(&self) -> (usize, usize, usize) {
        (
            self.cells[0] as usize,
            self.cells[1] as usize,
            self.axis as usize,
        )
    }
    #[inline]
    pub fn wall(&self) -> Option<usize> {
        (self.barrier != u32::MAX).then_some(self.barrier as usize)
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Face {
    pub c: f64,
    pub dk: [f64; 2],
    pub dw: f64,
}
pub struct Model {
    pub(crate) grid: Arc<Grid>,
    pub(crate) ids: Arc<Vec<usize>>,
    pub(crate) slots: Arc<Vec<usize>>,
    pub(crate) links: Arc<Vec<Link>>,
    has_long: bool,
    incidence: Arc<OnceLock<Vec<Incident>>>,
    // Unlike topology, this shared cache belongs to a single K revision.
    confined: Arc<OnceLock<Vec<LinearFace>>>,
    pub(crate) faces: Arc<Vec<Face>>,
    pub(crate) height: Arc<Field>,
    pub(crate) area: Arc<Field>,
    pub(crate) receivers: Arc<Vec<usize>>,
    pub(crate) mg: Hierarchy,
    pub(crate) accepted: Option<State>,
    pub(crate) step: Option<Arc<Step>>,
    pub(crate) opts: Controls,
    pub(crate) symmetric: bool,
    pub(crate) uzf_lak_active: bool,
    amt_hmk: bool,
    pub(crate) k: Arc<Field>,
    pub(crate) reference_k: Arc<Field>,
    pub(crate) pool: Arc<crate::ThreadPool>,
    revision: u64,
}
// FGMRES repeatedly needs only packed row indices and the two face
// derivatives. u32::MAX is a fixed endpoint. Free rows fit in i32.
#[derive(Clone, Copy)]
struct LinearFace {
    rows: [u32; 2],
    slope: [f64; 2],
}

// A gather avoids racing the two scatter writes per face. The physical
// grid enumerates incoming faces from above, north and west, followed
// by outgoing east, south and below. Preserve that exact order for both
// Jacobian actions, even across pass-through layers and fixed heads.
struct Incident {
    incoming: [u32; 3],
    outgoing: [u32; 3],
}
impl Incident {
    fn action(&self, faces: &[LinearFace], x: &[f64], v: f64, mut y: f64, transpose: bool) -> f64 {
        for &e in &self.incoming {
            if let Some(f) = faces.get(e as usize) {
                let u = x.get(f.rows[0] as usize).copied().unwrap_or_default();
                if transpose {
                    y += f.slope[1] * (u - v);
                } else {
                    y -= f.slope[0] * u + f.slope[1] * v;
                }
            }
        }
        for &e in &self.outgoing {
            if let Some(f) = faces.get(e as usize) {
                let u = x.get(f.rows[1] as usize).copied().unwrap_or_default();
                if transpose {
                    y += f.slope[0] * (v - u);
                } else {
                    y += f.slope[0] * v + f.slope[1] * u;
                }
            }
        }
        y
    }
}
pub struct State {
    pub head: Field,
    /// Remainder of an opt-in compensated solve. Empty otherwise.
    pub head_low: Field,
    pub residual: Field,
    pub storage: Field,
    pub flux: Field,
    pub route: Route,
    pub uzf: Vec<crate::uzf::UzfOutput>,
    pub lak: Vec<crate::lake::LakOutput>,
    pub moved: Field,
    pub stress: Field,
    pub physical: f64,
    pub relative: f64,
    pub head_rms: f64,
    pub worst: f64,
    pub signed: f64,
    pub(crate) sat: Vec<(f64, f64)>,
    pub(crate) diag: Field,
    linear_faces: Vec<LinearFace>,
    pub(crate) dry_rows: Vec<usize>,
}
impl State {
    #[inline]
    pub(crate) fn tail(&self, i: usize) -> f64 {
        self.head_low.get(i).copied().unwrap_or_default()
    }

    #[inline]
    pub(crate) fn face_slope(&self, e: usize, full: f64) -> [f64; 2] {
        if self.linear_faces.is_empty() {
            [full, -full]
        } else {
            self.linear_faces[e].slope
        }
    }
}
#[derive(Debug)]
pub struct Report {
    pub ims_check: Option<(f64, f64, f64, bool, bool)>,
    pub outer: usize,
    pub iterations: usize,
    pub relative: f64,
    pub pcg: bool,
    pub forward_tol: f64,
    /// The packed V-cycle used vertical tridiagonal blocks for smoothing.
    pub vertical_lines: bool,
    pub trials: usize,
    /// Initially dry or nearly dry free cells with a positive source.
    pub dry_source_cells: usize,
    /// Number of initial guesses raised to start flow, never storage heads.
    pub seeded_cells: usize,
    /// Subset seeded only after the first Newton line search stalled.
    pub stalled_seeds: usize,
    /// Correction solves with a steady continuation shift.
    pub shifted_corrections: usize,
    pub datum_corrections: usize,
    /// Exact, unforced dry zero equations at the accepted bottom datum.
    pub dry_zero_rows: usize,
    pub revision: u64,
}

const SATURATION_EPS: f64 = 1e-6;
const UNGROUNDED: &str = "ungrounded or dry singular component";

fn sat(t: f64, b: f64, h: f64, convert: bool) -> (f64, f64) {
    if !convert {
        return (1., 0.);
    }
    let r = ((h - b) / t).clamp(0., 1.);
    let eps = SATURATION_EPS;
    let s = 1. / (1. - eps);
    if r < eps {
        (0.5 * s * r * r / eps, s * r / (eps * t))
    } else if r < 1. - eps {
        (s * r + 0.5 * (1. - s), s / t)
    } else {
        (
            1. - 0.5 * s * (1. - r).powi(2) / eps,
            s * (1. - r) / (eps * t),
        )
    }
}
fn apply_surface_cross(state: &State, slots: &[usize], x: &[f64], y: &mut [f64], transpose: bool) {
    for u in &state.uzf {
        for &(ca, cb, v) in &u.cross_tangent {
            let (row, col) = if transpose { (cb, ca) } else { (ca, cb) };
            y[slots[row]] += v * x[slots[col]];
        }
    }
    for l in &state.lak {
        l.stage_action.apply(slots, x, y, transpose);
    }
}

impl Model {
    /// Reuse this model's bounded team for coupled surface and soil work.
    pub fn worker_pool(&self) -> Arc<crate::ThreadPool> {
        Arc::clone(&self.pool)
    }

    pub fn new(grid: Grid, k: Field, threads: usize) -> Result<Self> {
        Self::with_averaging(grid, k, threads, false)
    }
    pub fn with_averaging(grid: Grid, k: Field, threads: usize, amt_hmk: bool) -> Result<Self> {
        let [nz, ny, nx] = grid.shape;
        let n = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or("grid overflow")?;
        ensure!(
            n > 0
                && n <= i32::MAX as usize
                && grid.status.len() == n
                && grid.dx.len() == nx
                && grid.dy.len() == ny
                && grid.interfaces.len() == n + nx * ny,
            "invalid grid dimensions"
        );
        ensure!(threads > 0 && threads <= 1024, "invalid thread count");
        ensure!(
            grid.dx
                .iter()
                .chain(&grid.dy)
                .all(|v| *v > 0. && v.is_finite())
                && grid.interfaces.iter().all(|v| v.is_finite()),
            "invalid grid geometry"
        );
        let mut slots = vec![usize::MAX; n];
        let active = grid.status.iter().filter(|&&s| s > 0).count();
        ensure!(active > 0, "empty domain");
        let mut ids = Vec::with_capacity(active);
        let mut black = Vec::with_capacity(active / 2);
        let mut height = vec![0.; n];
        let mut area = vec![0.; n];
        let mut receivers = vec![n; nx * ny];
        let dimensions = grid.shape.iter().filter(|&&v| v > 1).count();
        let mut links = Vec::with_capacity(active * dimensions);
        let mut has_long = false;
        for i in 0..n {
            ensure!((-1..=2).contains(&grid.status[i]), "invalid status");
            if grid.status[i] <= 0 {
                continue;
            }
            if grid.status[i] == 1 {
                if crate::linear::colour(i, nx, ny) == 0 {
                    ids.push(i);
                } else {
                    black.push(i);
                }
            }
            height[i] = grid.interfaces[i] - grid.interfaces[i + nx * ny];
            area[i] = grid.dx[i % nx] * grid.dy[i / nx % ny];
            let v = height[i] * area[i];
            ensure!(v > 0. && v.is_finite(), "invalid active cell");
            let col = i % (nx * ny);
            receivers[col] = receivers[col].min(i);
            for (d, stride) in [1, nx, nx * ny].into_iter().enumerate() {
                if (d == 0 && i % nx == nx - 1) || (d == 1 && i / nx % ny == ny - 1) {
                    continue;
                }
                let mut j = i + stride;
                if d == 2 {
                    while j < n && grid.status[j] == -1 {
                        j += stride;
                    }
                }
                if j < n && grid.status[j] > 0 {
                    let long = j != i + stride;
                    has_long |= long;
                    links.push(Link {
                        cells: [i as u32, j as u32],
                        axis: d as u8,
                        long,
                        barrier: u32::MAX,
                    });
                }
            }
        }
        if !grid.barriers.is_empty() {
            let mut map = HashMap::new();
            for (id, &(i, j, a)) in grid.barriers.iter().enumerate() {
                ensure!(
                    a.is_finite()
                        && id < u32::MAX as usize
                        && map.insert((i.min(j), j.max(i)), id as u32).is_none(),
                    "invalid barrier"
                );
            }
            for link in &mut links {
                let (i, j, d) = link.indices();
                if d < 2 {
                    link.barrier = map.remove(&(i, j)).unwrap_or(u32::MAX);
                }
            }
            ensure!(map.is_empty(), "HFB requires active horizontal neighbours");
        }
        ids.extend(black);
        for (i, &p) in ids.iter().enumerate() {
            slots[p] = i;
        }
        let mg = Hierarchy::new(ids.clone(), grid.shape);
        let pool = crate::worker_pool(threads)?;
        let mut model = Self {
            grid: Arc::new(grid),
            ids: Arc::new(ids),
            slots: Arc::new(slots),
            links: Arc::new(links),
            has_long,
            incidence: Arc::default(),
            confined: Arc::default(),
            faces: Arc::default(),
            height: Arc::new(height),
            area: Arc::new(area),
            receivers: Arc::new(receivers),
            mg,
            accepted: None,
            step: None,
            opts: Controls::default(),
            symmetric: false,
            uzf_lak_active: false,
            amt_hmk,
            k: Arc::default(),
            reference_k: Arc::default(),
            pool: Arc::new(pool),
            revision: 0,
        };
        model.update_k(k)?;
        model.reference_k = Arc::clone(&model.k);
        Ok(model)
    }
    pub fn state(&self) -> Result<&State> {
        self.accepted.as_ref().ok_or("no accepted state".into())
    }
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn rows(&self) -> usize {
        self.ids.len()
    }
    pub fn size(&self) -> usize {
        self.grid.status.len()
    }
    pub fn update_k(&mut self, k: Field) -> Result<()> {
        ensure!(
            k.len() == self.size() * 3
                && k.as_chunks::<3>()
                    .0
                    .iter()
                    .zip(&self.grid.status)
                    .all(|(v, &s)| v.iter().all(|&a| a.is_finite() && (s <= 0 || a > 0.))),
            "invalid conductivity"
        );
        let [_, ny, nx] = self.grid.shape;
        // Build a replacement in one pass. A failed update cannot change
        // the prior operator, accepted state, or a shared replay workspace.
        let mut faces = vec![Face::default(); self.links.len()];
        let build = |(link, f): (&Link, &mut Face)| -> Result<()> {
            let (i, j, d) = link.indices();
            let half = |p: usize| {
                half_resistance(
                    d,
                    self.grid.dx[p % nx],
                    self.grid.dy[p / nx % ny],
                    if self.amt_hmk && d < 2 {
                        0.5 * (self.height[i] + self.height[j])
                    } else {
                        self.height[p]
                    },
                    k[3 * p + d],
                )
            };
            let (a, b) = (half(i), half(j));
            let width = match d {
                0 => self.grid.dy[i / nx % ny],
                1 => self.grid.dx[i % nx],
                _ => self.area[i],
            };
            let mut r = a + b;
            let mut m = 1.;
            let mut dw = 0.;
            if let Some(id) = link.wall() {
                let v = self.grid.barriers[id].2;
                if v == 0. {
                    // A sealed HFB is a fixed no-flow face, including on K
                    // updates. Its conductance and sensitivities stay zero.
                    *f = Face::default();
                    return Ok(());
                }
                if v > 0. {
                    let w = 2. / (v * (self.height[i] + self.height[j]));
                    r += w;
                    dw = w / r / v;
                } else {
                    m = -v;
                    dw = 1. / v;
                }
            }
            let c = m * width / r;
            ensure!(c > 0. && c.is_finite(), "invalid conductivity on face");
            let dk = [c * (a / r) / k[3 * i + d], c * (b / r) / k[3 * j + d]];
            let dw = c * dw;
            ensure!(
                dk.iter().all(|v| v.is_finite()) && dw.is_finite(),
                "invalid face derivative"
            );
            *f = Face { c, dk, dw };
            Ok(())
        };
        if faces.len() >= 65536 && self.pool.current_num_threads() > 1 {
            self.pool.install(|| {
                self.links
                    .par_iter()
                    .zip(&mut faces)
                    .with_min_len(8192)
                    .try_for_each(build)
            })?;
        } else {
            self.links.iter().zip(&mut faces).try_for_each(build)?;
        }
        self.faces = Arc::new(faces);
        self.confined = Arc::default();
        self.mg.invalidate();
        self.k = Arc::new(k);
        self.accepted = None;
        self.step = None;
        self.revision += 1;
        Ok(())
    }
    fn validate(&self, s: &Step, o: Controls) -> Result<()> {
        let n = self.size();
        ensure!(
            s.dt >= 0. && s.dt.is_finite() && s.convertible.len() == n,
            "invalid step"
        );
        ensure!(
            o.ims
                .is_none_or(|v| v[..3].iter().all(|x| x.is_finite() && *x > 0.)
                    && (0.0..=4.0).contains(&v[3])
                    && v[3].fract() == 0.)
                && o.max_outer > 0
                && o.max_linear > 0
                && o.restart > 0
                && o.restart <= 256
                && [o.relative, o.absolute, o.head_tol, o.linear_tol]
                    .iter()
                    .all(|v| *v > 0. && v.is_finite())
                && o.linear_tol < 1.
                && o.forward_tol.is_none_or(|tol| tol > 0. && tol < 1.)
                && o.polish_fraction > 0.
                && o.polish_fraction <= 1.,
            "invalid tolerances or iteration limits"
        );
        for x in [
            &s.initial,
            &s.fixed,
            &s.source,
            &s.ghb,
            &s.ghb_head,
            &s.previous,
            &s.ss,
            &s.sy,
        ] {
            ensure!(
                x.len() == n && x.iter().all(|v| v.is_finite()),
                "invalid step field"
            );
        }
        for i in 0..n {
            let bot = self.grid.interfaces[i + self.grid.shape[1] * self.grid.shape[2]];
            let status = self.grid.status[i];
            ensure!(
                s.ghb[i] >= 0.
                    && s.ss[i] >= 0.
                    && (0.0..=1.).contains(&s.sy[i])
                    && (0..=1).contains(&s.convertible[i]),
                "invalid storage or boundary"
            );
            ensure!(status > 0 || s.source[i] == 0., "inactive source");
            ensure!(
                status <= 0
                    || s.initial[i].abs() < 1e20 && (s.dt == 0. || s.previous[i].abs() < 1e20),
                "invalid active head"
            );
            ensure!(
                status != 2 || s.fixed[i].abs() < 1e20,
                "invalid prescribed head"
            );
            ensure!(
                s.ghb[i] == 0.
                    || s.ghb_head[i].abs() < 1e20 && (s.ghb[i] * s.ghb_head[i]).is_finite(),
                "invalid GHB head"
            );
            ensure!(status == 1 || s.ghb[i] == 0., "invalid GHB cell");
            ensure!(
                s.convertible[i] == 0
                    || ((status != 2 || s.fixed[i] >= bot)
                        && (s.ghb[i] == 0. || s.ghb_head[i] >= bot)),
                "convertible boundary below bottom"
            );
        }
        self.check_stresses(&s.stresses)?;
        s.streams.validate(&self.grid.status)?;
        crate::uzf::validate_uzf_inputs(&s.uzf, self.size())?;
        crate::lake::validate_lak_inputs(&s.lak, self.size())
    }
    pub fn check_stresses(&self, stresses: &[Stress]) -> Result<()> {
        let n = self.size();
        for t in stresses {
            let [c, a, b, f] = t.values;
            ensure!(
                t.cell < n
                    && self.grid.status[t.cell] == 1
                    && t.kind < 4
                    && (t.kind == 3 || c == 0. || (a.abs() < 1e20 && b.abs() < 1e20))
                    && t.values.iter().all(|v| v.is_finite())
                    && c >= 0.,
                "invalid stress"
            );
            ensure!(
                match t.kind {
                    1 => a >= b,
                    2 => b > a,
                    3 =>
                        b >= 0.
                            && f.is_finite()
                            && t.knots
                                .iter()
                                .all(|&(x, y)| x > 0. && x < 1. && y.is_finite())
                            && t.knots.windows(2).all(|pair| pair[0].0 < pair[1].0),
                    _ => true,
                },
                "invalid stress thresholds"
            );
        }
        Ok(())
    }

    // Compute the two time-level slopes from the same accepted head and
    // previous storage datum in forward, tangent and adjoint calculations.
    // Inlining lets each caller discard the terms it does not consume.
    #[inline]
    pub(crate) fn storage_terms(&self, a: &State, s: &Step, i: usize) -> (f64, f64, [f64; 3]) {
        if s.dt == 0. {
            return (0., 0., [0.; 3]);
        }
        let h = a.head[i];
        let t = self.height[i];
        let bot = self.grid.interfaces[i + self.grid.shape[1] * self.grid.shape[2]];
        let (v, d) = a.sat.get(i).copied().unwrap_or((1., 0.));
        let prev = s.previous[i];
        let prior = s.previous_low.get(i).copied().unwrap_or_default();
        let (old, ds) = sat(t, 0., (prev - bot) + prior, s.convertible[i] != 0);
        let fac = self.area[i] * t / s.dt;
        let change = (h - prev) + (a.tail(i) - prior);
        let elastic = fac * (v * change + (v - old) * (prev - bot + prior - 0.5 * t * (v + old)));
        let gravity = fac * (v - old);
        let slope =
            |x: f64, w: f64, g: f64| fac * (s.ss[i] * (w + g * (x - bot - t * w)) + s.sy[i] * g);
        let uptake = elastic * s.ss[i] + gravity * s.sy[i];
        (
            uptake,
            slope(h, v, d),
            [-slope(prev, old, ds), elastic, gravity],
        )
    }

    fn evaluate(&self, s: &Step, h: Field) -> Result<State> {
        self.evaluate_parts(s, h, Vec::new())
    }

    fn evaluate_parts(&self, s: &Step, h: Field, low: Field) -> Result<State> {
        let n = self.size();
        ensure!(
            h.iter().all(|v| v.is_finite() && v.abs() < 1e20),
            "invalid head"
        );
        let convertible = s.convertible.contains(&1);
        // Confined saturation and face derivatives are constants.
        // Keep the full physical residual and flux on every trial.
        let mut a = State {
            head: h,
            head_low: low,
            residual: vec![0.; n],
            storage: vec![0.; n],
            flux: vec![0.; self.faces.len()],
            route: Route::default(),
            uzf: Vec::new(),
            lak: Vec::new(),
            moved: Vec::new(),
            stress: vec![],
            physical: 0.,
            relative: 0.,
            head_rms: 0.,
            worst: 0.,
            signed: 0.,
            sat: if convertible {
                vec![(1., 0.); n]
            } else {
                vec![]
            },
            diag: vec![0.; n],
            dry_rows: Vec::new(),
            linear_faces: if convertible {
                Vec::with_capacity(self.faces.len())
            } else {
                Vec::new()
            },
        };
        let mut throughput = 0.;
        for i in 0..n {
            let status = self.grid.status[i];
            if status <= 0 {
                continue;
            }
            let h = a.head[i];
            if convertible {
                let bot = self.grid.interfaces[i + self.grid.shape[1] * self.grid.shape[2]];
                let depth = (h - bot) + a.tail(i);
                a.sat[i] = sat(self.height[i], 0., depth, s.convertible[i] != 0);
            }
            a.residual[i] = -s.source[i];
            if status == 2 {
                continue;
            }
            let q = s.ghb[i] * ((h - s.ghb_head[i]) + a.tail(i));
            a.diag[i] = s.ghb[i];
            a.residual[i] += q;
            throughput += s.source[i].abs() + q.abs();
            if s.dt > 0. {
                let (uptake, slope, _) = self.storage_terms(&a, s, i);
                a.storage[i] = uptake;
                a.residual[i] += uptake;
                a.diag[i] += slope;
                throughput += uptake.abs();
            }
        }
        for t in &s.stresses {
            let i = t.cell;
            let (q, d) = if a.head_low.is_empty() || t.kind == 2 {
                let (q, d, _) = t.eval_paired(a.head[i], a.tail(i));
                (q, d)
            } else {
                // Only steady drain switches support compensated heads.
                debug_assert_eq!(t.kind, 0);
                let rise = (a.head[i] - t.values[1]) + a.head_low[i];
                if rise > 0. {
                    (t.values[0] * rise, t.values[0])
                } else {
                    (0., 0.)
                }
            };
            a.stress.push(q);
            a.residual[i] += q;
            a.diag[i] += d;
            throughput += q.abs();
        }
        crate::mover::evaluate(&self.pool, &self.grid.status, s, &mut a)?;
        for r in &a.route.reaches {
            if let Some(i) = r.cell {
                a.residual[i] += r.gain;
                throughput += r.gain.abs();
            }
        }
        for (u, out) in s.uzf.iter().zip(&a.uzf) {
            for k in 0..u.config.cell.len() {
                let c = u.config.cell[k];
                if self.grid.status[c] == 1 {
                    a.residual[c] += out.outflow_gw[k];
                    a.diag[c] += out.local_slope[k];
                    throughput += out.outflow_gw[k].abs();
                }
            }
        }
        for out in &a.lak {
            for j in 0..out.outflow_gw.len() {
                let c = out.conn_cell[j];
                if self.grid.status[c] == 1 {
                    a.residual[c] += out.outflow_gw[j];
                    throughput += out.outflow_gw[j].abs();
                }
            }
            for (k, &c) in out.conn_cell.iter().enumerate() {
                if self.grid.status[c] == 1 {
                    a.diag[c] += out.tangent_diag[k];
                }
            }
        }
        let mut scale = a.diag.clone();
        for r in &a.route.reaches {
            if let Some(i) = r.cell {
                scale[i] += r.dgain[0];
            }
        }
        for (e, (link, f)) in self.links.iter().zip(self.faces.iter()).enumerate() {
            let (i, j, axis) = link.indices();
            let mut diff = a.head[i] - a.head[j];
            if !a.head_low.is_empty() {
                diff += a.head_low[i] - a.head_low[j];
            }
            let c = if !convertible {
                f.c
            } else {
                let left = diff > 0. || (diff == 0. && axis == 1);
                let (v, d) = if axis == 2 {
                    (1., 0.)
                } else {
                    a.sat[if left { i } else { j }]
                };
                let c = f.c * v;
                let extra = f.c * d * diff;
                a.linear_faces.push(LinearFace {
                    rows: [self.slots[i] as u32, self.slots[j] as u32],
                    slope: [
                        c + if left { extra } else { 0. },
                        -c + if left { 0. } else { extra },
                    ],
                });
                c
            };
            let q = c * diff;
            a.flux[e] = q;
            a.residual[i] += q;
            a.residual[j] -= q;
            scale[i] += c;
            scale[j] += c;
            if self.grid.status[i] != self.grid.status[j] {
                throughput += q.abs();
            }
        }
        let count = self.rows().max(1) as f64;
        for &i in self.ids.iter() {
            let r = a.residual[i];
            a.signed += r;
            a.relative += r.abs();
            a.physical += r * r;
            a.worst = a.worst.max(r.abs());
            if r != 0. {
                a.head_rms += (r / scale[i]).powi(2);
            }
        }
        a.physical = (a.physical / count).sqrt();
        a.head_rms = (a.head_rms / count).sqrt();
        a.relative /= throughput.max(f64::MIN_POSITIVE);
        ensure!(
            a.physical.is_finite() && throughput.is_finite(),
            "non-finite water balance"
        );
        Ok(a)
    }
    fn anchors(&self, a: &State) -> Field {
        let mut anchors: Field = self.ids.iter().map(|&i| a.diag[i].max(0.)).collect();
        for r in &a.route.reaches {
            if let Some(i) = r.cell {
                anchors[self.slots[i]] += r.dgain[0].max(0.);
            }
        }
        anchors
    }
    fn prepare(&mut self, a: &State, check: bool, current_plane: bool) -> Result<()> {
        let anchors = self.anchors(a);
        if check {
            ensure!(self.ungrounded_cells(a, &anchors).is_empty(), UNGROUNDED);
        }
        self.prepare_inverse(a, anchors, current_plane)
    }
    fn prepare_inverse(
        &mut self,
        a: &State,
        mut anchors: Field,
        current_plane: bool,
    ) -> Result<()> {
        // Only convertible faces have head-dependent slopes. Confined
        // FGMRES can reuse edges even when storage, stresses or streams
        // change the anchors. Restore can switch between these regimes.
        if current_plane && !a.linear_faces.is_empty() {
            // Give only the inverse a unit diagonal on certified null rows.
            // Keep the physical action unchanged in both directions.
            for &i in &a.dry_rows {
                anchors[self.slots[i]] = 1.;
            }
            let edges = self.links.iter().zip(&a.linear_faces).map(|(link, face)| {
                let (i, j, d) = link.indices();
                (
                    self.slots[i],
                    self.slots[j],
                    d,
                    face.slope[0],
                    -face.slope[1],
                )
            });
            let mg = &mut self.mg;
            return self.pool.install(|| mg.prepare_plane(anchors, edges));
        }
        let head_dependent = self.mg.lines() && !a.linear_faces.is_empty();
        if head_dependent {
            // Include the upstream Newton derivative on the donor diagonal.
            // Check grounding above before adding these numerical restraints.
            for face in &a.linear_faces {
                let [l, r] = face.slope;
                let c = l.min(-r).max(0.);
                for (slot, extra) in face.rows.into_iter().zip([l - c, -r - c]) {
                    if let Some(d) = anchors.get_mut(slot as usize) {
                        *d += extra.max(0.);
                    }
                }
            }
        }
        let edges = self
            .links
            .iter()
            .zip(self.faces.iter())
            .enumerate()
            .map(|(e, (link, f))| {
                let (i, j, d) = link.indices();
                let c = if head_dependent {
                    // Upwind saturation changes only the donor slope.
                    let [l, r] = a.face_slope(e, f.c);
                    l.min(-r).max(0.)
                } else {
                    f.c
                };
                (self.slots[i], self.slots[j], d, c, link.long)
            });
        self.mg.prepare(anchors, edges, head_dependent)
    }
    /// Use the current physical faces, including full vertical conductance
    /// through dry cells and pass-through layers. Return full grid indices.
    fn ungrounded_cells(&self, a: &State, anchors: &[f64]) -> Vec<usize> {
        if anchors.iter().all(|&v| v > 0.) {
            return Vec::new();
        }
        let (labels, mut ok) = self.components(a);
        for (i, &v) in anchors.iter().enumerate() {
            if v > 0. {
                ok[labels[i]] = true;
            }
        }
        for &i in &a.dry_rows {
            ok[labels[self.slots[i]]] = true;
        }
        let mut floating = Vec::new();
        for (i, group) in labels.into_iter().enumerate() {
            if !ok[group] {
                floating.push(self.ids[i]);
            }
        }
        floating
    }

    // Label the current positive-conductance graph in packed free-row order.
    // A saturated neighbour can connect a dry cell, while two dry cells
    // need not share a datum. Only positive links to CHD fix a component.
    fn components(&self, a: &State) -> (Vec<usize>, Vec<bool>) {
        let n = self.rows();
        let mut labels: Vec<usize> = (0..n).collect();
        let mut fixed = vec![false; n];
        fn root(p: &mut [usize], mut i: usize) -> usize {
            while i != p[i] {
                p[i] = p[p[i]];
                i = p[i];
            }
            i
        }
        for (e, (link, f)) in self.links.iter().zip(self.faces.iter()).enumerate() {
            let [i, j] = link.cells.map(|p| self.slots[p as usize]);
            let [l, r] = a.face_slope(e, f.c);
            if l.min(-r) > 0. {
                if i < n && j < n {
                    let l = root(&mut labels, i);
                    let r = root(&mut labels, j);
                    labels[l] = r;
                } else if i.min(j) < n {
                    fixed[i.min(j)] = true;
                }
            }
        }
        let mut prescribed = vec![false; n];
        for (i, touches_chd) in fixed.into_iter().enumerate() {
            let group = root(&mut labels, i);
            labels[i] = group;
            prescribed[group] |= touches_chd;
        }
        (labels, prescribed)
    }
    pub(crate) fn linear(
        &mut self,
        a: &State,
        b: &[f64],
        transpose: bool,
        tol: f64,
    ) -> Result<Solution> {
        self.linear_controlled(a, b, transpose, tol, None)
    }

    fn linear_controlled(
        &mut self,
        a: &State,
        b: &[f64],
        transpose: bool,
        tol: f64,
        ims: Option<[f64; 4]>,
    ) -> Result<Solution> {
        let opts = self.opts;
        // Avoid retaining two sets of derivatives after a regime switch.
        // A replay using the old regime can still hold its own reference.
        if (self.symmetric || !a.sat.is_empty()) && self.confined.get().is_some() {
            self.confined = Arc::default();
        }
        if self.symmetric {
            return self
                .pool
                .install(|| self.mg.pcg_controlled(b, tol, opts.max_linear, ims));
        }
        // Allocate a row index only when it can be used by a threaded
        // nonsymmetric solve. The immutable topology is shared by replays.
        let incidence = (self.ids.len() >= 65536
            && self.pool.current_num_threads() > 1
            && self.links.len() <= u32::MAX as usize)
            .then(|| {
                self.incidence.get_or_init(|| {
                    let mut rows: Vec<_> = (0..self.ids.len())
                        .map(|_| Incident {
                            incoming: [u32::MAX; 3],
                            outgoing: [u32::MAX; 3],
                        })
                        .collect();
                    for (e, link) in self.links.iter().enumerate() {
                        let (i, j, d) = link.indices();
                        if let Some(r) = rows.get_mut(self.slots[i]) {
                            r.outgoing[d] = e as u32;
                        }
                        if let Some(r) = rows.get_mut(self.slots[j]) {
                            r.incoming[2 - d] = e as u32;
                        }
                    }
                    rows
                })
            });
        // Confined face derivatives depend on K and topology only. Build
        // once on the first FGMRES action, including adjoint-only replays.
        let faces = if a.sat.is_empty() {
            self.confined.get_or_init(|| {
                self.links
                    .iter()
                    .zip(self.faces.iter())
                    .map(|(link, f)| LinearFace {
                        rows: link.cells.map(|cell| self.slots[cell as usize] as u32),
                        slope: [f.c, -f.c],
                    })
                    .collect()
            })
        } else {
            &a.linear_faces
        };
        let mg = &mut self.mg;
        let (ids, slots) = (&self.ids, &self.slots);
        debug_assert_eq!(faces.len(), self.faces.len());
        self.pool.install(|| {
            fgmres(mg, b, tol, opts.max_linear, opts.restart, ims, |x, y| {
                if let Some(rows) = incidence {
                    y.par_iter_mut()
                        .enumerate()
                        .with_min_len(4096)
                        .for_each(|(p, out)| {
                            *out = rows[p].action(faces, x, x[p], a.diag[ids[p]] * x[p], transpose);
                        });
                    a.route.action(slots, x, y, transpose);
                    apply_surface_cross(a, slots, x, y, transpose);
                    return;
                }
                for (p, &i) in ids.iter().enumerate() {
                    y[p] = a.diag[i] * x[p];
                }
                for face in faces {
                    let [i, j] = face.rows.map(|x| x as usize);
                    let sl = face.slope;
                    let xi = x.get(i).copied().unwrap_or_default();
                    let xj = x.get(j).copied().unwrap_or_default();
                    if transpose {
                        if i < y.len() {
                            y[i] += sl[0] * (xi - xj);
                        }
                        if j < y.len() {
                            y[j] += sl[1] * (xi - xj);
                        }
                    } else {
                        let q = sl[0] * xi + sl[1] * xj;
                        if i < y.len() {
                            y[i] += q;
                        }
                        if j < y.len() {
                            y[j] -= q;
                        }
                    }
                }
                a.route.action(slots, x, y, transpose);
                apply_surface_cross(a, slots, x, y, transpose);
            })
        })
    }
    fn dry_seed(&self, s: &Step, i: usize) -> Option<f64> {
        let bottom = self.grid.interfaces[i + self.grid.shape[1] * self.grid.shape[2]];
        (self.grid.status[i] == 1
            && s.convertible[i] != 0
            && s.source[i] > 0.
            && s.initial[i] <= bottom + SATURATION_EPS * self.height[i])
            .then(|| bottom + 0.01 * self.height[i])
    }
    fn initial_state(
        &mut self,
        s: &Step,
        report: &mut Report,
        continuation: bool,
    ) -> Result<State> {
        let mut h = s.initial.clone();
        for (i, head) in h.iter_mut().enumerate() {
            match self.grid.status[i] {
                2 => *head = s.fixed[i],
                1 => {
                    if let Some(seed) = self.dry_seed(s, i) {
                        report.dry_source_cells += 1;
                        if s.dt == 0. {
                            *head = seed;
                            report.seeded_cells += 1;
                        }
                    }
                }
                _ => *head = 0.,
            }
        }
        let mut low = s.previous_low.clone();
        for (i, value) in low.iter_mut().enumerate() {
            if self.grid.status[i] != 1 || h[i] != s.previous[i] {
                *value = 0.;
            }
        }
        let mut a = self.evaluate_parts(s, h, low)?;
        if continuation && !self.accepted_step(&a) {
            if s.stresses.is_empty() {
                self.dry_datum(s, &mut a)?;
            }
            Continuation::open_inflow_drains(s, &mut a);
            ensure!(
                self.ungrounded_cells(&a, &self.anchors(&a)).is_empty(),
                UNGROUNDED
            );
            // The shifted operator is assembled only after the physical
            // test. A zero original residual never activates a drain.
            return Ok(a);
        }
        // Just above the bottom the smoothed yield slope can be arbitrarily
        // small. Predict a bounded rise for recharging cells before forming
        // the first Jacobian. Leave the storage datum and any user-supplied
        // starting guess distinct from the previous head untouched.
        if s.dt > 0. && report.dry_source_cells > 0 && !self.accepted_step(&a) {
            for &i in self.ids.iter() {
                if s.sy[i] <= 0. || a.residual[i] >= 0. || s.initial[i] != s.previous[i] {
                    continue;
                }
                let bottom = self.grid.interfaces[i + self.grid.shape[1] * self.grid.shape[2]];
                if s.initial[i] > bottom && self.dry_seed(s, i).is_some() {
                    let rise = s.source[i] * s.dt / (self.area[i] * s.sy[i]);
                    let seed = bottom + rise.min(0.01 * self.height[i]);
                    if seed > a.head[i] {
                        a.head[i] = seed;
                        if let Some(low) = a.head_low.get_mut(i) {
                            *low = 0.;
                        }
                        report.seeded_cells += 1;
                    }
                }
            }
            if report.seeded_cells > 0 {
                a = self.evaluate_parts(s, a.head, a.head_low)?;
            }
        }
        let anchors = self.anchors(&a);
        let floating = self.ungrounded_cells(&a, &anchors);
        if floating.is_empty() {
            self.prepare_inverse(&a, anchors, false)?;
            return Ok(a);
        }

        // A seed may open a face to another component, so recheck
        // the entire graph before the first Newton step, even at equilibrium.
        ensure!(s.dt > 0. && report.dry_source_cells > 0, UNGROUNDED);
        let before = report.seeded_cells;
        for &i in &floating {
            if let Some(seed) = self.dry_seed(s, i) {
                a.head[i] = seed;
                if let Some(low) = a.head_low.get_mut(i) {
                    *low = 0.;
                }
                report.seeded_cells += 1;
            }
        }
        if report.seeded_cells > before {
            a = self.evaluate_parts(s, a.head, a.head_low)?;
        }
        // A dry neighbour with its own restraint can be the only way
        // to open a lateral face into a still-floating component.
        let anchors = self.anchors(&a);
        let remaining = self.ungrounded_cells(&a, &anchors);
        if remaining.is_empty() {
            self.prepare_inverse(&a, anchors, false)?;
            return Ok(a);
        }
        let mut disconnected = vec![false; self.size()];
        for i in remaining {
            disconnected[i] = true;
        }
        let before = report.seeded_cells;
        for (link, face) in self.links.iter().zip(self.faces.iter()) {
            let (i, j, axis) = link.indices();
            if axis == 2 || face.c == 0. || disconnected[i] == disconnected[j] {
                continue;
            }
            let (dry, neighbour) = if disconnected[i] { (i, j) } else { (j, i) };
            if let Some(seed) = self.dry_seed(s, neighbour) {
                if seed > a.head[neighbour] && seed > a.head[dry] {
                    a.head[neighbour] = seed;
                    if let Some(low) = a.head_low.get_mut(neighbour) {
                        *low = 0.;
                    }
                    report.seeded_cells += 1;
                }
            }
        }
        ensure!(report.seeded_cells > before, UNGROUNDED);
        let seeded = self.evaluate_parts(s, a.head, a.head_low)?;
        self.prepare(&seeded, true, false)?;
        Ok(seeded)
    }
    fn accepted_step(&self, state: &State) -> bool {
        (state.physical <= self.opts.absolute || state.relative <= self.opts.relative)
            && state.head_rms <= self.opts.head_tol
    }
    fn trial_improves(&self, s: &Step, a: &State, candidate: &State, polishing: bool) -> bool {
        if self.opts.ims.is_some()
            && polishing
            && self.accepted_step(candidate)
            && self.local_balance_valid(s, candidate, self.opts)
        {
            return true;
        }
        if !polishing || self.opts.ims.is_some() {
            return candidate.physical < a.physical;
        }
        // A stiff boundary can round in either direction. During polishing
        // a globally and locally closed trial also improves an open row,
        // even if the global RMS increases within the existing limits.
        self.accepted_step(candidate)
            && (candidate.physical < a.physical
                || (self.local_balance_valid(s, candidate, self.opts)
                    && !self.local_balance_valid(s, a, self.opts)))
    }

    // A rising water table can release moisture faster than the saturated
    // storage gain. A negative local slope then points Newton downhill in
    // head even when recharge exceeds discharge. If backtracking stalls,
    // search above the current head in just those rows, preserving other
    // basins and the committed waves. This is a trial direction only.
    fn wetting_trial(
        &self,
        s: &Step,
        a: &State,
        direction: &[f64],
        report: &mut Report,
    ) -> Option<State> {
        let mut rows = Vec::new();
        for u in &s.uzf {
            for (k, &i) in u.config.cell.iter().enumerate() {
                let top = u.config.celtop[k];
                if self.grid.status[i] == 1
                    && a.diag[i] < 0.
                    && a.residual[i] < 0.
                    && direction[self.slots[i]] < 0.
                    && a.head[i] < top
                {
                    rows.push((i, a.head[i], top));
                }
            }
        }
        if rows.is_empty() {
            return None;
        }
        let mut trial = a.head.clone();
        for &(i, _, top) in &rows {
            trial[i] = top;
        }
        for _ in 0..10 {
            report.trials += 1;
            let candidate = self.evaluate(s, trial).ok()?;
            if self.trial_improves(s, a, &candidate, false) {
                return Some(candidate);
            }
            trial = candidate.head;
            for (i, lo, hi) in &mut rows {
                if candidate.residual[*i] > 0. {
                    *hi = trial[*i];
                } else {
                    *lo = trial[*i];
                }
                trial[*i] = 0.5 * (*lo + *hi);
            }
        }
        None
    }

    fn line_search(
        &self,
        s: &Step,
        a: &State,
        direction: &[f64],
        report: &mut Report,
        continuation: Option<&Continuation>,
    ) -> Option<State> {
        let polishing = self.accepted_step(a);
        let mut length = 1.;
        if let Some(plan) = continuation {
            let maximum = direction.iter().map(|v| v.abs()).fold(0., f64::max);
            if maximum > plan.cap {
                length = plan.cap / maximum;
            }
        }
        for attempt in 0..28 {
            if attempt == 4 && !polishing && s.dt > 0. && !s.uzf.is_empty() {
                if let Some(candidate) = self.wetting_trial(s, a, direction, report) {
                    return Some(candidate);
                }
            }
            let mut trial = a.head.clone();
            let mut low = a.head_low.clone();
            let mut draining = Vec::new();
            for (&i, &x) in self.ids.iter().zip(direction) {
                if low.is_empty() {
                    trial[i] += length * x;
                } else {
                    // Backtracking lengths are powers of two unless capped.
                    // Keep both the multiplication and summation errors.
                    let update = length * x;
                    let product_error = length.mul_add(x, -update);
                    let (high, error) = continuation::two_sum(a.head[i], update);
                    (trial[i], low[i]) =
                        continuation::two_sum(high, error + (low[i] + product_error));
                }
                // An initially wet, unforced, steady plane cell below
                // bottom cannot export water. Incoming wet flow can only
                // decrease as its trial head rises to bottom. Use that
                // endpoint in either precision. Continuation excludes
                // storage, vertical faces and drains below bottom. This is
                // a trial only, subject to the full residual and line search.
                if continuation.is_some() && s.source[i] == 0. && s.ghb[i] == 0. {
                    let bottom = self.grid.interfaces[self.size() + i];
                    let depth = (trial[i] - bottom) + low.get(i).copied().unwrap_or(0.);
                    if (s.initial[i] > bottom || s.stresses.is_empty()) && depth < 0. {
                        trial[i] = bottom;
                        if !low.is_empty() {
                            low[i] = 0.;
                        }
                    } else if !low.is_empty()
                        && s.initial[i] > bottom
                        && x < 0.
                        && depth > 0.
                        && depth < self.height[i] * SATURATION_EPS
                    {
                        draining.push(i);
                    }
                }
                // A dry plane cell under positive recharge cannot discharge
                // through a dry upstream face or an above-bottom drain.
                // Dampen just this trial, then evaluate the full equations.
                if continuation.is_some() && s.source[i] > 0. && s.ghb[i] == 0. {
                    let bottom = self.grid.interfaces[self.size() + i];
                    if low.is_empty() {
                        if trial[i] <= bottom && a.head[i] > bottom {
                            trial[i] = bottom + 0.1 * (a.head[i] - bottom);
                            if trial[i] == bottom {
                                trial[i] = a.head[i];
                            }
                        }
                    } else {
                        let old = (a.head[i] - bottom) + a.head_low[i];
                        if (trial[i] - bottom) + low[i] <= 0. && old > 0. {
                            (trial[i], low[i]) = continuation::two_sum(bottom, 0.1 * old);
                        }
                    }
                }
            }
            // Read a single immutable trial when classifying neighbours.
            // Only an exact dry row and column can qualify for dry_datum.
            let mut ready = 0;
            for index in 0..draining.len() {
                let i = draining[index];
                if self.perched_endpoint(s, i, &trial, &low) {
                    draining[ready] = i;
                    ready += 1;
                }
            }
            for &i in &draining[..ready] {
                trial[i] = self.grid.interfaces[self.size() + i];
                low[i] = 0.;
            }
            report.trials += 1;
            if let Ok(candidate) = self.evaluate_parts(s, trial, low) {
                if self.trial_improves(s, a, &candidate, polishing) {
                    return Some(candidate);
                }
            }
            length *= 0.5;
        }
        None
    }
    // A tiny positive face or storage slope can pass grounding yet give
    // an unusably large Newton correction. Only retry upward corrections
    // in the saturation transition with a local deficit. The old 1% seed
    // is an upper bound: at low inflow it too may require backtracking.
    fn retry_dry_sources(
        &self,
        s: &Step,
        a: &State,
        mut direction: Field,
        report: &mut Report,
    ) -> Option<State> {
        let mut count = 0;
        for (&i, x) in self.ids.iter().zip(&mut direction) {
            let bottom = self.grid.interfaces[i + self.grid.shape[1] * self.grid.shape[2]];
            if *x > 0. && a.residual[i] < 0. && a.head[i] == s.initial[i] && a.head[i] > bottom {
                if let Some(seed) = self.dry_seed(s, i) {
                    *x = x.min(seed - a.head[i]);
                    count += 1;
                    continue;
                }
            }
            *x = 0.;
        }
        if count == 0 {
            return None;
        }
        let candidate = self.line_search(s, a, &direction, report, None)?;
        report.stalled_seeds = count;
        report.seeded_cells += count;
        Some(candidate)
    }
    fn trial(&mut self, s: &Step, paired: bool) -> Result<(State, Report)> {
        let opts = self.opts;
        let mut report = Report {
            ims_check: None,
            outer: 0,
            iterations: 0,
            relative: 0.,
            pcg: self.symmetric,
            forward_tol: opts
                .forward_tol
                .unwrap_or(
                    opts.linear_tol
                        .max(if self.symmetric { 1e-8 } else { 1e-6 }),
                ),
            vertical_lines: self.mg.lines(),
            trials: 0,
            dry_source_cells: 0,
            seeded_cells: 0,
            stalled_seeds: 0,
            shifted_corrections: 0,
            datum_corrections: 0,
            dry_zero_rows: 0,
            revision: self.revision + 1,
        };
        let continuation = Continuation::new(self, s);
        let mut routed = !s.streams.reaches.is_empty();
        for stress in &s.stresses {
            routed &= stress.kind == 2;
        }
        ensure!(
            !paired || (continuation.is_some() && !s.stresses.is_empty()) || routed,
            "compensated heads require a steady drain plane or stream grid with optional reducing wells"
        );
        ensure!(
            s.previous_low.is_empty()
                || (paired
                    && routed
                    && s.dt > 0.
                    && s.previous_low.len() == self.size()
                    && s.previous_low.iter().copied().all(f64::is_finite)),
            "invalid previous head remainder"
        );
        let mut a = self.initial_state(s, &mut report, continuation.is_some())?;
        if paired && a.head_low.is_empty() {
            a.head_low = vec![0.; self.size()];
        }
        let initial = a.physical;
        let mut shifted = false;
        for outer in 0..=opts.max_outer {
            let done = self.accepted_step(&a);
            // Continuation must leave an unshifted, physically grounded
            // operator at every accepted endpoint. All other paths retain
            // the first operator already prepared by initial_state.
            if let Some(plan) = &continuation {
                if done || a.physical <= 1e-10 * initial || a.relative <= opts.relative {
                    self.dry_datum(s, &mut a)?;
                    report.dry_zero_rows = a.dry_rows.len();
                }
                if done {
                    // Leave exactly the physical operator for sensitivities
                    // and checkpoints, including after a polishing failure.
                    self.prepare(&a, true, true)?;
                } else {
                    shifted = plan.shift(self, &mut a, initial);
                    report.shifted_corrections += usize::from(shifted);
                    self.prepare_inverse(&a, self.anchors(&a), true)?;
                }
            } else if outer != 0 && !self.symmetric {
                self.prepare(&a, done || (outer == 1 && report.stalled_seeds > 0), false)?;
            }
            // A global RMS can hide a locally unbalanced row. Polish before
            // the independent audit, unless floating point has stalled.
            let locally_balanced = !done || self.local_balance_valid(s, &a, opts);
            if opts.ims.is_some() && a.worst == 0. {
                report.ims_check = Some((0., 0., 0., true, true));
                return Ok((a, report));
            }
            if opts.ims.is_none()
                && done
                && locally_balanced
                // As on the directed Vulkan graph, finish a shifted
                // correction on the unshifted operator. A loose regional
                // RMS allowance cannot certify the last trial on a weak
                // fixed-head path.
                && (!shifted || a.worst <= if s.stresses.is_empty() {
                    opts.absolute.min(Controls::default().absolute)
                } else {
                    opts.absolute
                } || (outer == opts.max_outer && !s.stresses.is_empty()))
                && (a.relative <= opts.relative * opts.polish_fraction
                    || a.worst <= opts.absolute
                    || outer == opts.max_outer)
            {
                return Ok((a, report));
            }
            if outer == opts.max_outer {
                break;
            }
            if opts.ims.is_none() && !locally_balanced && s.streams.reaches.is_empty() {
                if let Some(direction) = self.datum_correction(&a) {
                    if let Some(candidate) =
                        self.line_search(s, &a, &direction, &mut report, continuation.as_ref())
                    {
                        report.outer += 1;
                        report.datum_corrections += 1;
                        a = candidate;
                        continue;
                    }
                }
            }
            let b: Field = self.ids.iter().map(|&i| -a.residual[i]).collect();
            if done {
                shifted = false;
            }
            let mut dx = self.linear_controlled(&a, &b, false, report.forward_tol, opts.ims)?;
            for &i in &a.dry_rows {
                // A coarse correction may choose an arbitrary component of
                // the nullspace. This projection cannot change J dx.
                dx.x[self.slots[i]] = 0.;
            }
            report.relative = dx.relative;
            report.iterations += dx.it;
            report.outer += 1;
            let before = report.trials;
            if let Some(candidate) =
                self.line_search(s, &a, &dx.x, &mut report, continuation.as_ref())
            {
                if let (Some(config), Some((inc, res, passed))) = (opts.ims, dx.closing) {
                    let change = dx.x.iter().map(|x| x.abs()).fold(0., f64::max);
                    if passed && change <= config[0] && report.trials == before + 1 && !shifted {
                        let local = self.local_balance_valid(s, &candidate, opts);
                        report.ims_check = Some((
                            change,
                            inc,
                            res,
                            local,
                            self.accepted_step(&candidate) && local,
                        ));
                        self.prepare(&candidate, true, continuation.is_some())?;
                        return Ok((candidate, report));
                    }
                }
                a = candidate;
                continue;
            }
            if done && locally_balanced && opts.ims.is_none() {
                return Ok((a, report));
            }
            // At most one recovery, charged to the original Newton budget.
            if outer == 0 && s.dt > 0. && report.seeded_cells < report.dry_source_cells {
                if let Some(candidate) = self.retry_dry_sources(s, &a, dx.x, &mut report) {
                    a = candidate;
                    continue;
                }
            }
            return Err(format!(
                "Newton line search stalled at RMS {:.4e}, relative {:.4e}",
                a.physical, a.relative
            ));
        }
        Err(format!(
            "outer iteration limit, physical RMS {:.4e}",
            a.physical
        ))
    }
    pub fn solve(&mut self, s: Step, opts: Controls) -> Result<Report> {
        self.solve_parts(s, opts, false)
    }

    /// Compensated plane or stream solve. Read both head and head_low.
    pub fn solve_compensated(&mut self, s: Step, opts: Controls) -> Result<Report> {
        self.solve_parts(s, opts, true)
    }

    fn solve_parts(&mut self, s: Step, opts: Controls, paired: bool) -> Result<Report> {
        self.validate(&s, opts)?;
        ensure!(
            !(paired && (!s.uzf.is_empty() || !s.lak.is_empty() || !s.mvr.is_empty())),
            "compensated heads do not support UZF, LAK or MVR"
        );
        let surface = !s.uzf.is_empty() || !s.lak.is_empty() || !s.mvr.is_empty();
        let old = (self.opts, self.symmetric);
        self.opts = opts;
        self.symmetric = !opts.force_gmres
            && !s.convertible.contains(&1)
            && !self.has_long
            && s.streams.reaches.is_empty()
            && s.uzf.is_empty()
            && s.lak.is_empty()
            && s.stresses.is_empty();
        match self.trial(&s, paired) {
            Ok((a, report)) => {
                self.uzf_lak_active = surface;
                self.accepted = Some(a);
                self.step = Some(Arc::new(s));
                self.revision = report.revision;
                Ok(report)
            }
            Err(e) => {
                if !paired && surface {
                    if let Some((a, report, s_ok)) = self.retry_surface_guesses(&s) {
                        self.accepted = Some(a);
                        self.uzf_lak_active = true;
                        self.step = Some(Arc::new(s_ok));
                        self.revision = report.revision;
                        return Ok(report);
                    }
                }
                (self.opts, self.symmetric) = old;
                if let Some(a) = self.accepted.take() {
                    let current_plane = self
                        .step
                        .as_ref()
                        .is_some_and(|step| Continuation::eligible(self, step));
                    let outcome = self.prepare(&a, false, current_plane);
                    self.accepted = Some(a);
                    outcome?;
                }
                Err(e)
            }
        }
    }
    fn retry_surface_guesses(&mut self, s: &Step) -> Option<(State, Report, Step)> {
        self.symmetric = false;
        let n = self.size();
        let mut guesses = Vec::new();
        for alpha in [0.25_f64, 0.5, 1.0] {
            let mut g = s.initial.clone();
            for u in &s.uzf {
                for (k, &c) in u.config.cell.iter().enumerate() {
                    if c < n {
                        g[c] += alpha * (u.config.celtop[k] - g[c]);
                    }
                }
            }
            for l in &s.lak {
                for (j, &c) in l.config.conn_cell.iter().enumerate() {
                    if c < n {
                        let stage = l.stage[l.config.conn_lake[j]];
                        g[c] += alpha * (stage - g[c]);
                    }
                }
            }
            guesses.push(g);
        }
        if !s.uzf.is_empty() {
            let mut g_max = s.initial.clone();
            for u in &s.uzf {
                for (k, &c) in u.config.cell.iter().enumerate() {
                    if c < n {
                        g_max[c] = g_max[c].max(u.config.celtop[k]);
                    }
                }
            }
            guesses.push(g_max);
        }
        for g in guesses {
            let mut s_g = s.clone();
            s_g.initial = g;
            if let Ok((a, report)) = self.trial(&s_g, false) {
                return Some((a, report, s_g));
            }
        }
        None
    }
    pub fn faces(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.links.iter().map(Link::indices)
    }
}

pub struct Snapshot {
    accepted_worst: f64,
    // K allocations are unique to a model revision, except for its replay
    // workspaces. A weak reference identifies it without retaining stale K.
    operator: Weak<Field>,
    step: Arc<Step>,
    head: Field,
    head_low: Field,
    opts: Controls,
    symmetric: bool,
}
impl Snapshot {
    pub fn memory_bytes(&self) -> usize {
        self.head.len() * (9 * 8 + 4)
            + (self.head_low.len() + self.step.previous_low.len()) * 8
            + self.step.stresses.len() * std::mem::size_of::<Stress>()
            + self.step.streams.reaches.len() * std::mem::size_of::<crate::routing::Reach>()
    }
}
impl Model {
    pub fn checkpoint(&self) -> Result<Snapshot> {
        Ok(Snapshot {
            accepted_worst: self.state()?.worst,
            operator: Arc::downgrade(&self.k),
            head: self.state()?.head.clone(),
            head_low: self.state()?.head_low.clone(),
            step: self.step.clone().unwrap(),
            opts: self.opts,
            symmetric: self.symmetric,
        })
    }
    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        ensure!(
            s.operator.ptr_eq(&Arc::downgrade(&self.k)),
            "stale or unrelated checkpoint"
        );
        // Both the immutable step and the operator were validated on solve.
        // Recompute the residual and preconditioner for the restored heads.
        ensure!(s.head.len() == self.size(), "checkpoint mismatch");
        let mut a = self.evaluate_parts(&s.step, s.head.clone(), s.head_low.clone())?;
        let current_plane = Continuation::eligible(self, &s.step);
        if current_plane {
            self.dry_datum(&s.step, &mut a)?;
        }
        ensure!(
            // Private snapshots originate from accepted solves of this
            // operator. IMS closure needs the previous Newton increment,
            // so verify the recomputed residual against the saved state.
            if s.opts.ims.is_some() {
                a.worst.is_finite() && a.worst == s.accepted_worst
            } else {
                (a.physical <= s.opts.absolute || a.relative <= s.opts.relative)
                    && a.head_rms <= s.opts.head_tol
                    && self.local_balance_valid(&s.step, &a, s.opts)
            },
            "invalid checkpoint residual"
        );
        self.prepare(&a, true, current_plane)?;
        self.accepted = Some(a);
        self.uzf_lak_active =
            !s.step.uzf.is_empty() || !s.step.lak.is_empty() || !s.step.mvr.is_empty();
        self.step = Some(s.step.clone());
        self.opts = s.opts;
        self.symmetric = s.symmetric;
        self.revision += 1;
        Ok(())
    }
    pub fn log_k_gradient(&mut self, observations: &[(usize, f64, f64)]) -> Result<(f64, Field)> {
        ensure!(
            !self.uzf_lak_active,
            "UZF/LAK do not support adjoint gradients"
        );
        let a = self.state()?;
        let mut seed = vec![0.; self.size()];
        let mut cost = 0.;
        for &(i, target, weight) in observations {
            ensure!(
                i < self.size()
                    && self.grid.status[i] > 0
                    && target.is_finite()
                    && weight.is_finite()
                    && weight >= 0.,
                "invalid observation"
            );
            let r = (a.head[i] - target) * weight;
            seed[i] += r * weight;
            cost += 0.5 * r * r;
        }
        let action = self.action(
            &HashMap::from([("head".into(), seed)]),
            &["conductivity".into()],
            true,
        )?;
        let g: Vec<f64> = action.values["conductivity"]
            .as_chunks::<3>()
            .0
            .iter()
            .zip(self.k.as_chunks::<3>().0.iter())
            .zip(&self.grid.status)
            .map(|((v, k), &status)| {
                if status > 0 {
                    v[0] * k[0] + v[1] * k[1] + v[2] * k[2]
                } else {
                    0.
                }
            })
            .collect();
        ensure!(
            cost.is_finite() && g.iter().all(|x| x.is_finite()),
            "nonfinite log K objective"
        );
        Ok((cost, g))
    }
}

impl Model {
    /// Topology construction only. Coefficient refreshes are timed in the solve.
    pub fn hierarchy_setup_seconds(&self) -> f64 {
        self.mg.construction_seconds
    }

    /// New workspace for replay. Forward receipts and solver state stay intact.
    pub fn workspace(&self) -> Result<Self> {
        // Immutable geometry, K and accepted steps can be shared. Conductivity
        // updates replace only face coefficients. Krylov scratch is per workspace.
        Ok(Self {
            grid: Arc::clone(&self.grid),
            ids: Arc::clone(&self.ids),
            slots: Arc::clone(&self.slots),
            links: Arc::clone(&self.links),
            has_long: self.has_long,
            incidence: Arc::clone(&self.incidence),
            confined: Arc::clone(&self.confined),
            faces: Arc::clone(&self.faces),
            height: Arc::clone(&self.height),
            area: Arc::clone(&self.area),
            receivers: Arc::clone(&self.receivers),
            mg: Hierarchy::new((*self.ids).clone(), self.grid.shape),
            accepted: None,
            step: None,
            opts: Controls::default(),
            symmetric: false,
            uzf_lak_active: false,
            amt_hmk: self.amt_hmk,
            k: Arc::clone(&self.k),
            reference_k: Arc::clone(&self.k),
            pool: Arc::clone(&self.pool),
            revision: 1,
        })
    }
}

// Match the independent control-volume audit at the endpoint only.
// Internal faces cannot restrain a common shift of the whole component.
// In the absence of CHD, share its external tangent across the free rows.
impl Model {
    // Sum the equations within a component. Internal faces cancel and
    // only the external tangent restrains a uniform shift. Solve this
    // scalar mode before asking Krylov to resolve a near-null direction.
    // The ordinary line search re-evaluates all nonlinear physical terms.
    fn datum_correction(&self, a: &State) -> Option<Field> {
        let (labels, fixed) = self.components(a);
        let mut net = vec![0.; self.rows()];
        let mut slope = vec![0.; self.rows()];
        for (slot, &i) in self.ids.iter().enumerate() {
            let group = labels[slot];
            net[group] += a.residual[i];
            slope[group] += a.diag[i];
        }
        let mut direction = vec![0.; self.rows()];
        let mut changed = false;
        for (slot, group) in labels.into_iter().enumerate() {
            if !fixed[group] && slope[group] > 0. {
                let delta = -net[group] / slope[group];
                if delta.is_finite() && delta.abs() > self.opts.head_tol {
                    direction[slot] = delta;
                    changed = true;
                }
            }
        }
        changed.then_some(direction)
    }

    fn local_balance_valid(&self, s: &Step, a: &State, opts: Controls) -> bool {
        if a.worst == 0. {
            return true;
        }
        let (labels, prescribed) = self.components(a);
        let mut flow = vec![0.; self.size()];
        let mut roundoff = vec![0.; self.size()];
        let mut anchor = a.diag.clone();
        let mut count = vec![0usize; self.rows()];
        let mut shared = vec![0.; self.rows()];
        for &group in &labels {
            count[group] += 1;
        }
        for r in &a.route.reaches {
            if let Some(i) = r.cell {
                anchor[i] += r.dgain[0];
                flow[i] += r.gain.abs();
            }
        }
        for (u, out) in s.uzf.iter().zip(&a.uzf) {
            for (k, &q) in out.outflow_gw.iter().enumerate() {
                let c = u.config.cell[k];
                if self.grid.status[c] == 1 {
                    flow[c] += q.abs();
                }
            }
        }
        for out in &a.lak {
            for (j, &q) in out.outflow_gw.iter().enumerate() {
                let c = out.conn_cell[j];
                if self.grid.status[c] == 1 {
                    flow[c] += q.abs();
                }
            }
        }
        for (slot, &i) in self.ids.iter().enumerate() {
            let group = labels[slot];
            if !prescribed[group] {
                shared[group] += anchor[i] / count[group] as f64;
            }
            flow[i] += a.storage[i].abs()
                + s.source[i].abs()
                + (s.ghb[i] * ((a.head[i] - s.ghb_head[i]) + a.tail(i))).abs();
        }
        for (t, rate) in s.stresses.iter().zip(&a.stress) {
            flow[t.cell] += rate.abs();
        }
        for (e, link) in self.links.iter().enumerate() {
            let (i, j, _) = link.indices();
            let [left, right] = a.face_slope(e, self.faces[e].c);
            // The smaller slope is C. The donor alone has the extra
            // saturation derivative, which is not a head allowance.
            let c = left.min(-right);
            let q = a.flux[e].abs();
            if q != 0. {
                let loss = f64::EPSILON * (a.head[i].abs() + a.head[j].abs()) * c;
                roundoff[i] += loss;
                roundoff[j] += loss;
                flow[i] += q;
                flow[j] += q;
            }
            if self.grid.status[i] == 2 {
                anchor[j] += c;
            }
            if self.grid.status[j] == 2 {
                anchor[i] += c;
            }
        }
        self.ids.iter().all(|&i| {
            let group = labels[self.slots[i]];
            let restraint = if prescribed[group] {
                anchor[i]
            } else {
                shared[group]
            };
            // A common displacement bound says nothing about a single
            // row next to a distant stiff boundary. Also require a local
            // flux balance, allowing for rounding of this head only.
            let local = opts.absolute.max(flow[i] * opts.relative);
            let loss = f64::EPSILON * a.head[i].abs() * anchor[i].abs();
            let bound = if restraint > 0. {
                (restraint * opts.head_tol).min(local + loss)
            } else {
                local
            } + roundoff[i];
            bound.is_finite() && a.residual[i].abs() <= bound
        })
    }
}

#[cfg(test)]
mod row_derivatives {
    use super::*;

    #[test]
    fn local_closure_can_improve_while_global_rms_rounds_up() {
        let grid = Grid {
            shape: [1, 1, 2],
            dx: vec![1.; 2],
            dy: vec![1.],
            interfaces: vec![4., 4., 0., 2.],
            status: vec![1, 1],
            barriers: vec![],
        };
        let m = Model::new(grid, vec![1.; 6], 1).unwrap();
        let s = Step {
            initial: vec![3.; 2],
            fixed: vec![0.; 2],
            source: vec![0.; 2],
            ghb: vec![0.; 2],
            ghb_head: vec![0.; 2],
            convertible: vec![1; 2],
            previous: vec![3., 1.5],
            previous_low: Vec::new(),
            ss: vec![0.01; 2],
            sy: vec![0.2; 2],
            dt: 0.5,
            stresses: vec![],
            streams: Network::default(),
            uzf: Vec::new(),
            lak: Vec::new(),
            mvr: Vec::new(),
        };
        // Isolate the merit comparison with synthetic reduction values.
        let mut open = m.evaluate(&s, vec![3., 3.]).unwrap();
        let mut closed = m.evaluate(&s, vec![3., 3.]).unwrap();
        open.physical = 1e-13;
        open.head_rms = 0.;
        closed.physical = 2e-13;
        closed.head_rms = 0.;
        closed.residual.fill(0.);
        closed.worst = 0.;
        assert!(!m.local_balance_valid(&s, &open, m.opts));
        assert!(m.trial_improves(&s, &open, &closed, true));
        assert!(!m.trial_improves(&s, &open, &closed, false));
        assert!(!m.trial_improves(&s, &closed, &closed, true));
        closed.head_rms = 2. * m.opts.head_tol;
        assert!(!m.trial_improves(&s, &open, &closed, true));
    }

    #[test]
    fn saturation_and_storage_on_both_sides_of_bottom_and_face_switch() {
        let grid = Grid {
            shape: [1, 1, 2],
            dx: vec![1.; 2],
            dy: vec![1.],
            interfaces: vec![4., 4., 0., 2.],
            status: vec![1, 1],
            barriers: vec![],
        };
        let m = Model::new(grid, vec![1.; 6], 1).unwrap();
        let s = Step {
            initial: vec![3.; 2],
            fixed: vec![0.; 2],
            source: vec![0.; 2],
            ghb: vec![0.; 2],
            ghb_head: vec![0.; 2],
            convertible: vec![1; 2],
            previous: vec![3., 1.5],
            previous_low: Vec::new(),
            ss: vec![0.01; 2],
            sy: vec![0.2; 2],
            dt: 0.5,
            stresses: vec![],
            streams: Network::default(),
            uzf: Vec::new(),
            lak: Vec::new(),
            mvr: Vec::new(),
        };
        for h in [1.9, 2.1, 3.1, 4.1] {
            let d = 1e-6;
            let a = m.evaluate(&s, vec![3., h]).unwrap();
            let lo = m.evaluate(&s, vec![3., h - d]).unwrap();
            let hi = m.evaluate(&s, vec![3., h + d]).unwrap();
            for (x, y, z) in [
                (lo.sat[1].0, hi.sat[1].0, a.sat[1].1),
                (lo.storage[1], hi.storage[1], a.diag[1]),
                (lo.flux[0], hi.flux[0], a.linear_faces[0].slope[1]),
            ] {
                assert!(((y - x) / (2. * d) - z).abs() < 1e-8);
            }
        }
        let a = m.evaluate(&s, vec![3., 3.]).unwrap();
        for side in [-1., 1.] {
            let d = side * 1e-7;
            let b = m.evaluate(&s, vec![3., 3. + d]).unwrap();
            let donor = usize::from(side > 0.);
            assert!(((b.flux[0] - a.flux[0]) / d + m.faces[0].c * a.sat[donor].0).abs() < 1e-6);
        }
        for d in [-1e-10, 1e-10] {
            assert_eq!(sat(2., 2., 2., true).1, 0.);
            assert!((sat(2., 2., 2. + d, true).0 / d).abs() < 2e-5);
        }
    }
}
