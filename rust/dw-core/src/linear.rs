// SPDX-License-Identifier: AGPL-3.0-only
//! Free-row geometric multigrid. A coarse restraint is a sum of restraints,
//! never a subtraction of nearly equal face and diagonal terms.
use crate::Result;
use rayon::prelude::*;
const BLOCK: usize = 32768;

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    // Fixed blocks and a fixed reduction order across thread counts.
    fn part(a: &[f64], b: &[f64]) -> f64 {
        let mut t = [0.; 4];
        for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
            for j in 0..4 {
                t[j] += x[j] * y[j];
            }
        }
        let i = a.len() / 4 * 4;
        t.iter().sum::<f64>() + a[i..].iter().zip(&b[i..]).map(|(x, y)| x * y).sum::<f64>()
    }
    if a.len() >= BLOCK * 2 && rayon::current_num_threads() > 1 {
        a.par_chunks(BLOCK)
            .zip(b.par_chunks(BLOCK))
            .map(|(x, y)| part(x, y))
            .collect::<Vec<_>>()
            .into_iter()
            .sum()
    } else {
        a.chunks(BLOCK)
            .zip(b.chunks(BLOCK))
            .map(|(x, y)| part(x, y))
            .sum()
    }
}
fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}

#[derive(Default, Clone)]
struct Row {
    nb: [u32; 6],
    w: [f64; 6],
    anchor: f64,
    diag: f64,
    inv: f64,
}
impl Row {
    #[inline(always)]
    fn sum(&self, x: &[f64]) -> f64 {
        let mut y = 0.;
        for d in 0..6 {
            y += self.w[d] * x[self.nb[d] as usize];
        }
        y
    }
}
struct Level {
    rows: Vec<Row>,
    parent: Vec<usize>,
    red: Vec<usize>,
    black: Vec<usize>,
    x: Vec<f64>,
    b: Vec<f64>,
    scratch: Vec<f64>,
}
impl Level {
    fn new(ids: &[usize], nx: usize, ny: usize) -> Self {
        let n = ids.len();
        let (red, black) = (0..n).partition(|&i| {
            let p = ids[i];
            (p % nx + p / nx % ny + p / (nx * ny)).is_multiple_of(2)
        });
        Self {
            rows: vec![Row::default(); n],
            parent: vec![],
            red,
            black,
            x: vec![0.; n],
            b: vec![0.; n],
            scratch: vec![0.; n],
        }
    }
    fn edge(&mut self, i: usize, j: usize, d: usize, w: f64) {
        self.rows[i].nb[d] = j as u32;
        self.rows[i].w[d] += w;
        self.rows[j].nb[d + 3] = i as u32;
        self.rows[j].w[d + 3] += w;
    }
    fn sweep(&mut self, red: bool) {
        let ids = if red { &self.red } else { &self.black };
        let rows = &self.rows;
        let b = &self.b;
        let x = &mut self.x;
        if ids.len() >= BLOCK && rayon::current_num_threads() > 1 {
            // The graph is bipartite. Read only the opposite colour.
            let tmp = &mut self.scratch[..ids.len()];
            tmp.par_iter_mut()
                .zip(ids)
                .with_min_len(4096)
                .for_each(|(t, &i)| *t = (b[i] + rows[i].sum(x)) * rows[i].inv);
            for (&i, &t) in ids.iter().zip(tmp.iter()) {
                x[i] = t;
            }
        } else {
            for &i in ids {
                x[i] = (b[i] + rows[i].sum(x)) * rows[i].inv;
            }
        }
    }
    fn cycle(levels: &mut [Self]) {
        let (lev, rest) = levels.split_first_mut().unwrap();
        for &i in &lev.red {
            lev.x[i] = lev.b[i] * lev.rows[i].inv;
        }
        lev.sweep(false);
        if let Some(coarse) = rest.first_mut() {
            coarse.b.fill(0.);
            // Black residuals vanish after the black sweep.
            for &i in &lev.red {
                let row = &lev.rows[i];
                coarse.b[lev.parent[i]] += lev.b[i] - row.diag * lev.x[i] + row.sum(&lev.x);
            }
            Self::cycle(rest);
            for (i, x) in lev.x.iter_mut().enumerate() {
                *x += 1.7 * rest[0].x[lev.parent[i]];
            }
            lev.sweep(false);
        } else {
            for _ in 0..3 {
                lev.sweep(true);
                lev.sweep(false);
            }
        }
        lev.sweep(true);
    }
}

pub(crate) struct Hierarchy {
    levels: Vec<Level>,
}
impl Hierarchy {
    pub fn new(mut ids: Vec<usize>, [mut nz, mut ny, mut nx]: [usize; 3]) -> Self {
        let mut levels = vec![];
        loop {
            let mut lev = Level::new(&ids, nx, ny);
            if ids.len() < 128 || levels.len() >= 8 {
                levels.push(lev);
                break;
            }
            let (cx, cy, cz) = (nx.div_ceil(2), ny.div_ceil(2), nz.div_ceil(2));
            let mut map = vec![usize::MAX; cx * cy * cz];
            let mut coarse = Vec::new();
            for i in ids.iter().copied() {
                let p = i % nx / 2 + cx * (i / nx % ny / 2 + cy * (i / (nx * ny) / 2));
                if map[p] == usize::MAX {
                    map[p] = coarse.len();
                    coarse.push(p);
                }
                lev.parent.push(map[p]);
            }
            levels.push(lev);
            ids = coarse;
            (nx, ny, nz) = (cx, cy, cz);
        }
        Self { levels }
    }
    pub fn clear(&mut self, anchors: &[f64]) {
        for (r, &a) in self.levels[0].rows.iter_mut().zip(anchors) {
            *r = Row {
                anchor: a,
                ..Row::default()
            };
        }
    }
    pub fn edge(&mut self, i: usize, j: usize, axis: usize, c: f64, long: bool) {
        let l = &mut self.levels[0];
        let n = l.rows.len();
        if !long && i < n && j < n {
            l.edge(i, j, axis, c);
        } else {
            for p in [i, j] {
                if p < n {
                    l.rows[p].anchor += c;
                }
            }
        }
    }
    pub fn finish(&mut self) -> Result<()> {
        for k in 0..self.levels.len() {
            let (fine, coarse) = self.levels[k..].split_first_mut().unwrap();
            for row in &mut fine.rows {
                row.diag = row.anchor + row.w.iter().sum::<f64>();
                ensure!(
                    row.diag > 0. && row.diag.is_finite(),
                    "nonpositive multigrid diagonal"
                );
                row.inv = 1. / row.diag;
            }
            if let Some(c) = coarse.first_mut() {
                c.rows.fill(Row::default());
                for (i, row) in fine.rows.iter().enumerate() {
                    let p = fine.parent[i];
                    c.rows[p].anchor += row.anchor;
                    for d in 0..3 {
                        let q = fine.parent[row.nb[d] as usize];
                        if q != p && row.w[d] != 0. {
                            c.edge(p, q, d, row.w[d]);
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn apply(&mut self, b: &[f64], y: &mut [f64]) {
        self.levels[0].b.copy_from_slice(b);
        Level::cycle(&mut self.levels);
        y.copy_from_slice(&self.levels[0].x);
    }
    fn multiply(&self, x: &[f64], out: &mut [f64]) {
        let rows = &self.levels[0].rows;
        let f = |(i, v): (usize, &mut f64)| *v = rows[i].diag * x[i] - rows[i].sum(x);
        if x.len() >= BLOCK && rayon::current_num_threads() > 1 {
            out.par_iter_mut()
                .enumerate()
                .with_min_len(4096)
                .for_each(f);
        } else {
            out.iter_mut().enumerate().for_each(f);
        }
    }
    fn scaled(&self, r: &[f64]) -> f64 {
        r.iter()
            .zip(&self.levels[0].rows)
            .map(|(v, row)| (v * row.inv).powi(2))
            .sum::<f64>()
            .sqrt()
    }
    pub fn pcg(&mut self, b: &[f64], tol: f64, max: usize) -> Result<Solution> {
        let n = b.len();
        let mut x = vec![0.; n];
        let mut r = b.to_vec();
        let mut p = vec![0.; n];
        let mut z = vec![0.; n];
        let mut a = vec![0.; n];
        let initial = self.scaled(b);
        ensure!(initial.is_finite(), "invalid initial residual");
        if initial == 0. {
            return Ok(Solution {
                x,
                it: 0,
                relative: 0.,
            });
        }
        let mut rho = 0.;
        for it in 1..=max {
            self.apply(&r, &mut z);
            let next = dot(&r, &z);
            ensure!(
                next > 0. && next.is_finite(),
                "PCG nonpositive preconditioner"
            );
            if rho == 0. {
                p.copy_from_slice(&z);
            } else {
                let beta = next / rho;
                for i in 0..n {
                    p[i] = z[i] + beta * p[i];
                }
            }
            rho = next;
            self.multiply(&p, &mut a);
            let pap = dot(&p, &a);
            ensure!(pap > 0. && pap.is_finite(), "PCG lost positive curvature");
            let alpha = rho / pap;
            for i in 0..n {
                x[i] += alpha * p[i];
                r[i] -= alpha * a[i];
            }
            if self.scaled(&r) <= initial * tol || it == max {
                self.multiply(&x, &mut a);
                for i in 0..n {
                    r[i] = b[i] - a[i];
                }
                let relative = self.scaled(&r) / initial;
                if relative <= tol {
                    return Ok(Solution { x, it, relative });
                }
                rho = 0.;
            }
        }
        Err("PCG failed true scaled residual".into())
    }
}

pub struct Solution {
    pub x: Vec<f64>,
    pub it: usize,
    pub relative: f64,
}

/// Flexible restarted GMRES with explicit right preconditioning, two-pass
/// modified Gram-Schmidt and a fresh residual at every restart.
pub(crate) fn fgmres(
    mg: &mut Hierarchy,
    b: &[f64],
    tol: f64,
    max: usize,
    restart: usize,
    action: impl Fn(&[f64], &mut [f64]),
) -> Result<Solution> {
    let n = b.len();
    let mut x = vec![0.; n];
    let mut r = b.to_vec();
    let mut it = 0;
    let initial = mg.scaled(b);
    ensure!(initial.is_finite(), "invalid scaled right hand side");
    if initial == 0. {
        return Ok(Solution {
            x,
            it,
            relative: 0.,
        });
    }
    let m = restart.min(max).min(n);
    let mut v = vec![vec![0.; n]; m + 1];
    let mut z = vec![vec![0.; n]; m];
    let mut h = vec![vec![0.; m]; m + 1];
    let mut cs = vec![(0., 0.); m];
    let mut g = vec![0.; m + 1];
    let target = tol * norm(b);
    while it < max {
        g.fill(0.);
        g[0] = norm(&r);
        for i in 0..n {
            v[0][i] = r[i] / g[0];
        }
        let mut k = 0;
        for j in 0..m {
            mg.apply(&v[j], &mut z[j]);
            action(&z[j], &mut r);
            for a in 0..=j {
                h[a][j] = 0.;
            }
            for _ in 0..2 {
                for a in 0..=j {
                    let alpha = dot(&v[a], &r);
                    h[a][j] += alpha;
                    for i in 0..n {
                        r[i] -= alpha * v[a][i];
                    }
                }
            }
            let beta = norm(&r);
            h[j + 1][j] = beta;
            for a in 0..j {
                let (c, s) = cs[a];
                let (p, q) = (h[a][j], h[a + 1][j]);
                h[a][j] = c * p + s * q;
                h[a + 1][j] = c * q - s * p;
            }
            let mag = h[j][j].hypot(beta);
            ensure!(mag > 0. && mag.is_finite(), "singular Arnoldi system");
            let (c, s) = (h[j][j] / mag, beta / mag);
            cs[j] = (c, s);
            h[j][j] = mag;
            g[j + 1] = -s * g[j];
            g[j] *= c;
            k = j + 1;
            it += 1;
            if g[j + 1].abs() <= target || beta == 0. || it == max {
                break;
            }
            for i in 0..n {
                v[j + 1][i] = r[i] / beta;
            }
        }
        for i in (0..k).rev() {
            let rest = (i + 1..k).map(|j| h[i][j] * g[j]).sum::<f64>();
            g[i] = (g[i] - rest) / h[i][i];
            for p in 0..n {
                x[p] += z[i][p] * g[i];
            }
        }
        action(&x, &mut r);
        for i in 0..n {
            r[i] = b[i] - r[i];
        }
        let relative = mg.scaled(&r) / initial;
        if relative <= tol {
            return Ok(Solution { x, it, relative });
        }
    }
    Err("FGMRES failed true scaled residual".into())
}
