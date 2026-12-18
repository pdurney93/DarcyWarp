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

// Split the bipartite grid by colour once. A horizontal-only row occupies
// one 64-byte cache line. Indices address the opposite colour's slice.
#[derive(Clone)]
struct Stencil<const D: usize> {
    nb: [u32; D],
    w: [f64; D],
    diag: f64,
    inv: f64,
}
impl<const D: usize> Stencil<D> {
    fn pack(r: &Row, base: usize) -> Self {
        let dir = |j: usize| if j < D / 2 { j } else { j + 3 - D / 2 };
        Self {
            nb: std::array::from_fn(|j| r.nb[dir(j)].saturating_sub(base as u32)),
            w: std::array::from_fn(|j| r.w[dir(j)]),
            diag: r.diag,
            inv: r.inv,
        }
    }
    #[inline(always)]
    fn sum(&self, x: &[f64]) -> f64 {
        let mut sum = 0.;
        for j in 0..D {
            sum += self.w[j] * x[self.nb[j] as usize];
        }
        sum
    }
}
enum Ops {
    Plane(Vec<Stencil<4>>),
    Volume(Vec<Stencil<6>>),
}
fn assign(x: &mut [f64], f: impl Fn(usize) -> f64 + Sync) {
    if x.len() >= BLOCK && rayon::current_num_threads() > 1 {
        x.par_iter_mut()
            .enumerate()
            .with_min_len(4096)
            .for_each(|(i, v)| *v = f(i));
    } else {
        for (i, v) in x.iter_mut().enumerate() {
            *v = f(i);
        }
    }
}
// Stream contiguous blocks for large vector updates. Each element keeps
// the same evaluation order, with no parallel reduction of the residual.
fn parallel_update(n: usize) -> bool {
    n >= 4 * BLOCK && rayon::current_num_threads() > 1
}
fn update(x: &mut [f64], f: impl Fn(usize, f64) -> f64 + Sync) {
    if parallel_update(x.len()) {
        x.par_chunks_mut(BLOCK).enumerate().for_each(|(p, chunk)| {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v = f(p * BLOCK + i, *v);
            }
        });
    } else {
        for (i, v) in x.iter_mut().enumerate() {
            *v = f(i, *v);
        }
    }
}
fn relax<const D: usize>(x: &mut [f64], other: &[f64], b: &[f64], rows: &[Stencil<D>]) {
    if other.is_empty() {
        assign(x, |i| b[i] * rows[i].inv);
    } else {
        assign(x, |i| (b[i] + rows[i].sum(other)) * rows[i].inv);
    }
}
pub(crate) fn colour(p: usize, nx: usize, ny: usize) -> usize {
    (p % nx + p / nx % ny + p / (nx * ny)) & 1
}
struct Level {
    rows: Vec<Row>,
    parent: Vec<usize>,
    red: usize,
    x: Vec<f64>,
    coarse_rhs: Vec<f64>,
    red_residual: Vec<f64>,
    inverse: Vec<f64>,
    ops: Ops,
}
impl Level {
    fn new(ids: &[usize], nx: usize, ny: usize, nz: usize) -> Self {
        let n = ids.len();
        let red = ids.partition_point(|&p| colour(p, nx, ny) == 0);
        let ops = if nz == 1 {
            Ops::Plane(Vec::with_capacity(n))
        } else {
            Ops::Volume(Vec::with_capacity(n))
        };
        Self {
            rows: vec![Row::default(); n],
            parent: vec![],
            red,
            x: vec![0.; n],
            coarse_rhs: vec![],
            red_residual: vec![],
            inverse: vec![0.; n],
            ops,
        }
    }
    fn refresh(&mut self) {
        fn fill<const D: usize>(out: &mut Vec<Stencil<D>>, rows: &[Row], red: usize) {
            out.clear();
            out.extend(
                rows.iter()
                    .enumerate()
                    .map(|(i, r)| Stencil::pack(r, if i < red { red } else { 0 })),
            );
        }
        for (i, r) in self.rows.iter().enumerate() {
            self.inverse[i] = r.inv;
        }
        match &mut self.ops {
            Ops::Plane(rows) => fill(rows, &self.rows, self.red),
            Ops::Volume(rows) => fill(rows, &self.rows, self.red),
        }
    }
    fn edge(&mut self, i: usize, j: usize, d: usize, w: f64) {
        self.rows[i].nb[d] = j as u32;
        self.rows[i].w[d] += w;
        self.rows[j].nb[d + 3] = i as u32;
        self.rows[j].w[d + 3] += w;
    }

    fn sweep(&mut self, b: &[f64], red: bool) {
        let (first, second) = self.x.split_at_mut(self.red);
        let (x, other, p) = if red {
            (first, second, 0)
        } else {
            (second, first, self.red)
        };
        match &self.ops {
            Ops::Plane(rows) => relax(x, other, &b[p..], &rows[p..]),
            Ops::Volume(rows) => relax(x, other, &b[p..], &rows[p..]),
        }
    }
    fn restrict<const D: usize>(
        coarse: &mut [f64],
        residual: &mut Vec<f64>,
        parent: &[usize],
        b: &[f64],
        red: &[f64],
        black: &[f64],
        rows: &[Stencil<D>],
    ) {
        coarse.fill(0.);
        if black.is_empty() {
            return;
        }
        // Black has just been overwritten. Only red has a residual.
        let value = |i: usize| b[i] - rows[i].diag * red[i] + rows[i].sum(black);
        if parallel_update(red.len()) {
            // Compute stencils independently, then accumulate in the original
            // order to preserve rounding even for partially active aggregates.
            residual.resize(red.len(), 0.);
            assign(residual, value);
            for (&p, &v) in parent.iter().zip(residual.iter()) {
                coarse[p] += v;
            }
        } else {
            for i in 0..red.len() {
                coarse[parent[i]] += value(i);
            }
        }
    }
    fn cycle(levels: &mut [Self], b: &[f64]) {
        let (lev, rest) = levels.split_first_mut().unwrap();
        for ((x, &rhs), &inv) in lev.x[..lev.red].iter_mut().zip(b).zip(&lev.inverse) {
            *x = rhs * inv;
        }
        lev.sweep(b, false);
        if !rest.is_empty() {
            let (red, black) = lev.x.split_at(lev.red);
            match &lev.ops {
                Ops::Plane(rows) => Self::restrict(
                    &mut lev.coarse_rhs,
                    &mut lev.red_residual,
                    &lev.parent,
                    b,
                    red,
                    black,
                    rows,
                ),
                Ops::Volume(rows) => Self::restrict(
                    &mut lev.coarse_rhs,
                    &mut lev.red_residual,
                    &lev.parent,
                    b,
                    red,
                    black,
                    rows,
                ),
            }
            Self::cycle(rest, &lev.coarse_rhs);
            // The reverse sweep overwrites black entries before reading them.
            update(&mut lev.x[..lev.red], |i, v| {
                v + 1.7 * rest[0].x[lev.parent[i]]
            });
            lev.sweep(b, false);
        } else {
            for _ in 0..3 {
                lev.sweep(b, true);
                lev.sweep(b, false);
            }
        }
        lev.sweep(b, true);
    }
}

#[inline]
pub(crate) fn parent_cell(i: usize, nx: usize, ny: usize, cx: usize, cy: usize) -> usize {
    i % nx / 2 + cx * (i / nx % ny / 2 + cy * (i / (nx * ny) / 2))
}

pub(crate) struct Hierarchy {
    levels: Vec<Level>,
}
impl Hierarchy {
    pub fn new(mut ids: Vec<usize>, [mut nz, mut ny, mut nx]: [usize; 3]) -> Self {
        let mut levels = vec![];
        loop {
            let mut lev = Level::new(&ids, nx, ny, nz);
            if ids.len() < 128 || levels.len() >= 8 {
                levels.push(lev);
                break;
            }
            let (cx, cy, cz) = (nx.div_ceil(2), ny.div_ceil(2), nz.div_ceil(2));
            let mut map = vec![usize::MAX; cx * cy * cz];
            let mut coarse = Vec::new();
            for i in ids.iter().copied() {
                let p = parent_cell(i, nx, ny, cx, cy);
                if map[p] == usize::MAX {
                    map[p] = coarse.len();
                    coarse.push(p);
                }
                lev.parent.push(p);
            }
            coarse.sort_by_key(|&p| colour(p, cx, cy));
            for (i, &p) in coarse.iter().enumerate() {
                map[p] = i;
            }
            for p in &mut lev.parent {
                *p = map[*p];
            }
            lev.coarse_rhs = vec![0.; coarse.len()];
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
            fine.refresh();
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
    // The finest RHS belongs to the Krylov solver. Borrow it directly
    // and let PCG consume the correction before the next hierarchy call.
    fn apply(&mut self, b: &[f64]) -> &[f64] {
        Level::cycle(&mut self.levels, b);
        &self.levels[0].x
    }

    fn multiply(&self, x: &[f64], out: &mut [f64]) {
        fn apply<const D: usize>(x: &[f64], other: &[f64], out: &mut [f64], rows: &[Stencil<D>]) {
            if other.is_empty() {
                assign(out, |i| rows[i].diag * x[i]);
            } else {
                assign(out, |i| rows[i].diag * x[i] - rows[i].sum(other));
            }
        }
        fn both<const D: usize>(x: &[f64], out: &mut [f64], red: usize, rows: &[Stencil<D>]) {
            let (r, b) = x.split_at(red);
            let (yr, yb) = out.split_at_mut(red);
            apply(r, b, yr, rows);
            apply(b, r, yb, &rows[red..]);
        }
        let first = &self.levels[0];
        match &first.ops {
            Ops::Plane(rows) => both(x, out, first.red, rows),
            Ops::Volume(rows) => both(x, out, first.red, rows),
        }
    }
    fn scaled(&self, r: &[f64]) -> f64 {
        r.iter()
            .zip(&self.levels[0].inverse)
            .map(|(v, k)| (v * k).powi(2))
            .sum::<f64>()
            .sqrt()
    }
    pub fn pcg(&mut self, b: &[f64], tol: f64, max: usize) -> Result<Solution> {
        let n = b.len();
        let mut x = vec![0.; n];
        let mut r = b.to_vec();
        let mut p = vec![0.; n];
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
            let z = self.apply(&r);
            let next = dot(&r, z);
            ensure!(
                next > 0. && next.is_finite(),
                "PCG nonpositive preconditioner"
            );
            if rho == 0. {
                p.copy_from_slice(z);
            } else {
                let beta = next / rho;
                update(&mut p, |i, v| z[i] + beta * v);
            }
            rho = next;
            self.multiply(&p, &mut a);
            let pap = dot(&p, &a);
            ensure!(pap > 0. && pap.is_finite(), "PCG lost positive curvature");
            let alpha = rho / pap;
            let step = |x: &mut [f64], p: &[f64], r: &mut [f64], a: &[f64]| {
                for (((x, p), r), a) in x.iter_mut().zip(p).zip(r).zip(a) {
                    *x += alpha * p;
                    *r -= alpha * a;
                }
            };
            if parallel_update(n) {
                (
                    x.par_chunks_mut(BLOCK),
                    p.par_chunks(BLOCK),
                    r.par_chunks_mut(BLOCK),
                    a.par_chunks(BLOCK),
                )
                    .into_par_iter()
                    .for_each(|(x, p, r, a)| step(x, p, r, a));
            } else {
                step(&mut x, &p, &mut r, &a);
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
    // Retain only Krylov vectors actually reached. In particular short
    // solves no longer allocate two complete restart windows.
    let mut v = Vec::with_capacity(m);
    v.push(vec![0.; n]);
    let mut z: Vec<Vec<f64>> = Vec::with_capacity(m);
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
            let correction = mg.apply(&v[j]);
            if j == z.len() {
                z.push(correction.to_vec());
            } else {
                z[j].copy_from_slice(correction);
            }
            action(&z[j], &mut r);
            for a in 0..=j {
                h[a][j] = 0.;
            }
            for _ in 0..2 {
                for a in 0..=j {
                    let alpha = dot(&v[a], &r);
                    h[a][j] += alpha;
                    for (x, &basis) in r.iter_mut().zip(&v[a]) {
                        *x -= alpha * basis;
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
            if j + 1 < m {
                if v.len() == j + 1 {
                    v.push(vec![0.; n]);
                }
                for (next, &x) in v[j + 1].iter_mut().zip(&r) {
                    *next = x / beta;
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    fn matrix(lev: &Level, x: &[f64]) -> Vec<f64> {
        lev.rows
            .iter()
            .enumerate()
            .map(|(i, r)| r.diag * x[i] - (0..6).map(|j| r.w[j] * x[r.nb[j] as usize]).sum::<f64>())
            .collect()
    }
    #[test]
    fn parallel_cycle_and_pcg_preserve_serial_rounding() {
        // Cross the parallel restriction threshold with a partial final block.
        let (nx, ny) = (513, 512);
        let n = nx * ny;
        let mut ids: Vec<_> = (0..n).collect();
        ids.sort_by_key(|&p| colour(p, nx, ny));
        let mut slot = vec![0; n];
        for (i, &p) in ids.iter().enumerate() {
            slot[p] = i;
        }
        let mut mg = Hierarchy::new(ids, [1, ny, nx]);
        mg.clear(&vec![20.; n]);
        for p in 0..n {
            if p % nx + 1 < nx {
                mg.edge(slot[p], slot[p + 1], 0, 1., false);
            }
            if p + nx < n {
                mg.edge(slot[p], slot[p + nx], 1, 0.7, false);
            }
        }
        mg.finish().unwrap();
        let rhs: Vec<_> = (0..n).map(|i| (i % 37) as f64 - 17.3).collect();
        let mut solve = |threads| {
            crate::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| mg.pcg(&rhs, 1e-9, 30).unwrap())
        };
        let serial = solve(1);
        let parallel = solve(2);
        assert!(serial.it > 1);
        assert!(!mg.levels[0].red_residual.is_empty());
        assert_eq!(serial.it, parallel.it);
        assert_eq!(serial.relative.to_bits(), parallel.relative.to_bits());
        for (x, y) in serial.x.iter().zip(&parallel.x) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
    }

    #[test]
    fn masked_galerkin_and_symmetric_positive_cycle() {
        for nz in [1, 3] {
            let (nx, ny) = (25, 27);
            let n = nx * ny * nz;
            let mut ids: Vec<_> = (0..n).filter(|&i| i % 13 != 2 && i % nx != 6).collect();
            ids.sort_by_key(|&i| colour(i, nx, ny));
            let mut slot = vec![usize::MAX; n];
            for (i, &p) in ids.iter().enumerate() {
                slot[p] = i;
            }
            let mut mg = Hierarchy::new(ids.clone(), [nz, ny, nx]);
            let size = ids.len();
            let anchors: Vec<_> = ids
                .iter()
                .map(|&i| 0.3 + ((i * 61) % 31) as f64 / 11.)
                .collect();
            mg.clear(&anchors);
            let mut edges = vec![];
            for (i, &p) in ids.iter().enumerate() {
                for (d, step) in [1, nx, nx * ny].into_iter().enumerate() {
                    if (d == 0 && p % nx == nx - 1)
                        || (d == 1 && p / nx % ny == ny - 1)
                        || p + step >= n
                    {
                        continue;
                    }
                    let j = slot[p + step];
                    if j != usize::MAX {
                        let v = 0.2 + ((i * 73 + j * 41) % 83) as f64 / 30.;
                        mg.edge(i, j, d, v, false);
                        edges.push((i, j, v));
                    }
                }
            }
            mg.finish().unwrap();
            let x: Vec<_> = (0..size).map(|i| (i as f64).cos()).collect();
            let y: Vec<_> = (0..size).map(|i| (i as f64 * 2.6).sin()).collect();
            let mut expected: Vec<_> = x.iter().zip(anchors).map(|(x, a)| x * a).collect();
            for (i, j, v) in edges {
                let q = v * (x[i] - x[j]);
                expected[i] += q;
                expected[j] -= q;
            }
            let (mut u, mut v) = (vec![0.; size], vec![0.; size]);
            mg.multiply(&x, &mut u);
            for (a, b) in expected.iter().zip(&u) {
                assert!((a - b).abs() < 1e-12);
            }
            for pair in mg.levels.windows(2) {
                let (fine, coarse) = (&pair[0], &pair[1]);
                let len = coarse.rows.len();
                let prolong: Vec<_> = fine.parent.iter().map(|&p| x[p]).collect();
                let mut ptap = vec![0.; len];
                for (&j, f) in fine.parent.iter().zip(matrix(fine, &prolong)) {
                    ptap[j] += f;
                }
                for (a, b) in matrix(coarse, &x[..len]).iter().zip(ptap) {
                    assert!((a - b).abs() < 1e-11);
                }
            }
            u.copy_from_slice(mg.apply(&x));
            v.copy_from_slice(mg.apply(&y));
            assert!(dot(&x, &u) > 0. && dot(&y, &v) > 0.);
            assert!((dot(&y, &u) - dot(&x, &v)).abs() < 1e-11);
        }
    }
}
