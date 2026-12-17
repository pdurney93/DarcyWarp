// SPDX-License-Identifier: AGPL-3.0-only
//! Implicit actions on the accepted physical balance F(h,m)=0.
//! Solve F_h dh = -F_m dm, or F_h^T lambda = Y_h^T w, then
//! return Y_m^T w - F_m^T lambda, including direct flux terms.
use crate::{Field, Model, Result, State, Step};
use std::collections::HashMap;
pub type Fields = HashMap<String, Field>;
pub struct Action {
    pub values: Fields,
    pub iterations: usize,
    pub relative: f64,
}
fn val(d: &Fields, k: &str, i: usize) -> f64 {
    d.get(k).map_or(0., |x| x[i])
}
fn add(d: &mut Fields, k: &str, i: usize, v: f64) {
    if let Some(x) = d.get_mut(k) {
        x[i] += v;
    }
}
const INPUTS: &[&str] = &[
    "conductivity",
    "source",
    "fixed",
    "ghb_conductance",
    "ghb_head",
    "previous",
    "ss",
    "sy",
    "stress",
    "hfb",
    "sfr",
];
const OUTPUTS: &[&str] = &["head", "flux", "ghb", "stress", "sfr"];
fn partial(g: &Model, a: &State, e: usize) -> f64 {
    let f = &g.faces[e];
    let dh = a.head[f.i] - a.head[f.j];
    if f.d == 2 {
        dh
    } else {
        dh * a.sat[if dh > 0. { f.i } else { f.j }].0
    }
}

fn route_tangent(a: &State, d: &Fields, dh: &[f64], out: &mut Fields, mut rhs: Option<&mut [f64]>) {
    let mut routed = vec![0.; a.route.reaches.len()];
    for (i, r) in a.route.reaches.iter().enumerate() {
        let mut dir = [0.; 8];
        for j in 0..7 {
            dir[j + 1] = val(d, "sfr", i * 7 + j);
        }
        dir[0] = r.cell.map_or(0., |p| dh[p]);
        for &(p, w) in &r.parents {
            dir[1] += w * routed[p];
        }
        let apply = |s: &[f64]| s.iter().zip(dir).map(|(a, b)| a * b).sum::<f64>();
        routed[i] = apply(&r.dout);
        let gain = apply(&r.dgain);
        if let Some(ref mut b) = rhs {
            if let Some(p) = r.cell {
                b[p] -= gain;
            }
        }
        if let Some(x) = out.get_mut("sfr") {
            x[4 * i..4 * i + 4].copy_from_slice(&[apply(&r.ddepth), routed[i], gain, dir[1]]);
        }
    }
}
fn route_reverse(
    a: &State,
    d: &Fields,
    mut heads: Option<&mut [f64]>,
    lambda: Option<&[f64]>,
    out: &mut Fields,
) {
    let mut routed = vec![0.; a.route.reaches.len()];
    for (i, r) in a.route.reaches.iter().enumerate().rev() {
        let depth = val(d, "sfr", 4 * i);
        let q = val(d, "sfr", 4 * i + 1) + routed[i];
        let gain = val(d, "sfr", 4 * i + 2) - lambda.zip(r.cell).map_or(0., |(l, p)| l[p]);
        let apply = |j: usize| depth * r.ddepth[j] + q * r.dout[j] + gain * r.dgain[j];
        let u = apply(1) + val(d, "sfr", 4 * i + 3);
        for &(p, w) in &r.parents {
            routed[p] += w * u;
        }
        if let Some(ref mut b) = heads {
            if let Some(p) = r.cell {
                b[p] += apply(0);
            }
        }
        add(out, "sfr", 7 * i, u);
        for j in 2..8 {
            add(out, "sfr", 7 * i + j - 1, apply(j));
        }
    }
}

impl Model {
    fn field_size(&self, s: &Step, name: &str, input: bool) -> Result<usize> {
        ensure!(
            if input { INPUTS } else { OUTPUTS }.contains(&name),
            format!("unsupported derivative field {name}")
        );
        Ok(match name {
            "conductivity" | "flux" => 3 * self.size(),
            "stress" => s.stresses.len() * if input { 4 } else { 1 },
            "hfb" => self.grid.barriers.len(),
            "sfr" => s.streams.reaches.len() * if input { 7 } else { 4 },
            _ => self.size(),
        })
    }
    pub fn action(&mut self, d: &Fields, fields: &[String], reverse: bool) -> Result<Action> {
        let s = self.step.as_ref().ok_or("no accepted state")?;
        for (k, v) in d {
            ensure!(
                v.len() == self.field_size(s, k, !reverse)? && v.iter().all(|x| x.is_finite()),
                "invalid derivative seed"
            );
        }
        let mut out = Fields::new();
        for key in fields {
            out.insert(key.clone(), vec![0.; self.field_size(s, key, reverse)?]);
        }
        let a = self.accepted.take().ok_or("no accepted state")?;
        let s = self.step.take().unwrap();
        let ans = self.differentiate(&a, &s, d, out, reverse);
        self.accepted = Some(a);
        self.step = Some(s);
        ans
    }
    fn differentiate(
        &mut self,
        a: &State,
        s: &Step,
        d: &Fields,
        mut out: Fields,
        reverse: bool,
    ) -> Result<Action> {
        let n = self.size();
        let mut h = vec![0.; n];
        let mut b = vec![0.; n];
        let mut flux = if reverse {
            vec![]
        } else {
            vec![0.; self.faces.len()]
        };
        for i in 0..n {
            if self.grid.status[i] <= 0 {
                continue;
            }
            if reverse {
                b[i] = val(d, "head", i) + s.ghb[i] * val(d, "ghb", i);
            } else if self.grid.status[i] == 2 {
                h[i] = val(d, "fixed", i);
            } else {
                let [old, ss, sy] = a.dstorage[i];
                b[i] = val(d, "source", i) + s.ghb[i] * val(d, "ghb_head", i)
                    - (a.head[i] - s.ghb_head[i]) * val(d, "ghb_conductance", i)
                    - old * val(d, "previous", i)
                    - ss * val(d, "ss", i)
                    - sy * val(d, "sy", i);
            }
        }
        for (e, f) in self.faces.iter().enumerate() {
            let (i, j) = (f.i, f.j);
            let [l, r] = a.slopes[e];
            if reverse {
                let w = val(d, "flux", 3 * i + f.d);
                b[i] += w * l;
                b[j] += w * r;
            } else {
                let dc = f.dk[0] * val(d, "conductivity", 3 * i + f.d)
                    + f.dk[1] * val(d, "conductivity", 3 * j + f.d)
                    + f.wall.map_or(0., |(p, v)| v * val(d, "hfb", p));
                flux[e] = dc * partial(self, a, e);
                let q = flux[e] + l * h[i] + r * h[j];
                b[i] -= q;
                b[j] += q;
            }
        }
        for (p, t) in s.stresses.iter().enumerate() {
            let i = t.cell;
            let (_, slope, par) = t.eval(a.head[i]);
            if reverse {
                b[i] += slope * val(d, "stress", p);
            } else {
                for j in 0..4 {
                    b[i] -= par[j] * val(d, "stress", 4 * p + j);
                }
            }
        }
        if reverse {
            route_reverse(a, d, Some(&mut b), None, &mut Fields::new());
        } else {
            route_tangent(a, d, &h, &mut Fields::new(), Some(&mut b));
        }
        let rhs: Field = self.ids.iter().map(|&i| b[i]).collect();
        let sol = self.linear(a, &rhs, reverse, self.opts.linear_tol)?;
        for (&i, &v) in self.ids.iter().zip(&sol.x) {
            h[i] = v;
        }
        for i in 0..n {
            if self.grid.status[i] <= 0 {
                continue;
            }
            if reverse {
                let [old, ss, sy] = a.dstorage[i];
                if self.grid.status[i] == 2 {
                    add(&mut out, "fixed", i, b[i]);
                    continue;
                }
                add(&mut out, "source", i, h[i]);
                add(&mut out, "previous", i, -h[i] * old);
                add(&mut out, "ss", i, -h[i] * ss);
                add(&mut out, "sy", i, -h[i] * sy);
                let w = val(d, "ghb", i) - h[i];
                add(&mut out, "ghb_head", i, -s.ghb[i] * w);
                add(
                    &mut out,
                    "ghb_conductance",
                    i,
                    (a.head[i] - s.ghb_head[i]) * w,
                );
            } else {
                add(&mut out, "head", i, h[i]);
                if self.grid.status[i] == 1 {
                    add(
                        &mut out,
                        "ghb",
                        i,
                        s.ghb[i] * (h[i] - val(d, "ghb_head", i))
                            + (a.head[i] - s.ghb_head[i]) * val(d, "ghb_conductance", i),
                    );
                }
            }
        }
        for (e, f) in self.faces.iter().enumerate() {
            let (i, j) = (f.i, f.j);
            let [l, r] = a.slopes[e];
            if reverse {
                let w = val(d, "flux", 3 * i + f.d) - h[i] + h[j];
                let q = w * partial(self, a, e);
                add(&mut out, "conductivity", 3 * i + f.d, q * f.dk[0]);
                add(&mut out, "conductivity", 3 * j + f.d, q * f.dk[1]);
                if let Some((p, v)) = f.wall {
                    add(&mut out, "hfb", p, q * v);
                }
                if self.grid.status[i] == 2 {
                    add(&mut out, "fixed", i, h[j] * l);
                }
                if self.grid.status[j] == 2 {
                    add(&mut out, "fixed", j, -h[i] * r);
                }
            } else {
                add(&mut out, "flux", 3 * i + f.d, flux[e] + l * h[i] + r * h[j]);
            }
        }
        for (p, t) in s.stresses.iter().enumerate() {
            let i = t.cell;
            let (_, slope, par) = t.eval(a.head[i]);
            if reverse {
                for j in 0..4 {
                    add(
                        &mut out,
                        "stress",
                        4 * p + j,
                        par[j] * (val(d, "stress", p) - h[i]),
                    );
                }
            } else {
                let q = slope * h[i]
                    + (0..4)
                        .map(|j| par[j] * val(d, "stress", 4 * p + j))
                        .sum::<f64>();
                add(&mut out, "stress", p, q);
            }
        }
        if reverse {
            route_reverse(a, d, None, Some(&h), &mut out);
        } else {
            route_tangent(a, d, &h, &mut out, None);
        }
        ensure!(
            out.values().flatten().all(|v| v.is_finite()),
            "nonfinite derivative"
        );
        Ok(Action {
            values: out,
            iterations: sol.it,
            relative: sol.relative,
        })
    }
    pub fn objective_gradient(
        &mut self,
        residual: &[f64],
        weights: &[f64],
        fields: &[String],
    ) -> Result<(f64, Action)> {
        ensure!(
            residual.len() == self.size() && weights.len() == self.size(),
            "invalid loss shape"
        );
        let mut cost = 0.;
        let seed: Field = residual
            .iter()
            .zip(weights)
            .map(|(&r, &w)| {
                cost += 0.5 * (r * w).powi(2);
                r * w * w
            })
            .collect();
        ensure!(cost.is_finite(), "invalid objective");
        Ok((
            cost,
            self.action(&HashMap::from([("head".to_string(), seed)]), fields, true)?,
        ))
    }
}
