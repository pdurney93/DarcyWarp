// SPDX-License-Identifier: AGPL-3.0-only
//! Static confined head derivatives. Each input set requests one combined
//! log-conductivity and source JVP, followed by a weighted loss VJP.
use crate::{
    engine::{Engine, Replay, REPORT},
    model::{Model, Params},
    Graph, Result, Stats,
};
use std::{
    fs::File,
    io::{Read, Seek},
    time::Instant,
};

pub struct Sensitivity {
    pub base: usize,
    pub input: Vec<f64>,
    pub history: usize,
    pub pairs: usize,
}

impl Sensitivity {
    pub fn read(
        file: &mut File,
        p: Params,
        doubles: &mut usize,
        indices: &[i32],
        faces: &[f64],
    ) -> Result<Self> {
        let mut count = [0; 4];
        file.read_exact(&mut count)?;
        let pairs = u32::from_le_bytes(count) as usize;
        let n = p[0] as usize;
        let base = *doubles;
        let len = (3 + 4 * pairs) * n;
        let history = base + len;
        let end = history + 3 * pairs * n;
        if pairs == 0
            || end > i32::MAX as usize
            || file.metadata()?.len() - file.stream_position()? != (len * 8) as u64
        {
            return Err("invalid derivative payload".into());
        }
        let mut raw = vec![0u8; 8 * len];
        file.read_exact(&mut raw)?;
        let input: Vec<_> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(f64::from_le_bytes)
            .collect();
        if input.iter().any(|x| !x.is_finite()) || input[..3 * n].iter().any(|&r| r <= 0.) {
            return Err("invalid resistance, direction or observation".into());
        }
        // Each directional resistance belongs to the DIS free row. On
        // internal faces check the harmonic law before using its derivative.
        for axis in 0..3 {
            for t in 0..n {
                let j = indices[p[2] as usize + axis * n + t];
                if j >= 0 {
                    let own = indices[n + t] as usize;
                    let other = indices[n + j as usize] as usize;
                    let c = faces[p[3] as usize + axis * n + t];
                    let check = c * (input[axis * n + own] + input[axis * n + other]);
                    if !check.is_finite() || (check - 1.).abs() > 16. * f64::EPSILON {
                        return Err("derivatives require harmonic faces without barriers".into());
                    }
                }
            }
        }
        *doubles = end;
        Ok(Self {
            base,
            input,
            history,
            pairs,
        })
    }
}

pub struct Pair {
    init: [Replay; 2],
    store: [Replay; 2],
}

impl Pair {
    pub unsafe fn record(e: &Engine, m: &Model) -> Result<Vec<Self>> {
        let Some(s) = &m.sensitivity else {
            return Ok(Vec::new());
        };
        let mut pairs = Vec::new();
        for pair in 0..s.pairs {
            let mut p = m.levels[0];
            let n = p[0] as usize;
            p[19] = s.base as i32;
            p[30] = (s.base + (3 + 4 * pair) * n) as i32;
            let mut init = Vec::new();
            let mut store = Vec::new();
            for reverse in 0..=1 {
                p[31] = reverse;
                let mut cmd = e.record()?;
                cmd.launch("seed", p, p[0]);
                cmd.launch("seed_norm", p, 256);
                init.push(cmd.finish(true)?);
                let mut cmd = e.record()?;
                let mut output = p;
                output[30] = (s.history + 3 * n * pair) as i32;
                cmd.launch("gradient", output, p[0]);
                cmd.launch("check_gradient", output, 1);
                store.push(cmd.finish(true)?);
            }
            pairs.push(Self {
                init: init.try_into().ok().unwrap(),
                store: store.try_into().ok().unwrap(),
            });
        }
        Ok(pairs)
    }
    pub unsafe fn run(
        &self,
        e: &Engine,
        g: &Graph,
        m: &Model,
        run: usize,
        pair: usize,
    ) -> Result<()> {
        for (reverse, direction) in ["jvp", "vjp"].into_iter().enumerate() {
            let mut stats = Stats::default();
            let start = Instant::now();
            stats.run(e, &self.init[reverse])?;
            let residuals = if stats.report[1] == 0. {
                vec![0.]
            } else {
                stats.linear(e, g, m, 500)?
            };
            let r: [f64; REPORT] = stats.report;
            stats.run(e, &self.store[reverse])?;
            let seconds = start.elapsed().as_secs_f64();
            println!(
                r#"{{"run":{run},"pair":{pair},"direction":"{direction}","seconds":{seconds},"target":{},"residuals":{residuals:?},"iterations":{},"loss":{},"gpu_ns":{},"submissions":{},"dispatches":{},"download_bytes":{}}}"#,
                r[2],
                r[7],
                r[15],
                stats.gpu_ns,
                stats.submits,
                stats.dispatches,
                8 * REPORT * stats.downloads as usize
            );
        }
        Ok(())
    }
}
