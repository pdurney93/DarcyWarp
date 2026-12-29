// SPDX-License-Identifier: AGPL-3.0-only
//! DWVK0002 extends the static fixture with prescribed heads and forcing.
//! Keep every step in DIS free-row order. The GPU performs the permutation
//! when it installs a new period, without downloading the previous state.
use crate::{model::Params, Result};
use std::{
    fs::File,
    io::{Read, Seek},
};

pub struct Schedule {
    pub steps: Vec<(i32, i32)>, // offsets of source and prescribed values
    pub upload: usize,
    pub forcing: Vec<f64>,
    pub history: usize,
    pub fixed: usize,
}

fn count(file: &mut File) -> Result<usize> {
    let mut bytes = [0; 4];
    file.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes) as usize)
}

impl Schedule {
    pub fn read(
        file: &mut File,
        p: &mut Params,
        doubles: &mut usize,
        principal: &[f64],
        fixed: usize,
    ) -> Result<Self> {
        let n = principal.len();
        let steps = count(file)?;
        let remaining = usize::try_from(file.metadata()?.len() - file.stream_position()?)?;
        // The total descriptor, all push constants and all shader addresses
        // must fit before allocating any untrusted schedule payload.
        let minimum = 4 + (6 * n + 1 + fixed) * 8;
        if steps == 0 || steps > remaining / minimum || remaining / 8 > i32::MAX as usize {
            return Err("invalid schedule size".into());
        }
        let base = *doubles;
        let upload = base + 2 * n; // previous head and live operator tangent
        let history = upload + n + (remaining - steps * 4) / 8;
        let end = history + n * steps;
        if end > i32::MAX as usize {
            return Err("schedule offset overflow".into());
        }
        p[19] = base as i32;
        let mut forcing = principal.to_vec();
        let mut records = Vec::new();
        for _ in 0..steps {
            let entries = count(file)?;
            let len = 6 * n + 1 + 4 * entries + fixed;
            let begin = forcing.len();
            if upload + begin + len > history {
                return Err("truncated schedule".into());
            }
            let mut bytes = vec![0; len * 8];
            file.read_exact(&mut bytes)?;
            forcing.extend(
                bytes
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .copied()
                    .map(f64::from_le_bytes),
            );
            let step = &forcing[begin..];
            let offsets = &step[5 * n..=6 * n];
            if step.iter().any(|v| !v.is_finite())
                || (0..n).any(|i| {
                    step[n + i] < step[i].abs() || step[2 * n + i] < 0. || step[3 * n + i] < 0.
                })
                || offsets[0] != 0.
                || offsets[n] != entries as f64
                || offsets
                    .windows(2)
                    .any(|pair| pair[0] > pair[1] || pair[0].fract() != 0.)
                || step[len - fixed..].iter().any(|v| v.abs() >= 1e20)
            {
                return Err("invalid scheduled row or CSR offset".into());
            }
            for &[c, stage, bed, kind] in step[6 * n + 1..len - fixed].as_chunks::<4>().0 {
                if c < 0. || !(kind == 0. || (kind == 1. && stage >= bed)) {
                    return Err("invalid DRN or RIV entry".into());
                }
            }
            records.push((
                (upload + begin) as i32,
                (upload + begin + len - fixed) as i32,
            ));
        }
        if file.stream_position()? != file.metadata()?.len() {
            return Err("unexpected schedule data".into());
        }
        *doubles = end;
        Ok(Self {
            steps: records,
            upload,
            forcing,
            history,
            fixed,
        })
    }
}
