// SPDX-License-Identifier: AGPL-3.0-only
//! GWF MVR trial ledger. Re-evaluate receivers from committed history until
//! the ledger agrees with the provider endpoints at the current trial head.
use crate::flow::{State, Step};
use crate::{lake, uzf, Result, ThreadPool};
use std::collections::HashMap;

const SFR: usize = 0;
const UZF: usize = 1;
const LAK: usize = 2;
const DRN: usize = 3;
const RIV: usize = 4;
const WEL: usize = 5;
const GHB: usize = 6;

pub type Record = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    f64,
    f64,
    f64,
);
#[derive(Clone)]
pub struct Transfer {
    source: [usize; 3],
    destination: [usize; 3],
    rule: usize,
    value: f64,
    c: f64,
    level: f64,
    slot: usize,
}

pub fn compile(rows: Vec<Record>, order: &[usize], step: &Step) -> Result<Vec<Transfer>> {
    let mut rank = vec![0; order.len()];
    for (i, &id) in order.iter().enumerate() {
        rank[id] = i;
    }
    let mut slots = HashMap::new();
    let mut plan = Vec::with_capacity(rows.len());
    let nd = step.stresses.iter().take_while(|s| s.kind == 0).count();
    for (k, g, mut i, r, p, mut j, rule, value, c, level) in rows {
        ensure!(
            value.is_finite()
                && value >= 0.
                && rule < 8
                && (rule % 4 != 0 || value <= 1.)
                && c.is_finite()
                && c >= 0.
                && level.is_finite(),
            "invalid transfer"
        );
        if k == RIV {
            i = i.checked_add(nd).ok_or("invalid river index")?;
        }
        ensure!(
            match k {
                SFR => g == 0 && i < rank.len(),
                UZF => g < step.uzf.len() && i < step.uzf[g].config.cell.len(),
                LAK => g < step.lak.len() && i < step.lak[g].config.noutlets,
                DRN | RIV => i < step.stresses.len() && step.stresses[i].kind == k - DRN,
                WEL => true,
                GHB => g < step.initial.len(),
                _ => false,
            },
            "invalid MVR provider"
        );
        ensure!(
            match r {
                SFR => p == 0 && j < rank.len(),
                UZF =>
                    p < step.uzf.len()
                        && j < step.uzf[p].config.cell.len()
                        && step.uzf[p].config.landflag[j] == 1,
                LAK =>
                    p < step.lak.len()
                        && j < step.lak[p].config.nlakes
                        && step.lak[p].forcing.iboundpak[j] != 0,
                _ => false,
            },
            "invalid MVR receiver"
        );
        if k == SFR {
            i = rank[i];
        }
        if r == SFR {
            j = rank[j];
        }
        let source = [k, g, i];
        let n = slots.len();
        let slot = *slots.entry(source).or_insert(n);
        plan.push(Transfer {
            source,
            destination: [r, p, j],
            rule,
            value,
            c,
            level,
            slot,
        });
    }
    Ok(plan)
}

// Mover.f90 uses original availability for FACTOR only.
fn amount(rule: usize, value: f64, total: f64, left: f64) -> f64 {
    match rule % 4 {
        0 => left.min(total * value),
        1 => (left - value).max(0.),
        2 if left < value => 0.,
        _ => left.min(value),
    }
}

fn allocate(plan: &[Transfer], a: &State, next: &mut [f64]) -> Result<bool> {
    let mut supplies = vec![None; plan.len()];
    let mut closed = true;
    for (m, t) in plan.iter().enumerate() {
        let [k, g, i] = t.source;
        let supply = match k {
            SFR => a.route.reaches[i].out,
            LAK => -a.lak[g].simoutrate[i],
            UZF => a.uzf[g].rejected[i] + a.uzf[g].gwd[i],
            DRN | RIV => a.stress[i],
            WEL => t.c,
            GHB => t.c * (a.head[g] - t.level),
            _ => unreachable!(),
        };
        ensure!(supply.is_finite(), "nonfinite mover supply");
        let available = supply.max(0.);
        let (total, left) = supplies[t.slot].get_or_insert((available, available));
        next[m] = amount(t.rule, t.value, *total, *left);
        *left -= next[m];
        if t.rule >= 4 {
            *total = *left;
        }
        closed &= (a.moved[m] - next[m]).abs() <= 1e-12 * (1. + next[m]);
    }
    Ok(closed)
}

pub(crate) fn evaluate(pool: &ThreadPool, status: &[i32], s: &Step, a: &mut State) -> Result<()> {
    let mut next = vec![0.; s.mvr.len()];
    a.moved.resize(next.len(), 0.);
    let mut receipts = Vec::new();
    let mut sent = Vec::new();
    if !next.is_empty() {
        receipts.resize(s.streams.reaches.len(), 0.);
        sent.resize(receipts.len(), 0.);
    }

    let mut ibound = Vec::new();
    if !s.lak.is_empty() {
        for &v in status {
            ibound.push(i32::from(v == 1));
        }
    }
    for iteration in 0..128 {
        receipts.fill(0.);
        sent.fill(0.);
        let mut water = HashMap::new();
        let mut incoming = HashMap::new();
        for (t, &q) in s.mvr.iter().zip(&a.moved) {
            let [k, g, i] = t.source;
            let [r, p, j] = t.destination;
            if k == SFR {
                sent[i] += q;
            }
            if k == LAK {
                let dst = s.lak[g].config.lakeout[i];
                if dst >= 0 {
                    let f = lake_input(&mut incoming, s, g);
                    f.inflow[dst as usize] -= q;
                }
            }
            match r {
                SFR => receipts[j] += q,
                UZF => {
                    ensure!(status[s.uzf[p].config.cell[j]] == 1, "MVR to inactive UZF");
                    let f = uzf_input(&mut water, s, p);
                    f.finf[j] += q / s.uzf[p].config.area[j];
                }
                LAK => {
                    let f = lake_input(&mut incoming, s, p);
                    f.inflow[j] += q;
                }
                _ => unreachable!(),
            }
        }
        a.route = if s.mvr.is_empty() {
            s.streams.route(&a.head)?
        } else {
            s.streams.route_transfers(&a.head, &receipts, &sent)?
        };
        for (g, u) in s.uzf.iter().enumerate() {
            if iteration > 0 && !water.contains_key(&g) {
                continue;
            }
            let mut active = Vec::with_capacity(u.config.cell.len());
            for &c in &u.config.cell {
                active.push(f64::from(status[c] == 1));
            }
            let out = uzf::evaluate_on_pool(
                pool,
                u,
                water.get(&g).unwrap_or(&u.forcing),
                &a.head,
                &active,
            )?;
            if iteration == 0 {
                a.uzf.push(out);
            } else {
                a.uzf[g] = out;
            }
        }
        for (g, l) in s.lak.iter().enumerate() {
            if iteration > 0 && !incoming.contains_key(&g) {
                continue;
            }
            let out = lake::evaluate_lak(
                &l.config,
                incoming.get(&g).unwrap_or(&l.forcing),
                &l.stage,
                &a.head,
                &ibound,
            )?;
            if iteration == 0 {
                a.lak.push(out);
            } else {
                a.lak[g] = out;
            }
        }
        if s.mvr.is_empty() || allocate(&s.mvr, a, &mut next)? {
            for (t, &q) in s.mvr.iter().zip(&a.moved) {
                let [k, g, i] = t.source;
                if k == LAK && s.lak[g].config.lakeout[i] < 0 {
                    a.lak[g].ext_outlet[s.lak[g].config.lakein[i]] += q;
                }
            }
            return Ok(());
        }
        std::mem::swap(&mut a.moved, &mut next);
    }
    Err("water mover transfers did not converge".into())
}

fn lake_input<'a>(
    inputs: &'a mut HashMap<usize, lake::LakForcing>,
    s: &Step,
    g: usize,
) -> &'a mut lake::LakForcing {
    use std::collections::hash_map::Entry;
    match inputs.entry(g) {
        Entry::Vacant(v) => v.insert(s.lak[g].forcing.clone()),
        Entry::Occupied(v) => v.into_mut(),
    }
}

fn uzf_input<'a>(
    inputs: &'a mut HashMap<usize, uzf::UzfForcing>,
    s: &Step,
    g: usize,
) -> &'a mut uzf::UzfForcing {
    use std::collections::hash_map::Entry;
    match inputs.entry(g) {
        Entry::Vacant(v) => v.insert(s.uzf[g].forcing.clone()),
        Entry::Occupied(v) => v.into_mut(),
    }
}
