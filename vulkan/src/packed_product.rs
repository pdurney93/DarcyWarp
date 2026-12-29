// SPDX-License-Identifier: AGPL-3.0-only
//! Optional test-only export to a language-independent FP64 stencil probe.
//! Record a real first column and time only its Jacobian and first dot.
use super::*;
use std::io::BufWriter;

#[test]
#[ignore = "requires Vulkan, DW_PROBE_INPUT and DW_PROBE_OUTPUT"]
fn first_product() -> Result<()> {
    let Ok(path) = env::var("DW_PROBE_INPUT") else {
        return Ok(());
    };
    let output = env::var("DW_PROBE_OUTPUT")?;
    let m = Model::load(&path, 24, false)?;
    if m.schedule.is_some() || m.sensitivity.is_some() {
        return Err("expected a static confined input".into());
    }
    let n = m.rows;
    let p = m.levels[0];
    // SAFETY: Graph::record and the normal first V-cycle initialize every
    // referenced buffer. Read only the first column after a completed fence.
    unsafe {
        let e = Engine::new(&m, "auto", &env::var("DW_VK_PCI").unwrap_or_default())?;
        if e.z_width != 64 {
            return Err("expected FP64 Z".into());
        }
        let g = Graph::record(&e, &m)?;
        let mut state = [0.; REPORT];
        for cmd in [&g.restore, &g.assembly[0], &g.physical[0]] {
            e.run(cmd, &mut state)?;
        }
        if state[14] != 0. {
            return Err("input already converged".into());
        }
        let mut pre = e.record()?;
        cycle(&mut pre, &m.levels, 0, 0);
        e.run(&pre.finish(false)?, &mut state)?;
        if let Ok(file) = env::var("DW_PROBE_CYCLE") {
            frozen_cycle(&e, &m, &mut state, &file)?;
        }
        let mut product = e.record()?;
        product.launch("jacobian", p, p[0]);
        product.launch("combine", p, 256);
        let replay = product.finish(false)?;
        let mut mirror = e.record()?;
        mirror.launch("jacobian", p, p[0]);
        mirror.launch("combine", p, 256);
        let checked = mirror.finish(true)?;
        e.run(&checked, &mut state)?;
        let expected = state[4].to_bits();
        let mut log = BufWriter::new(std::fs::File::create(format!("{output}.jsonl"))?);
        for sample in 0..=20 {
            let t = e.run(&replay, &mut state)?;
            writeln!(
                log,
                r#"{{"round":{sample},"wall_ns":{},"submit_ns":{},"gpu_ns":{}}}"#,
                t.wall,
                t.submit,
                t.gpu.ok_or("timestamps required")?
            )?;
        }
        log.flush()?;
        let dot = e.read_plane(4, 4, 1)?[0];
        assert!(dot.is_finite());
        assert_eq!(dot.to_bits(), expected);
        let mut writer = BufWriter::new(std::fs::File::create(output)?);
        writer.write_all(b"FP64ELL1")?;
        writer.write_all(&(n as u32).to_le_bytes())?;
        writer.write_all(&6u32.to_le_bytes())?;
        for t in &m.indices[..n] {
            writer.write_all(&t.to_le_bytes())?;
        }
        // Permute columns to the exact face order used by action().
        let order = [0, 3, 1, 4, 2, 5];
        for k in order {
            let first = p[2] as usize + k * n;
            for j in &m.indices[first..first + n] {
                writer.write_all(&(*j).max(-2).to_le_bytes())?;
            }
        }
        for k in order {
            let first = p[3] as usize + k * n;
            for c in &m.input[first..first + n] {
                writer.write_all(&c.to_le_bytes())?;
            }
        }
        for _ in 0..n {
            writer.write_all(&0f64.to_le_bytes())?;
        }
        let scale = p[21] as usize;
        for c in &m.input[scale..scale + n] {
            writer.write_all(&c.to_le_bytes())?;
        }
        for (slot, offset) in [(3, 0), (2, 0), (0, p[24] as usize)] {
            for x in e.read_plane(slot, offset, n)? {
                if !x.is_finite() {
                    return Err("invalid result".into());
                }
                writer.write_all(&x.to_le_bytes())?;
            }
        }
        writer.write_all(&dot.to_le_bytes())?;
        writer.flush()?;
        println!("rows {n} product {dot} mode {}", e.mode);
    }
    Ok(())
}

// Hold the assembled hierarchy and unscaled RHS fixed. The first column
// has already filled b. A nonzero Z offset enters the same red sweep as
// the coarser levels, without renormalizing the Arnoldi vector.
unsafe fn frozen_cycle(e: &Engine, m: &Model, state: &mut [f64; REPORT], file: &str) -> Result<()> {
    let mut levels = m.levels.clone();
    let n = m.rows;
    if levels.len() < 2 {
        return Err("multilevel probe requires a coarsened input".into());
    }
    e.c.ensure_columns(2)?;
    levels[0][8] = n as i32;
    let mut cmd = e.record()?;
    cycle(&mut cmd, &levels, 0, 0);
    let replay = cmd.finish(false)?;
    let mut log = BufWriter::new(std::fs::File::create(format!("{file}.jsonl"))?);
    for sample in 0..=20 {
        let t = e.run(&replay, state)?;
        writeln!(
            log,
            r#"{{"round":{sample},"dispatches":{},"wall_ns":{},"submit_ns":{},"gpu_ns":{}}}"#,
            replay.count,
            t.wall,
            t.submit,
            t.gpu.ok_or("timestamps required")?
        )?;
    }
    log.flush()?;
    let reference = e.read_plane(3, 0, n)?;
    let fresh = e.read_plane(3, n, n)?;
    for (&a, b) in reference.iter().zip(fresh) {
        if !a.is_finite() || a.to_bits() != b.to_bits() {
            return Err("standalone cycle differs from the first Arnoldi correction".into());
        }
    }
    let mut target = BufWriter::new(std::fs::File::create(file)?);
    target.write_all(b"FP64RB01")?;
    target.write_all(&(levels.len() as u32).to_le_bytes())?;
    target.write_all(&7u32.to_le_bytes())?;
    for p in &levels {
        let count = p[0] as usize;
        let nc = p[11] as usize;
        for value in [p[0], p[1], 6, 4 * p[11]] {
            target.write_all(&value.to_le_bytes())?;
        }
        target.write_all(&1.7f64.to_le_bytes())?;
        let start = p[2] as usize;
        for &j in &m.indices[start..start + 6 * count] {
            target.write_all(&j.max(-1).to_le_bytes())?;
        }
        for (field, length) in [(3, 6 * count), (4, count)] {
            for x in e.read(p[field] as usize, length)? {
                target.write_all(&x.to_le_bytes())?;
            }
        }
        for corner in [0, 3, 5, 6] {
            let first = p[10] as usize + corner * nc;
            for t in &m.indices[first..first + nc] {
                target.write_all(&t.to_le_bytes())?;
            }
        }
    }
    for x in e
        .read(levels[0][7] as usize, n)?
        .into_iter()
        .chain(reference)
    {
        target.write_all(&x.to_le_bytes())?;
    }
    target.flush()?;
    Ok(())
}
