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
