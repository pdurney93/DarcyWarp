// SPDX-License-Identifier: AGPL-3.0-only
//! Native 2D unconfined flow driver. No Python interpreter or extension required.
#![forbid(unsafe_code)]

use dw_core::kcycle::{
    unconfined::{Controls, Model, Storage},
    CycleKind,
};
use lzma_rust2::XzReader;
use npyz::{NpyFile, WriterBuilder};
use serde_json::{json, Value};
use std::{
    env,
    fs::File,
    io::{BufReader, BufWriter, Cursor, Read, Write},
    path::Path,
    time::Instant,
};
use zip::ZipArchive;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Archive = ZipArchive<Cursor<Vec<u8>>>;
const USAGE: &str =
    "dw MODEL.npz[.lzma] [--threads N] [--cycle v|v-input|k] [--hclose METRES] [--check] [--output HEADS.npy]";
const MAX_BYTES: u64 = 4 << 30;

fn open(path: &Path) -> Result<Archive> {
    let file = BufReader::new(File::open(path)?);
    let reader: Box<dyn Read> = match path.extension().and_then(|e| e.to_str()) {
        Some("lzma" | "xz") => Box::new(XzReader::new(file, true)),
        _ => Box::new(file),
    };
    let mut raw = Vec::new();
    reader.take(MAX_BYTES + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_BYTES {
        return Err("input exceeds 4 GiB".into());
    }
    Ok(ZipArchive::new(Cursor::new(raw))?)
}

fn read<T: npyz::Deserialize>(ar: &mut Archive, key: &str, shape: &[u64]) -> Result<Vec<T>> {
    let member = ar
        .by_name(&format!("{key}.npy"))
        .map_err(|e| format!("{key} - {e}"))?;
    if member.size() > MAX_BYTES {
        return Err("array too large".into());
    }
    let file = NpyFile::new(member)?;
    if file.order() != npyz::Order::C || file.shape() != shape {
        return Err(format!("{key} must be a C-order array of shape {shape:?}").into());
    }
    Ok(file.into_vec::<T>().map_err(|e| format!("{key} - {e}"))?)
}

fn settings(ar: &mut Archive, key: &str) -> Result<Value> {
    let s = read::<String>(ar, key, &[])?;
    let v: Value = serde_json::from_str(&s[0])?;
    if !v.is_object() {
        return Err(format!("expected object in {key}").into());
    }
    Ok(v)
}

struct Schedule {
    rates: Vec<f64>,
    storage: Storage,
}

fn scalar<T: npyz::Deserialize>(ar: &mut Archive, key: &str) -> Result<T> {
    read(ar, key, &[])?
        .pop()
        .ok_or_else(|| format!("missing {key}").into())
}

fn contains(ar: &Archive, key: &str) -> bool {
    ar.file_names().any(|name| name == key)
}

fn load(ar: &mut Archive, kind: CycleKind) -> Result<(Model, Controls, Option<Schedule>)> {
    let transient = contains(ar, "recharge_rates.npy");
    let geo = if transient {
        if scalar::<String>(ar, "formulation")? != "unconfined" {
            return Err("only unconfined schedules are supported".into());
        }
        json!({"ny":scalar::<i32>(ar,"ny")?,"nx":scalar::<i32>(ar,"nx")?,"dx":scalar::<f64>(ar,"dx")?})
    } else {
        settings(ar, "constructor_settings")?
    };
    let shape = [
        geo["ny"].as_u64().ok_or("invalid ny")?,
        geo["nx"].as_u64().ok_or("invalid nx")?,
    ];
    if !matches!(shape[0].checked_mul(shape[1]),Some(n) if n>0 && n<=MAX_BYTES/8) {
        return Err("invalid model shape".into());
    }
    let mut c = Controls {
        kind,
        ..Controls::default()
    };
    let schedule = if transient {
        let periods = scalar::<i32>(ar, "n_periods")?;
        if periods < 1 || shape[0] * shape[1] > MAX_BYTES / 8 / periods as u64 {
            return Err("invalid transient dimensions".into());
        }
        c.max_outer_iterations = 100;
        c.inner_head_residual_tol_min = 2.5e-6;
        c.inner_head_residual_tol_max = 2e-4;
        Some(Schedule {
            rates: read(ar, "recharge_rates", &[periods as u64])?,
            storage: Storage {
                dt: scalar(ar, "dt_days")?,
                sy: scalar(ar, "sy")?,
                ss: scalar(ar, "ss")?,
            },
        })
    } else {
        None
    };
    if contains(ar, "ghb_mask.npy") && read::<i32>(ar, "ghb_mask", &shape)?.iter().any(|m| *m != 0)
    {
        return Err("general-head boundaries are unsupported by dw".into());
    }
    let mut opts = if contains(ar, "solve_settings.npy") {
        settings(ar, "solve_settings")?
    } else {
        json!({})
    };
    let controls = opts.as_object_mut().unwrap();
    macro_rules! parse {
        ($($k:ident),+) => {$(
            if let Some(v)=controls.remove(stringify!($k)) {
                c.$k=serde_json::from_value(v).map_err(|e|format!("{} - {e}",stringify!($k)))?;
            }
        )+};
    }
    parse!(
        max_levels,
        min_coarse_cells,
        max_cycles,
        max_outer_iterations,
        check_every_no,
        nu_pre,
        nu_post,
        nu_coarse,
        rel_tol,
        abs_tol_min,
        dh_rms_tol,
        inner_forcing_eta,
        inner_head_residual_tol_min,
        inner_head_residual_tol_max,
        hclose,
        omega,
        omega_min,
        omega_max,
        max_head_change_per_outer_iteration,
        min_saturated_thickness,
        chebyshev_enabled,
        chebyshev_order,
        chebyshev_rejection_factor,
        chebyshev_reset_factor,
        cheby_lambda_min,
        cheby_lambda_max
    );
    // Initial heads are explicit. The residual floor is a diagnostic of
    // the legacy driver, not an independent steady Picard stopping rule.
    for (key, v) in controls {
        let supported = match key.as_str() {
            "formulation" => v == "unconfined",
            "unconfined_startup_mode" => v == "confined_pre_solve",
            "smoother" => {
                c.jacobi = v == "jacobi";
                c.jacobi || v == "chebyshev"
            }
            "transmissivity_relaxation_enabled" => v == false,
            "initial_saturated_thickness" | "residual_floor_tol" => true,
            _ => false,
        };
        if !supported {
            return Err(format!("unsupported solve setting {key}={v}").into());
        }
    }
    let model = Model {
        shape: shape.map(|d| d as usize),
        dx: geo["dx"].as_f64().ok_or("invalid dx")?,
        active: read(ar, "active", &shape)?,
        fixed: read(ar, "bc_mask", &shape)?,
        values: read(ar, "bc_values", &shape)?,
        conductivity: read(ar, "k_field", &shape)?,
        bottom: read(ar, "bottom", &shape)?,
        top: read(ar, "top", &shape)?,
        recharge: if transient {
            vec![0.; (shape[0] * shape[1]) as usize]
        } else {
            read(ar, "rhs_recharge", &shape)?
        },
        initial_head: read(ar, "initial_head", &shape)?,
    };
    Ok((model, c, schedule))
}

fn write_head(path: &Path, shape: &[u64], head: &[f64]) -> Result<()> {
    let mut output = BufWriter::new(File::create_new(path)?);
    let mut array = npyz::WriteOptions::<f64>::new()
        .default_dtype()
        .shape(shape)
        .writer(&mut output)
        .begin_nd()?;
    array.extend(head.iter().copied())?;
    array.finish()?;
    output.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let start = Instant::now();
    let mut args = env::args().skip(1);
    let input = args.next().ok_or(USAGE)?;
    if input == "--help" || input == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let mut threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    let mut check = false;
    let mut output = None;
    let mut profile = String::from("v");
    let mut hclose = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--threads" => threads = args.next().ok_or(USAGE)?.parse()?,
            "--hclose" => hclose = Some(args.next().ok_or(USAGE)?.parse::<f64>()?),
            "--cycle" => profile = args.next().ok_or(USAGE)?,
            "--output" => output = Some(args.next().ok_or(USAGE)?),
            "--check" => check = true,
            _ => return Err(USAGE.into()),
        }
    }
    let kind = match profile.as_str() {
        "v" | "v-input" => CycleKind::V,
        "k" => CycleKind::K,
        _ => return Err(USAGE.into()),
    };
    let mut ar = open(Path::new(&input))?;
    let (mut model, mut controls, schedule) = load(&mut ar, kind)?;
    if profile == "v" {
        controls.use_cpu_v(schedule.is_some());
    }
    if let Some(tol) = hclose {
        controls.hclose = tol;
    }
    let mut shape = model.shape.map(|d| d as u64).to_vec();
    if let Some(s) = &schedule {
        shape.insert(0, s.rates.len() as u64);
    }
    let load_s = start.elapsed().as_secs_f64();
    let t = Instant::now();
    let pool = dw_core::worker_pool(threads)?;
    let mut head = Vec::new();
    let mut diagnostics = Vec::new();
    let (mut cycles, mut outer, mut max_change, mut max_residual, mut rms) =
        (0, 0, 0_f64, 0_f64, 0_f64);
    let (mut inflow, mut outflow, mut worst) = (0., 0., 0_f64);
    let periods = schedule.as_ref().map_or(1, |s| s.rates.len());
    for p in 0..periods {
        let sol = if let Some(s) = &schedule {
            model.recharge.fill(s.rates[p]);
            pool.install(|| model.solve_step(&controls, s.storage))
        } else {
            pool.install(|| model.solve(&controls))
        }
        .map_err(|e| format!("period {} - {e}", p + 1))?;
        cycles += sol.cycles;
        outer += sol.outer_iterations;
        max_change = max_change.max(sol.max_change);
        let b = sol.balance;
        rms = rms.max(b.residual_rms);
        max_residual = max_residual.max(b.max_head_residual);
        inflow += b.inflow;
        outflow += b.outflow;
        let discrepancy = imbalance(b.inflow, b.outflow);
        worst = worst.max(discrepancy.abs());
        if schedule.is_some() {
            diagnostics.push(
                json!({"period":p+1,"outer":sol.outer_iterations,"cycles":sol.cycles,
                "sy_rate":b.sy_rate,"ss_rate":b.ss_rate,"inflow":b.inflow,"outflow":b.outflow,
                "budget_discrepancy_pct":discrepancy,"max_head_residual":b.max_head_residual}),
            );
            head.extend_from_slice(&sol.head);
            model.initial_head = sol.head;
        } else {
            head = sol.head;
        }
    }
    let solve_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let mut error = None;
    if check {
        let reference = read::<f64>(
            &mut ar,
            if schedule.is_some() {
                "heads_per_period"
            } else {
                "heads"
            },
            &shape,
        )?;
        let mut max = 0_f64;
        for (i, h) in reference.iter().enumerate() {
            if model.active[i % model.active.len()] != 0 {
                let delta = (head[i] - h).abs();
                if !delta.is_finite() || delta > 1e-3 {
                    return Err(format!("head check failed at {i}, error {delta:e} m").into());
                }
                max = max.max(delta);
            }
        }
        error = Some(max);
    }
    let check_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    if let Some(file) = output {
        write_head(Path::new(&file), &shape, &head)?;
    }
    println!(
        "{}",
        json!({
            "shape":shape, "threads":threads,"profile":profile,"hclose":controls.hclose,"load_s":load_s,
            "solve_s":solve_s,"check_s":check_s,"write_s":t.elapsed().as_secs_f64(),"total_s":start.elapsed().as_secs_f64(),
            "outer_iterations":outer,"cycles":cycles,
            "max_change":max_change,"max_head_error":error,
            "mean_inflow":inflow/periods as f64,"mean_outflow":outflow/periods as f64,
            "budget_discrepancy_pct":imbalance(inflow,outflow),"worst_abs_discrepancy_pct":worst,"max_residual_rms":rms,
            "max_head_residual":max_residual, "periods":diagnostics
        })
    );
    Ok(())
}

fn imbalance(a: f64, b: f64) -> f64 {
    if a + b == 0. {
        0.
    } else {
        200. * (a - b) / (a + b)
    }
}
