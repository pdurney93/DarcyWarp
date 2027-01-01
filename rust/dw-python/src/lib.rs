// SPDX-License-Identifier: AGPL-3.0-only
//! The boundary always takes an owned copy before releasing the GIL.
mod cycle;
mod kernels;
mod prepare;
use dw_core::lake::{LakConfig, LakForcing, LakInput};
use dw_core::uzf::{UzfConfig, UzfForcing, UzfInput, UzfState};
use dw_core::{
    sequence::{Diagnostics, Schedule},
    setup::{conductivity, Barrier, Columns, Layers, Package, Prior, StressTable},
    setup::{Channels, Period},
    *,
};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyDict,
};
use std::collections::HashMap;
type Array<'a> = PyReadonlyArray1<'a, f64>;
type Int<'a> = PyReadonlyArray1<'a, i32>;
type Indices<'a> = PyReadonlyArray1<'a, i64>;
type Mask<'a> = PyReadonlyArray1<'a, bool>;
type Pack<'a> = (Option<Indices<'a>>, Vec<Array<'a>>, Option<Indices<'a>>);
type Wells<'a> = (Indices<'a>, Array<'a>);
type Output<'a> = Bound<'a, PyArray1<f64>>;
fn arrays<const N: usize>(raw: Vec<Array<'_>>) -> PyResult<[Field; N]> {
    raw.into_iter()
        .map(data)
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| value(format!("expected {N} fields")))
}
fn indices(a: Indices<'_>) -> PyResult<Vec<i64>> {
    Ok(a.as_slice()?.to_vec())
}
fn columns(raw: Pack<'_>) -> PyResult<Columns> {
    let (cells, fields, offsets) = raw;
    Ok(Columns {
        cells: cells.map(indices).transpose()?,
        fields: fields.into_iter().map(data).collect::<PyResult<_>>()?,
        offsets: offsets.map(indices).transpose()?.unwrap_or_default(),
    })
}
fn well_data(raw: Option<Wells<'_>>) -> PyResult<(Vec<i64>, Field)> {
    match raw {
        Some((c, r)) => Ok((indices(c)?, data(r)?)),
        None => Ok((vec![], vec![])),
    }
}
type Channel<'a> = (
    Vec<Indices<'a>>,
    Vec<Array<'a>>,
    Option<Array<'a>>,
    Option<Vec<Array<'a>>>,
    [f64; 4],
);
fn channel(raw: Channel<'_>) -> PyResult<Channels> {
    let (ii, ff, ust, old, [conversion, dt, weight, depth_tolerance]) = raw;
    let [mapped, layers, rows, cols, offsets, parents, section_offsets]: [Vec<i64>; 7] = ii
        .into_iter()
        .map(indices)
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| value("expected seven stream index columns".into()))?;
    let mut ff = ff;
    let fixed_stage = if ff.len() == 7 {
        ff.pop().map(data).transpose()?
    } else {
        None
    };
    let [geometry, sections, fractions, q, lateral, rain] = arrays::<6>(ff)?;
    Ok(Channels {
        fixed_stage,
        geometry,
        mapped,
        coordinates: [layers, rows, cols],
        offsets,
        parents,
        fractions,
        upstream_fraction: ust.map(data).transpose()?,
        sections,
        section_offsets,
        forcing: [q, lateral, rain],
        previous: old.map(arrays::<2>).transpose()?,
        conversion,
        dt,
        weight,
        depth_tolerance,
    })
}
type ScheduleData<'py> = (Vec<Array<'py>>, Option<Vec<Option<Wells<'py>>>>);
fn diagnostics(
    py: Python<'_>,
    dict: &Bound<'_, PyDict>,
    d: Diagnostics,
    rows: usize,
) -> PyResult<()> {
    let result = d.report;
    if let Some((outer, increment, residual, local, strict)) = result.ims_check {
        dict.set_item("ims_outer_change", outer)?;
        dict.set_item("ims_inner_change", increment)?;
        dict.set_item("ims_inner_residual", residual)?;
        dict.set_item("local_balance_valid", local)?;
        dict.set_item("strict_device_accepted", strict)?;
        dict.set_item("ims_closed", true)?;
    }
    dict.set_item("outer_iterations", result.outer)?;
    dict.set_item("krylov_iterations", result.iterations)?;
    dict.set_item("trials", result.trials)?;
    dict.set_item("dry_source_cells", result.dry_source_cells)?;
    dict.set_item("seeded_cells", result.seeded_cells)?;
    dict.set_item("stalled_seeds", result.stalled_seeds)?;
    dict.set_item("shifted_corrections", result.shifted_corrections)?;
    dict.set_item("datum_corrections", result.datum_corrections)?;
    dict.set_item("dry_zero_rows", result.dry_zero_rows)?;
    dict.set_item("true_linear_relative", result.relative)?;
    dict.set_item("forward_linear_tolerance", result.forward_tol)?;
    dict.set_item("krylov_method", if result.pcg { "PCG" } else { "FGMRES" })?;
    dict.set_item(
        "preconditioner",
        if result.vertical_lines {
            "packed vertical-line V-cycle"
        } else {
            "packed point V-cycle"
        },
    )?;
    dict.set_item("physical_rms", d.physical)?;
    dict.set_item("relative_cell_imbalance", d.relative)?;
    dict.set_item("head_rms", d.head_rms)?;
    dict.set_item("max_cell_residual", d.worst)?;
    dict.set_item("signed_imbalance", d.signed)?;
    dict.set_item("free_rows", rows)?;
    dict.set_item("seconds", d.seconds)?;
    dict.set_item("streams", d.streams.into_pyarray(py))?;
    Ok(())
}
fn runtime(e: String) -> PyErr {
    PyRuntimeError::new_err(e)
}
fn value(e: String) -> PyErr {
    PyValueError::new_err(e)
}
fn data(a: Array<'_>) -> PyResult<Vec<f64>> {
    Ok(a.as_slice()?.to_vec())
}
fn fields<'py>(py: Python<'py>, a: Action) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (k, x) in a.values {
        dict.set_item(k, x.into_pyarray(py))?;
    }
    dict.set_item("iterations", a.iterations)?;
    dict.set_item("relative", a.relative)?;
    Ok(dict)
}
#[pyclass]
struct Regularization {
    prior: Prior,
    owner: u64,
    epoch: u64,
}
#[pyclass]
struct Checkpoint {
    snap: Snapshot,
    owner: u64,
    epoch: u64,
}
#[pymethods]
impl Checkpoint {
    #[getter]
    fn memory_bytes(&self) -> usize {
        self.snap.memory_bytes()
    }
}
#[pyclass]
struct Engine {
    model: Model,
    stresses: StressTable,
    owner: u64,
    epoch: u64,
}

fn dict_item<'py>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(key)?
        .ok_or_else(|| value(format!("missing package field {key}")))
}
fn fvec(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    let obj = dict_item(d, key)?;
    let arr = obj.extract::<PyReadonlyArray1<'_, f64>>()?;
    Ok(arr.as_slice()?.to_vec())
}
fn ivec(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<i64>> {
    let obj = dict_item(d, key)?;
    let arr = obj.extract::<PyReadonlyArray1<'_, i64>>()?;
    Ok(arr.as_slice()?.to_vec())
}
fn uvec(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<usize>> {
    Ok(ivec(d, key)?.into_iter().map(|v| v as usize).collect())
}
fn uvec_to_i32(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<i32>> {
    Ok(ivec(d, key)?.into_iter().map(|v| v as i32).collect())
}
fn scalar_f64(d: &Bound<'_, PyDict>, key: &str) -> PyResult<f64> {
    dict_item(d, key)?.extract::<f64>()
}
fn scalar_i32(d: &Bound<'_, PyDict>, key: &str) -> PyResult<i32> {
    dict_item(d, key)?.extract::<i32>()
}
fn scalar_usize(d: &Bound<'_, PyDict>, key: &str) -> PyResult<usize> {
    dict_item(d, key)?.extract::<usize>()
}
fn scalar_bool(d: &Bound<'_, PyDict>, key: &str) -> PyResult<bool> {
    dict_item(d, key)?.extract::<bool>()
}
fn uzf_input(d: &Bound<'_, PyDict>) -> PyResult<UzfInput> {
    Ok(UzfInput {
        config: UzfConfig {
            cell: uvec(d, "cell")?,
            landflag: uvec_to_i32(d, "landflag")?,
            below: ivec(d, "below")?,
            surfdep: fvec(d, "surfdep")?,
            vks: fvec(d, "vks")?,
            thtr: fvec(d, "thtr")?,
            thts: fvec(d, "thts")?,
            thti: fvec(d, "thti")?,
            eps: fvec(d, "eps")?,
            area: fvec(d, "area")?,
            celtop: fvec(d, "celtop")?,
            celbot: fvec(d, "celbot")?,
            ntrail: scalar_usize(d, "ntrail")?,
            capacity: scalar_usize(d, "capacity")?,
            stride: scalar_usize(d, "stride")?,
        },
        forcing: UzfForcing {
            finf: fvec(d, "finf")?,
            pet: fvec(d, "pet")?,
            extdp: fvec(d, "extdp")?,
            extwc: fvec(d, "extwc")?,
            ha: fvec(d, "ha")?,
            hroot: fvec(d, "hroot")?,
            rootact: fvec(d, "rootact")?,
            ietflag: scalar_i32(d, "ietflag")?,
            igwetflag: scalar_i32(d, "igwetflag")?,
            iseepflag: scalar_i32(d, "iseepflag")?,
            steady: scalar_bool(d, "steady")?,
            reset_waves: scalar_bool(d, "reset_waves")?,
            dt: scalar_f64(d, "dt")?,
            feps1: scalar_f64(d, "feps1")?,
            feps2: scalar_f64(d, "feps2")?,
        },
        state: UzfState {
            dp: fvec(d, "dp")?,
            th: fvec(d, "th")?,
            fl: fvec(d, "fl")?,
            sp: fvec(d, "sp")?,
            nwav: uvec(d, "nwav")?,
            watabold: fvec(d, "watabold")?,
            wcold: fvec(d, "wcold")?,
            landtop: fvec(d, "landtop")?,
            petmax: fvec(d, "petmax")?,
        },
    })
}
fn lak_input(d: &Bound<'_, PyDict>) -> PyResult<LakInput> {
    Ok(LakInput {
        config: LakConfig {
            nlakes: scalar_usize(d, "nlakes")?,
            noutlets: scalar_usize(d, "noutlets")?,
            conn_lake: uvec(d, "conn_lake")?,
            conn_cell: uvec(d, "conn_cell")?,
            conn_offsets: uvec(d, "conn_offsets")?,
            ictype: uvec_to_i32(d, "ictype")?,
            telev: fvec(d, "telev")?,
            belev: fvec(d, "belev")?,
            warea0: fvec(d, "warea0")?,
            sarea0: fvec(d, "sarea0")?,
            satcond: fvec(d, "satcond")?,
            icelltype: uvec_to_i32(d, "icelltype")?,
            lakebot: fvec(d, "lakebot")?,
            laketop: fvec(d, "laketop")?,
            sareamax: fvec(d, "sareamax")?,
            tab_offsets: uvec(d, "tab_offsets")?,
            tabstage: fvec(d, "tabstage")?,
            tabvolume: fvec(d, "tabvolume")?,
            tabsarea: fvec(d, "tabsarea")?,
            tabwarea: fvec(d, "tabwarea")?,
            lakein: uvec(d, "lakein")?,
            lakeout: ivec(d, "lakeout")?,
            iouttype: uvec_to_i32(d, "iouttype")?,
            convlength: scalar_f64(d, "convlength")?,
            convtime: scalar_f64(d, "convtime")?,
            outdmax: scalar_f64(d, "outdmax")?,
            igwhcopt: scalar_i32(d, "igwhcopt")?,
            inewton: scalar_i32(d, "inewton")?,
            maxlakit: scalar_usize(d, "maxlakit")?,
            dmaxchg: scalar_f64(d, "dmaxchg")?,
            delh: scalar_f64(d, "delh")?,
            layer_stride: scalar_usize(d, "layer_stride")?,
            ncells: scalar_usize(d, "ncells")?,
        },
        forcing: LakForcing {
            iboundpak: uvec_to_i32(d, "iboundpak")?,
            stage_spec: fvec(d, "stage_spec")?,
            rainfall: fvec(d, "rainfall")?,
            evaporation: fvec(d, "evaporation")?,
            runoff: fvec(d, "runoff")?,
            inflow: fvec(d, "inflow")?,
            withdrawal: fvec(d, "withdrawal")?,
            outrate: fvec(d, "outrate")?,
            outinvert: fvec(d, "outinvert")?,
            outwidth: fvec(d, "outwidth")?,
            outrough: fvec(d, "outrough")?,
            outslope: fvec(d, "outslope")?,
            gwfiss: scalar_i32(d, "gwfiss")?,
            dt: scalar_f64(d, "dt")?,
        },
        stage: fvec(d, "stage")?,
    })
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature=(shape,dx,dy,interfaces,masks,k,barriers,threads,amt_hmk=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        shape: [usize; 3],
        dx: Array<'_>,
        dy: Array<'_>,
        interfaces: Array<'_>,
        masks: Vec<Mask<'_>>,
        k: Vec<Array<'_>>,
        barriers: Vec<Barrier>,
        threads: usize,
        amt_hmk: bool,
    ) -> PyResult<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static ID: AtomicU64 = AtomicU64::new(1);
        if !(2..=3).contains(&masks.len()) {
            return Err(value(
                "expected active and fixed masks, optional pass-through".into(),
            ));
        }
        let layers = Layers {
            shape,
            dx: data(dx)?,
            dy: data(dy)?,
            interfaces: data(interfaces)?,
            active: masks[0].as_slice()?.to_vec(),
            fixed: masks[1].as_slice()?.to_vec(),
            pass_through: if masks.len() == 3 {
                Some(masks[2].as_slice()?.to_vec())
            } else {
                None
            },
            barriers,
        };
        let k = arrays::<3>(k)?;
        let model = py
            .detach(move || {
                let grid = layers.grid()?;
                let values = dw_core::setup::conductivity(
                    grid.status.len(),
                    k.each_ref().map(Vec::as_slice),
                )?;
                Model::with_averaging(grid, values, threads, amt_hmk)
            })
            .map_err(value)?;
        Ok(Self {
            model,
            owner: ID.fetch_add(1, Ordering::Relaxed),
            epoch: 0,
            stresses: StressTable::default(),
        })
    }
    #[getter]
    fn hierarchy_setup_seconds(&self) -> f64 {
        self.model.hierarchy_setup_seconds()
    }
    fn receivers<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<bool>> {
        self.model.recharge_receivers().into_pyarray(py)
    }
    fn column_values<'py>(&self, py: Python<'py>, field: Array<'py>) -> PyResult<Output<'py>> {
        Ok(self
            .model
            .column_values(field.as_slice()?)
            .map_err(value)?
            .into_pyarray(py))
    }
    fn check_field(&self, name: &str, field: Array<'_>) -> PyResult<()> {
        self.model
            .check_field(name, field.as_slice()?)
            .map_err(value)
    }
    fn boundary<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        raw: Vec<Array<'py>>,
        uniform: bool,
        mask: Option<Mask<'py>>,
    ) -> PyResult<Vec<Output<'py>>> {
        let kind = match name {
            "ghb" => Package::Ghb,
            "drn" => Package::Drn,
            "riv" => Package::Riv,
            _ => return Err(value("invalid package".into())),
        };
        let fields = raw.into_iter().map(data).collect::<PyResult<Vec<_>>>()?;
        let selected = if let Some(m) = mask {
            Some(m.as_slice()?.to_vec())
        } else {
            None
        };
        let fields = py
            .detach(|| {
                self.model
                    .boundary(kind, fields, uniform, selected.as_deref())
            })
            .map_err(value)?;
        Ok(fields.into_iter().map(|v| v.into_pyarray(py)).collect())
    }
    fn prepare_stresses(
        &mut self,
        py: Python<'_>,
        packages: Vec<Option<Pack<'_>>>,
    ) -> PyResult<[usize; 4]> {
        let raw = packages
            .into_iter()
            .map(|p| p.map(columns).transpose())
            .collect::<PyResult<Vec<_>>>()?
            .try_into()
            .map_err(|_| value("expected four packages".into()))?;
        self.stresses = py.detach(|| self.model.stress_table(raw)).map_err(value)?;
        Ok(self.stresses.ends)
    }
    fn update_k(&mut self, py: Python<'_>, fields: Vec<Array<'_>>) -> PyResult<()> {
        let k = arrays::<3>(fields)?;
        py.detach(|| {
            self.model.update_k(conductivity(
                self.model.size(),
                k.each_ref().map(Vec::as_slice),
            )?)
        })
        .map_err(value)?;
        self.epoch += 1;
        Ok(())
    }
    fn log_update<'py>(
        &mut self,
        py: Python<'py>,
        z: Array<'py>,
        w: Array<'py>,
    ) -> PyResult<(Vec<Output<'py>>, Regularization)> {
        let (z, w) = (data(z)?, data(w)?);
        let (k, prior) = py
            .detach(|| -> dw_core::Result<_> {
                let prior = self.model.update_log_k(&z, &w)?;
                Ok((self.model.conductivity_fields(), prior))
            })
            .map_err(value)?;
        self.epoch += 1;
        Ok((
            k.into_iter().map(|x| x.into_pyarray(py)).collect(),
            Regularization {
                prior,
                owner: self.owner,
                epoch: self.epoch,
            },
        ))
    }
    fn forcing_direction<'py>(
        &self,
        py: Python<'py>,
        rhs: Array<'py>,
        r: Array<'py>,
        wells: Option<Wells<'py>>,
    ) -> PyResult<Output<'py>> {
        let (coords, q) = well_data(wells)?;
        let (rhs, r) = (data(rhs)?, data(r)?);
        let f = py
            .detach(|| {
                self.model
                    .forcing(rhs, 1., &r, &self.model.well_cells(&coords)?, &q)
            })
            .map_err(value)?;
        Ok(f.source.into_pyarray(py))
    }
    fn forcing_transpose<'py>(
        &self,
        py: Python<'py>,
        source: Array<'py>,
        coords: Option<Indices<'py>>,
    ) -> PyResult<(Output<'py>, Output<'py>)> {
        let coords = coords.map(indices).transpose()?.unwrap_or_default();
        let s = data(source)?;
        let (r, q) = py
            .detach(|| {
                self.model
                    .forcing_transpose(&s, &self.model.well_cells(&coords)?)
            })
            .map_err(value)?;
        Ok((r.into_pyarray(py), q.into_pyarray(py)))
    }
    #[getter]
    fn revision(&self) -> u64 {
        self.model.revision()
    }
    fn checkpoint(&self) -> PyResult<Checkpoint> {
        Ok(Checkpoint {
            snap: self.model.checkpoint().map_err(runtime)?,
            owner: self.owner,
            epoch: self.epoch,
        })
    }
    fn workspace(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            model: py.detach(|| self.model.workspace()).map_err(runtime)?,
            stresses: StressTable::default(),
            owner: self.owner,
            epoch: self.epoch,
        })
    }
    fn restore(&mut self, py: Python<'_>, saved: &Checkpoint) -> PyResult<()> {
        if self.owner != saved.owner || self.epoch != saved.epoch {
            return Err(value("stale or unrelated checkpoint".into()));
        }
        py.detach(|| self.model.restore(&saved.snap))
            .map_err(runtime)
    }
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature=(raw,types,dt,forcing,channels,limits,tolerances,gmres,audit,schedule,compensated=false,forward_tol=None,ims=None,uzf=None,lak=None,mvr=None,drn_depths=None,previous_low=None))]
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        raw: Vec<Array<'py>>,
        types: Int<'py>,
        dt: f64,
        forcing: (f64, Array<'py>, Option<Wells<'py>>),
        channels: Vec<Channel<'py>>,
        limits: [usize; 3],
        tolerances: [f64; 5],
        gmres: bool,
        audit: bool,
        schedule: Option<ScheduleData<'py>>,
        compensated: bool,
        forward_tol: Option<f64>,
        ims: Option<[f64; 4]>,
        uzf: Option<Vec<Bound<'py, PyDict>>>,
        lak: Option<Vec<Bound<'py, PyDict>>>,
        mvr: Option<Vec<dw_core::mover::Record>>,
        drn_depths: Option<Vec<f64>>,
        previous_low: Option<Array<'py>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if (mvr.is_some()
            || drn_depths.is_some()
            || uzf.as_ref().is_some_and(|v| !v.is_empty())
            || lak.as_ref().is_some_and(|v| !v.is_empty()))
            && (compensated || schedule.is_some())
        {
            return Err(value(
                "UZF and LAK require ordinary Rust solves without schedules".into(),
            ));
        }
        if compensated && schedule.is_some() {
            return Err(value("compensated heads do not support schedules".into()));
        }
        let [initial, fixed, rhs, ghb, ghb_head, previous, ss, sy] = arrays::<8>(raw)?;
        let (factor, r, entries) = forcing;
        let (wells, rates) = well_data(entries)?;
        let p = Period {
            initial,
            fixed,
            rhs,
            factor: Some(factor),
            depth: data(r)?,
            wells,
            rates,
            ghb,
            ghb_head,
            previous,
            ss,
            sy,
            convertible: types.as_slice()?.to_vec(),
            dt,
            channels: channels.into_iter().map(channel).collect::<PyResult<_>>()?,
        };
        let [max_outer, max_linear, restart] = limits;
        let [relative, absolute, head_tol, linear_tol, polish_fraction] = tolerances;
        let opts = Controls {
            ims,
            max_outer,
            max_linear,
            restart,
            relative,
            absolute,
            head_tol,
            linear_tol,
            forward_tol,
            force_gmres: gmres,
            polish_fraction,
        };
        if let Some((fields, entries)) = schedule {
            if audit {
                return Err(value("independent checks require individual solves".into()));
            }
            let [times, factors, depths] = arrays::<3>(fields)?;
            let wells = entries
                .map(|v| v.into_iter().map(well_data).collect::<PyResult<_>>())
                .transpose()?;
            let config = Schedule {
                times,
                factors,
                depths,
                wells,
            };
            let trajectory = py
                .detach(|| self.model.march(p, &self.stresses, opts, config))
                .map_err(runtime)?;
            let dict = PyDict::new(py);
            let mut periods = Vec::with_capacity(trajectory.periods.len());
            for d in trajectory.periods {
                let record = PyDict::new(py);
                diagnostics(py, &record, d, self.model.rows())?;
                periods.push(record);
            }
            dict.set_item("periods", periods)?;
            dict.set_item("head", trajectory.heads.into_pyarray(py))?;
            dict.set_item("order", trajectory.order.into_pyarray(py))?;
            dict.set_item("recharge", trajectory.last_recharge.into_pyarray(py))?;
            return Ok(dict);
        }
        let prepared = py
            .detach(|| self.model.prepare_period(p, &self.stresses))
            .map_err(value)?;
        let mut s = prepared.step;
        if let Some(low) = previous_low {
            s.previous_low = data(low)?;
        }
        if let Some(u) = uzf {
            s.uzf = u.iter().map(uzf_input).collect::<PyResult<_>>()?;
        }
        if let Some(l) = lak {
            s.lak = l.iter().map(lak_input).collect::<PyResult<_>>()?;
        }
        let order = prepared.order;
        if let Some(rows) = mvr {
            s.mvr = dw_core::mover::compile(rows, &order, &s).map_err(value)?;
        }
        if let Some(depths) = drn_depths {
            if s.stresses.iter().take_while(|t| t.kind == 0).count() != depths.len() {
                return Err(value("incorrect drain depth count".into()));
            }
            for (t, b) in s.stresses.iter_mut().zip(depths) {
                t.values[2] = b;
            }
        }
        let checked = audit.then(|| s.source.clone());
        let result = py
            .detach(|| {
                if compensated {
                    self.model.solve_compensated(s, opts)
                } else {
                    self.model.solve(s, opts)
                }
            })
            .map_err(runtime)?;
        let a = self.model.state().map_err(runtime)?;
        let dict = PyDict::new(py);
        dict.set_item("head", a.head.clone().into_pyarray(py))?;
        if compensated {
            dict.set_item("head_low", a.head_low.clone().into_pyarray(py))?;
        }
        dict.set_item("recharge", prepared.recharge.into_pyarray(py))?;
        if !a.moved.is_empty() {
            dict.set_item("mvr_rates", a.moved.clone().into_pyarray(py))?;
        }
        if !a.uzf.is_empty() {
            let mut dp = Vec::new();
            let mut th = Vec::new();
            let mut fl = Vec::new();
            let mut sp = Vec::new();
            let mut nwav = Vec::new();
            let mut watabold = Vec::new();
            let mut wcold = Vec::new();
            let mut landtop = Vec::new();
            let mut petmax = Vec::new();
            let mut applied = Vec::new();
            let mut infiltration = Vec::new();
            let mut rejected = Vec::new();
            let mut percolation = Vec::new();
            let mut recharge = Vec::new();
            let mut gwet = Vec::new();
            let mut gwd = Vec::new();
            let mut uzet = Vec::new();
            let mut qsto = Vec::new();
            let mut sv = Vec::new();
            let mut outflow = Vec::new();
            for u in &a.uzf {
                dp.extend_from_slice(&u.next.dp);
                th.extend_from_slice(&u.next.th);
                fl.extend_from_slice(&u.next.fl);
                sp.extend_from_slice(&u.next.sp);
                nwav.extend(u.next.nwav.iter().map(|&v| v as i64));
                watabold.extend_from_slice(&u.next.watabold);
                wcold.extend_from_slice(&u.next.wcold);
                landtop.extend_from_slice(&u.next.landtop);
                petmax.extend_from_slice(&u.next.petmax);
                applied.extend_from_slice(&u.applied);
                infiltration.extend_from_slice(&u.infiltration);
                rejected.extend_from_slice(&u.rejected);
                percolation.extend_from_slice(&u.percolation);
                recharge.extend_from_slice(&u.recharge);
                gwet.extend_from_slice(&u.gwet);
                gwd.extend_from_slice(&u.gwd);
                uzet.extend_from_slice(&u.uzet);
                qsto.extend_from_slice(&u.qsto);
                sv.extend_from_slice(&u.storage_volume);
                outflow.extend_from_slice(&u.outflow_gw);
            }
            dict.set_item("uzf_next_dp", dp.into_pyarray(py))?;
            dict.set_item("uzf_next_th", th.into_pyarray(py))?;
            dict.set_item("uzf_next_fl", fl.into_pyarray(py))?;
            dict.set_item("uzf_next_sp", sp.into_pyarray(py))?;
            dict.set_item("uzf_next_nwav", nwav.into_pyarray(py))?;
            dict.set_item("uzf_next_watabold", watabold.into_pyarray(py))?;
            dict.set_item("uzf_next_wcold", wcold.into_pyarray(py))?;
            dict.set_item("uzf_next_landtop", landtop.into_pyarray(py))?;
            dict.set_item("uzf_next_petmax", petmax.into_pyarray(py))?;
            dict.set_item("uzf_applied", applied.into_pyarray(py))?;
            dict.set_item("uzf_infiltration", infiltration.into_pyarray(py))?;
            dict.set_item("uzf_rejected", rejected.into_pyarray(py))?;
            dict.set_item("uzf_percolation", percolation.into_pyarray(py))?;
            dict.set_item("uzf_recharge", recharge.into_pyarray(py))?;
            dict.set_item("uzf_gwet", gwet.into_pyarray(py))?;
            dict.set_item("uzf_gwd", gwd.into_pyarray(py))?;
            dict.set_item("uzf_uzet", uzet.into_pyarray(py))?;
            dict.set_item("uzf_qsto", qsto.into_pyarray(py))?;
            dict.set_item("uzf_storage_volume", sv.into_pyarray(py))?;
            dict.set_item("uzf_outflow_gw", outflow.into_pyarray(py))?;
        }
        if !a.lak.is_empty() {
            let mut stage = Vec::new();
            let mut conn_cell = Vec::new();
            let mut simoutrate = Vec::new();
            let mut outflow = Vec::new();
            let mut qsto = Vec::new();
            let mut volume = Vec::new();
            let mut chterm = Vec::new();
            let mut residual = Vec::new();
            let mut precip = Vec::new();
            let mut evap = Vec::new();
            let mut withr = Vec::new();
            let mut ext_outlet = Vec::new();
            for l in &a.lak {
                stage.extend_from_slice(&l.stage);
                conn_cell.extend(l.conn_cell.iter().map(|&v| v as i64));
                simoutrate.extend_from_slice(&l.simoutrate);
                outflow.extend_from_slice(&l.outflow_gw);
                qsto.extend_from_slice(&l.qsto);
                volume.extend_from_slice(&l.volume);
                chterm.extend_from_slice(&l.chterm);
                residual.extend_from_slice(&l.residual);
                precip.extend_from_slice(&l.precip);
                evap.extend_from_slice(&l.evap);
                withr.extend_from_slice(&l.withr);
                ext_outlet.extend_from_slice(&l.ext_outlet);
            }
            dict.set_item("lak_next_stage", stage.into_pyarray(py))?;
            dict.set_item("lak_conn_cell", conn_cell.into_pyarray(py))?;
            dict.set_item("lak_simoutrate", simoutrate.into_pyarray(py))?;
            dict.set_item("lak_outflow_gw", outflow.into_pyarray(py))?;
            dict.set_item("lak_qsto", qsto.into_pyarray(py))?;
            dict.set_item("lak_volume", volume.into_pyarray(py))?;
            dict.set_item("lak_chterm", chterm.into_pyarray(py))?;
            dict.set_item("lak_residual", residual.into_pyarray(py))?;
            dict.set_item("lak_precip", precip.into_pyarray(py))?;
            dict.set_item("lak_evap", evap.into_pyarray(py))?;
            dict.set_item("lak_withr", withr.into_pyarray(py))?;
            dict.set_item("lak_ext_outlet", ext_outlet.into_pyarray(py))?;
        }
        if let Some(source) = checked {
            dict.set_item("source", source.into_pyarray(py))?;
            dict.set_item("gross", prepared.gross.into_pyarray(py))?;
        }
        dict.set_item("order", order.into_pyarray(py))?;
        diagnostics(
            py,
            &dict,
            self.model.diagnostics(result, 0.).map_err(runtime)?,
            self.model.rows(),
        )?;
        Ok(dict)
    }
    fn coupled_budget<'py>(
        &self,
        py: Python<'py>,
        recharge: Array<'py>,
        wells: Option<Wells<'py>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let r = data(recharge)?;
        let (coords, rates) = well_data(wells)?;
        let b = py
            .detach(|| {
                self.model
                    .coupled_budget(r, &self.model.well_cells(&coords)?, &rates)
            })
            .map_err(runtime)?;
        let dict = PyDict::new(py);
        let storage = self.model.state().map_err(runtime)?.storage.clone();
        for (k, v) in [
            ("residual", b.residual),
            ("gross", b.gross),
            ("chd", b.chd),
            ("storage", storage),
        ] {
            dict.set_item(k, v.into_pyarray(py))?;
        }
        Ok(dict)
    }
    fn matches_head(&self, head: Array<'_>) -> PyResult<bool> {
        Ok(head.as_slice()? == self.model.state().map_err(runtime)?.head.as_slice())
    }
    fn stress_rates<'py>(
        &self,
        py: Python<'py>,
        kind: usize,
        per_cell: bool,
    ) -> PyResult<Output<'py>> {
        let state = self.model.state().map_err(runtime)?;
        let table = &self.stresses;
        if kind >= table.ends.len() || table.rows.len() != state.stress.len() {
            return Err(value("invalid stress table or package".into()));
        }
        let start = if kind == 0 { 0 } else { table.ends[kind - 1] };
        let stop = table.ends[kind];
        let rates = &state.stress[start..stop];
        if !per_cell {
            return Ok(rates.to_vec().into_pyarray(py));
        }
        let mut sum = vec![0.; self.model.size()];
        for (row, q) in table.rows[start..stop].iter().zip(rates) {
            sum[row.cell] += q;
        }
        Ok(sum.into_pyarray(py))
    }
    fn budget<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let a = self.model.state().map_err(runtime)?;
        let dict = PyDict::new(py);
        let e = py.detach(|| self.model.exchanges()).map_err(runtime)?;
        for (name, v) in [
            ("flux", e.flux),
            ("source", e.source),
            ("ghb", e.ghb),
            ("chd", e.chd),
            ("residual", e.residual),
        ] {
            dict.set_item(name, v.into_pyarray(py))?;
        }
        for (name, v) in [("storage", &a.storage), ("stress", &a.stress)] {
            dict.set_item(name, v.clone().into_pyarray(py))?;
        }
        Ok(dict)
    }
    fn action<'py>(
        &mut self,
        py: Python<'py>,
        seeds: HashMap<String, Array<'py>>,
        keys: Vec<String>,
        reverse: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = seeds
            .into_iter()
            .map(|(k, v)| Ok((k, data(v)?)))
            .collect::<PyResult<Fields>>()?;
        fields(
            py,
            py.detach(|| self.model.action(&d, &keys, reverse))
                .map_err(runtime)?,
        )
    }
    fn objective_gradient<'py>(
        &mut self,
        py: Python<'py>,
        residual: Array<'py>,
        weights: Array<'py>,
        keys: Vec<String>,
    ) -> PyResult<(f64, Bound<'py, PyDict>)> {
        let (r, w) = (data(residual)?, data(weights)?);
        let (cost, a) = py
            .detach(|| self.model.objective_gradient(&r, &w, &keys))
            .map_err(runtime)?;
        Ok((cost, fields(py, a)?))
    }
    fn history_gradient<'py>(
        &self,
        py: Python<'py>,
        periods: Vec<(f64, f64)>,
        observations: Vec<(usize, usize, f64, f64)>,
        block: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let x = py
            .detach(|| self.model.history_gradient(&periods, &observations, block))
            .map_err(runtime)?;
        let d = PyDict::new(py);
        let gradients = PyDict::new(py);
        for (k, v) in x.gradient {
            gradients.set_item(k, v.into_pyarray(py))?;
        }
        d.set_item("gradient", gradients)?;
        d.set_item("cost", x.cost)?;
        d.set_item("simulated", x.simulated.into_pyarray(py))?;
        d.set_item("replayed", x.replayed)?;
        d.set_item("peak_checkpoints", x.peak_checkpoints)?;
        d.set_item("worst_rms", x.worst_rms)?;
        Ok(d)
    }
    #[pyo3(signature=(observations,prior=None))]
    fn log_k_gradient<'py>(
        &mut self,
        py: Python<'py>,
        observations: Vec<(usize, f64, f64)>,
        prior: Option<&Regularization>,
    ) -> PyResult<(f64, Output<'py>)> {
        if prior.is_some_and(|p| p.owner != self.owner || p.epoch != self.epoch) {
            return Err(value("stale prior".into()));
        }
        let (cost, x) = py
            .detach(|| {
                let (loss, g) = self.model.log_k_gradient(&observations)?;
                match prior {
                    Some(p) => p.prior.combine(loss, g),
                    None => Ok((loss, g)),
                }
            })
            .map_err(runtime)?;
        Ok((cost, x.into_pyarray(py)))
    }
}
#[pymodule]
fn darcywarp_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    prepare::register(m)?;
    m.add("DEFAULT_WORKERS", DEFAULT_WORKERS)?;
    m.add("PACKED_VERTICAL_LINES", true)?;
    m.add_class::<Engine>()?;
    m.add_class::<kernels::KernelPool>()?;
    m.add_class::<cycle::KCycle2D>()?;
    m.add_class::<cycle::VFCG2D>()?;
    m.add_class::<Catchment>()?;
    m.add_class::<Overlap>()?;
    m.add_function(wrap_pyfunction!(demand, m)?)?;
    m.add_class::<Checkpoint>()?;
    Ok(())
}

// Coupled work shares the groundwater model's pool, including sensitivity
// replays. Leave standalone and one-worker calls on the caller's thread.
fn coupled<T: Send>(pool: Option<&ThreadPool>, f: impl FnOnce() -> T + Send) -> T {
    match pool {
        Some(p) if p.current_num_threads() > 1 => p.install(f),
        _ => f(),
    }
}

#[pyclass]
struct Catchment {
    pool: Option<std::sync::Arc<ThreadPool>>,
    terrain: land::Terrain,
    trace: Option<land::DelayTrace>,
}
#[pymethods]
impl Catchment {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (shape, controls, geometry, active, bx, by, engine=None))]
    fn new(
        py: Python<'_>,
        shape: [usize; 3],
        controls: [f64; 3],
        geometry: Vec<Array<'_>>,
        active: Mask<'_>,
        bx: Indices<'_>,
        by: Indices<'_>,
        engine: Option<&Engine>,
    ) -> PyResult<Self> {
        let [dx, maximum_dt, cfl] = controls;
        let [elevation, manning] = arrays::<2>(geometry)?;
        let raster = terrain::Raster {
            shape,
            elevation,
            manning,
            active: active.as_slice()?.to_vec(),
            boundaries: [indices(bx)?, indices(by)?],
        };
        let terrain = py
            .detach(|| land::Terrain::from_dem(raster, dx, maximum_dt, cfl))
            .map_err(value)?;
        Ok(Self {
            terrain,
            pool: engine.map(|e| e.model.worker_pool()),
            trace: None,
        })
    }
    /// Diagnostic copies in the same order as the independent geometry.
    fn geometry<'py>(&self, py: Python<'py>) -> Vec<Output<'py>> {
        let t = &self.terrain;
        [&t.relief[..], &t.levels, &t.breaks, t.lanes.as_flattened()]
            .into_iter()
            .map(|v| v.to_vec().into_pyarray(py))
            .collect()
    }
    fn track_delay(&mut self) {
        self.trace = Some(land::DelayTrace::new(self.terrain.relief.len()));
    }
    fn delay_change<'py>(
        &mut self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, usize)> {
        let (x, count) = self
            .trace
            .as_mut()
            .ok_or_else(|| value("enable delay tracking first".into()))?
            .take()
            .map_err(runtime)?;
        Ok((x.into_pyarray(py), count))
    }
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        depth: Array<'py>,
        inputs: Vec<Array<'py>>,
        seconds: f64,
        day_end: bool,
        local: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inputs = inputs
            .into_iter()
            .map(data)
            .collect::<PyResult<Vec<_>>>()?
            .try_into()
            .map_err(|_| value("expected 16 soil arrays".into()))?;
        let depth = data(depth)?;
        let s = py
            .detach(|| {
                coupled(self.pool.as_deref(), || {
                    self.terrain.soil_step(
                        depth,
                        inputs,
                        seconds,
                        day_end,
                        local,
                        self.trace.as_mut(),
                    )
                })
            })
            .map_err(runtime)?;
        let d = PyDict::new(py);
        for (k, v) in [
            ("smd", s.smd),
            ("mobile", s.mobile),
            ("vadose", s.vadose),
            ("daily", s.daily_et),
            ("root", s.root),
            ("recharge", s.recharge),
            ("percolation", s.percolation),
            ("depth", s.surface.depth),
            ("uptake", s.surface.uptake),
            ("direct", s.surface.direct),
            ("faces", s.surface.faces),
        ] {
            d.set_item(k, v.into_pyarray(py))?;
        }
        d.set_item("steps", s.surface.steps)?;
        Ok(d)
    }
}
type Pair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);
#[pyfunction(signature = (inputs, priority, controls, season, engine=None))]
fn demand<'py>(
    py: Python<'py>,
    inputs: Vec<Array<'py>>,
    priority: Vec<usize>,
    controls: [f64; 6],
    season: bool,
    engine: Option<&Engine>,
) -> PyResult<Pair<'py>> {
    let [smd, paw, days, shares, limits]: [Field; 5] = inputs
        .into_iter()
        .map(data)
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| value("expected demand inputs".into()))?;
    let pool = engine.map(|e| e.model.worker_pool());
    let (req, alloc) = py
        .detach(|| {
            coupled(pool.as_deref(), || {
                land::demand(
                    [smd, paw, days],
                    &priority,
                    shares,
                    limits,
                    controls,
                    season,
                )
            })
        })
        .map_err(value)?;
    Ok((req.into_pyarray(py), alloc.into_pyarray(py)))
}

#[pyclass]
struct Overlap {
    map: projection::Projection,
}
#[pymethods]
impl Overlap {
    #[new]
    fn new(
        py: Python<'_>,
        edges: Vec<Array<'_>>,
        active: Mask<'_>,
        receivers: Mask<'_>,
    ) -> PyResult<Self> {
        let edges = arrays::<4>(edges)?;
        let (a, b) = (active.as_slice()?.to_vec(), receivers.as_slice()?.to_vec());
        let map = py
            .detach(|| projection::Projection::new(edges.each_ref().map(Vec::as_slice), a, b))
            .map_err(value)?;
        Ok(Self { map })
    }
    fn volumes<'py>(&self, py: Python<'py>, field: Array<'py>) -> PyResult<Output<'py>> {
        let v = data(field)?;
        Ok(py
            .detach(|| self.map.volumes(&v))
            .map_err(value)?
            .into_pyarray(py))
    }
    fn transpose<'py>(&self, py: Python<'py>, field: Array<'py>) -> PyResult<Output<'py>> {
        let v = data(field)?;
        Ok(py
            .detach(|| self.map.transpose(&v))
            .map_err(value)?
            .into_pyarray(py))
    }
    fn clear(
        &self,
        py: Python<'_>,
        engine: &Engine,
        raw: Vec<Array<'_>>,
        convertible: Mask<'_>,
        minimum: f64,
    ) -> PyResult<bool> {
        let [head, z, roots] = arrays::<3>(raw)?;
        let c = convertible.as_slice()?.to_vec();
        py.detach(|| {
            self.map
                .clear(&engine.model, &head, &c, &z, &roots, minimum)
        })
        .map_err(value)
    }
}
