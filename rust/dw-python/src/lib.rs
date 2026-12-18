// SPDX-License-Identifier: AGPL-3.0-only
//! The boundary always takes an owned copy before releasing the GIL.
use dw_core::{
    routing::{Network, Reach},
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
type Record = (usize, usize, [f64; 4], Vec<(f64, f64)>);
type Channel = (
    Option<usize>,
    [f64; 7],
    Vec<(usize, f64)>,
    [f64; 3],
    f64,
    [f64; 2],
    f64,
    f64,
    f64,
    Vec<[f64; 3]>,
);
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
    owner: u64,
    epoch: u64,
}
#[pymethods]
impl Engine {
    #[new]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        shape: [usize; 3],
        dx: Array<'_>,
        dy: Array<'_>,
        interfaces: Array<'_>,
        status: Int<'_>,
        k: Array<'_>,
        barriers: Vec<(usize, usize, f64)>,
        threads: usize,
    ) -> PyResult<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static ID: AtomicU64 = AtomicU64::new(1);
        let grid = Grid {
            shape,
            dx: data(dx)?,
            dy: data(dy)?,
            interfaces: data(interfaces)?,
            status: status.as_slice()?.to_vec(),
            barriers,
        };
        let k = data(k)?;
        let model = py
            .detach(move || Model::new(grid, k, threads))
            .map_err(value)?;
        Ok(Self {
            model,
            owner: ID.fetch_add(1, Ordering::Relaxed),
            epoch: 0,
        })
    }
    fn update_k(&mut self, py: Python<'_>, field: Array<'_>) -> PyResult<()> {
        let k = data(field)?;
        py.detach(|| self.model.update_k(k)).map_err(value)?;
        self.epoch += 1;
        Ok(())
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
    fn solve<'py>(
        &mut self,
        py: Python<'py>,
        arrays: Vec<Array<'py>>,
        types: Int<'py>,
        dt: f64,
        stresses: Vec<Record>,
        channels: Vec<Channel>,
        limits: [usize; 3],
        tolerances: [f64; 5],
        gmres: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let [initial, fixed, source, ghb, ghb_head, previous, ss, sy]: [Field; 8] = arrays
            .into_iter()
            .map(data)
            .collect::<PyResult<Vec<_>>>()?
            .try_into()
            .map_err(|_| value("expected eight fields".into()))?;
        let convertible = types.as_slice()?.to_vec();
        let reaches = channels
            .into_iter()
            .map(
                |(
                    cell,
                    geometry,
                    parents,
                    forcing,
                    conversion,
                    old,
                    dt,
                    weight,
                    depth_tolerance,
                    section,
                )| Reach {
                    cell,
                    geometry,
                    parents,
                    forcing,
                    conversion,
                    old,
                    dt,
                    weight,
                    depth_tolerance,
                    section,
                },
            )
            .collect();
        let stresses = stresses
            .into_iter()
            .map(|(cell, kind, values, knots)| Stress {
                cell,
                kind,
                values,
                knots,
            })
            .collect();
        let s = Step {
            initial,
            fixed,
            source,
            ghb,
            ghb_head,
            previous,
            ss,
            sy,
            convertible,
            dt,
            stresses,
            streams: Network { reaches },
        };
        let [max_outer, max_linear, restart] = limits;
        let [relative, absolute, head_tol, linear_tol, polish_fraction] = tolerances;
        let opts = Controls {
            max_outer,
            max_linear,
            restart,
            relative,
            absolute,
            head_tol,
            linear_tol,
            force_gmres: gmres,
            polish_fraction,
        };
        let result = py.detach(|| self.model.solve(s, opts)).map_err(runtime)?;
        let a = self.model.state().map_err(runtime)?;
        let dict = PyDict::new(py);
        dict.set_item("head", a.head.clone().into_pyarray(py))?;
        dict.set_item("outer_iterations", result.outer)?;
        dict.set_item("krylov_iterations", result.iterations)?;
        dict.set_item("trials", result.trials)?;
        dict.set_item("true_linear_relative", result.relative)?;
        dict.set_item("krylov_method", if result.pcg { "PCG" } else { "FGMRES" })?;
        dict.set_item("physical_rms", a.physical)?;
        dict.set_item("relative_cell_imbalance", a.relative)?;
        dict.set_item("head_rms", a.head_rms)?;
        dict.set_item("max_cell_residual", a.worst)?;
        dict.set_item("signed_imbalance", -a.signed)?;
        dict.set_item("free_rows", self.model.rows())?;
        dict.set_item(
            "streams",
            a.route
                .reaches
                .iter()
                .map(|r| [r.depth, r.out, r.gain, r.upstream, r.release, r.courant])
                .collect::<Vec<_>>(),
        )?;
        Ok(dict)
    }
    fn budget<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let a = self.model.state().map_err(runtime)?;
        let dict = PyDict::new(py);
        let mut flux = vec![0.; 3 * self.model.size()];
        for ((i, _, d), v) in self.model.faces().zip(&a.flux) {
            flux[i * 3 + d] = *v;
        }
        dict.set_item("flux", flux.into_pyarray(py))?;
        for (name, v) in [
            ("residual", &a.residual),
            ("storage", &a.storage),
            ("stress", &a.stress),
        ] {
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
    fn log_k_gradient<'py>(
        &mut self,
        py: Python<'py>,
        observations: Vec<(usize, f64, f64)>,
    ) -> PyResult<(f64, Bound<'py, PyArray1<f64>>)> {
        let (cost, x) = py
            .detach(|| self.model.log_k_gradient(&observations))
            .map_err(runtime)?;
        Ok((cost, x.into_pyarray(py)))
    }
}
#[pymodule]
fn darcywarp_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    m.add_class::<Catchment>()?;
    m.add_function(wrap_pyfunction!(demand, m)?)?;
    m.add_class::<Checkpoint>()?;
    Ok(())
}

#[pyclass]
struct Catchment {
    terrain: land::Terrain,
    trace: Option<land::DelayTrace>,
}
#[pymethods]
impl Catchment {
    #[new]
    fn new(shape: [usize; 3], controls: [f64; 3], geometry: Vec<Array<'_>>) -> PyResult<Self> {
        let [ny, nx, factor] = shape;
        let [dx, maximum_dt, cfl] = controls;
        let [relief, levels, breaks, faces]: [Field; 4] = geometry
            .into_iter()
            .map(data)
            .collect::<PyResult<Vec<_>>>()?
            .try_into()
            .map_err(|_| value("expected terrain geometry".into()))?;
        let (lanes, tail) = faces.as_chunks::<3>();
        if !tail.is_empty() {
            return Err(value("invalid face dimensions".into()));
        }
        let terrain = land::Terrain {
            nx,
            ny,
            factor,
            dx,
            maximum_dt,
            cfl,
            relief,
            levels,
            breaks,
            lanes: lanes.to_vec(),
        };
        terrain.validate().map_err(value)?;
        Ok(Self {
            terrain,
            trace: None,
        })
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
                self.terrain
                    .soil_step(depth, inputs, seconds, day_end, local, self.trace.as_mut())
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
#[pyfunction]
fn demand<'py>(
    py: Python<'py>,
    inputs: Vec<Array<'py>>,
    priority: Vec<usize>,
    controls: [f64; 6],
    season: bool,
) -> PyResult<Pair<'py>> {
    let [smd, paw, days, shares, limits]: [Field; 5] = inputs
        .into_iter()
        .map(data)
        .collect::<PyResult<Vec<_>>>()?
        .try_into()
        .map_err(|_| value("expected demand inputs".into()))?;
    let (req, alloc) = py
        .detach(|| {
            land::demand(
                [smd, paw, days],
                &priority,
                shares,
                limits,
                controls,
                season,
            )
        })
        .map_err(value)?;
    Ok((req.into_pyarray(py), alloc.into_pyarray(py)))
}
