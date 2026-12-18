// SPDX-License-Identifier: AGPL-3.0-only
//! Copy validated inputs once per linear solve. No Warp or NumPy pointer
//! is retained by the solver or accessed by a Rayon worker.
use super::{data, kernels::KernelPool, value, Array, Int};
use dw_core::kcycle::{Cycle, Grid};
use numpy::PyReadwriteArray1;
use pyo3::prelude::*;

#[pyclass]
pub(crate) struct KCycle2D {
    cycle: Cycle,
}

fn mask(array: Int<'_>) -> PyResult<Vec<i32>> {
    Ok(array.as_slice()?.to_vec())
}

#[pymethods]
impl KCycle2D {
    #[new]
    fn new(before: Vec<f32>, after: Vec<f32>, iterations: usize) -> Self {
        Self {
            cycle: Cycle::new(before, after, iterations),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (shape, masks, fields, storage, state, pool))]
    fn push(
        &mut self,
        py: Python<'_>,
        shape: [usize; 2],
        masks: [Int<'_>; 3],
        fields: [Array<'_>; 4],
        storage: Option<Array<'_>>,
        state: Option<(Array<'_>, Array<'_>)>,
        pool: Option<&KernelPool>,
    ) -> PyResult<()> {
        let [active, fixed, ghb] = masks;
        let [t, factor, values, inv] = fields;
        let grid = Grid {
            shape,
            transmissivity: data(t)?,
            active: mask(active)?,
            fixed: mask(fixed)?,
            ghb: mask(ghb)?,
            factor: data(factor)?,
            values: data(values)?,
            inverse: data(inv)?,
            storage: storage.map(data).transpose()?,
        };
        let initial = if let Some((x, rhs)) = state {
            Some((data(x)?, data(rhs)?))
        } else {
            None
        };
        py.detach(|| {
            super::coupled(pool.map(KernelPool::workers), || {
                self.cycle.push(grid, initial)
            })
        })
        .map_err(value)
    }

    #[pyo3(signature = (count, out, pool))]
    fn advance(
        &mut self,
        py: Python<'_>,
        count: usize,
        mut out: PyReadwriteArray1<'_, f64>,
        pool: Option<&KernelPool>,
    ) -> PyResult<()> {
        let x = py
            .detach(|| super::coupled(pool.map(KernelPool::workers), || self.cycle.advance(count)))
            .map_err(value)?;
        let dest = out.as_slice_mut()?;
        if x.len() != dest.len() {
            return Err(value("invalid K-cycle destination".into()));
        }
        dest.copy_from_slice(x);
        Ok(())
    }
}
