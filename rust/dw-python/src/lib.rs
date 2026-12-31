// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::routing::Network;
use dw_core::*;
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn err<E: std::fmt::Display>(e: E) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn valerr<E: std::fmt::Display>(e: E) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn vec1(a: PyReadonlyArray1<'_, f64>) -> Vec<f64> {
    a.as_slice().unwrap().to_vec()
}

fn vec2(a: PyReadonlyArray2<'_, f64>, n: usize, m: usize) -> Vec<Vec<f64>> {
    let s = a.as_slice().unwrap();
    (0..n).map(|i| s[i * m..(i + 1) * m].to_vec()).collect()
}

fn boolvec(a: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    if let Ok(v) = a.extract::<Vec<bool>>() {
        return Ok(v);
    }
    let arr: PyReadonlyArray1<'_, i32> = a.extract()?;
    Ok(arr.as_slice().unwrap().iter().map(|&x| x != 0).collect())
}

fn dict_vec_usize(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<usize>> {
    match d.get_item(key)? {
        Some(v) => v.extract::<Vec<usize>>(),
        None => Ok(Vec::new()),
    }
}

fn dict_vec_f64(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    match d.get_item(key)? {
        Some(v) => {
            if let Ok(x) = v.extract::<Vec<f64>>() {
                return Ok(x);
            }
            let arr: PyReadonlyArray1<'_, f64> = v.extract()?;
            Ok(arr.as_slice().unwrap().to_vec())
        }
        None => Ok(Vec::new()),
    }
}

fn dict_vec_i32(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<i32>> {
    match d.get_item(key)? {
        Some(v) => v.extract::<Vec<i32>>(),
        None => Ok(Vec::new()),
    }
}

fn dict_bool(d: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    match d.get_item(key)? {
        Some(v) => v.extract::<bool>(),
        None => Ok(default),
    }
}

fn dict_f64(d: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    match d.get_item(key)? {
        Some(v) => v.extract::<f64>(),
        None => Ok(default),
    }
}

fn dict_usize(d: &Bound<'_, PyDict>, key: &str, default: usize) -> PyResult<usize> {
    match d.get_item(key)? {
        Some(v) => v.extract::<usize>(),
        None => Ok(default),
    }
}

fn optional_f64_list(v: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(x) = v.extract::<Vec<f64>>() {
        return Ok(x);
    }
    let arr: PyReadonlyArray1<'_, f64> = v.extract()?;
    Ok(arr.as_slice().unwrap().to_vec())
}

fn extract_uzf(input: &Bound<'_, PyDict>) -> PyResult<UzfInput> {
    let n = dict_usize(input, "n_cell", 0)?;
    let nseg = dict_usize(input, "nseg", 0)?;
    let ntrail = dict_usize(input, "ntrail", 0)?;
    let mut v = UzfInput {
        n_cell: n,
        nseg,
        ntrail,
        iuzfbnd: dict_vec_i32(input, "iuzfbnd")?,
        uzfcell: dict_vec_i32(input, "uzfcell")?,
        irunbnd: dict_vec_i32(input, "irunbnd")?,
        vkw: dict_vec_f64(input, "vkw")?,
        thtr: dict_vec_f64(input, "thtr")?,
        thts: dict_vec_f64(input, "thts")?,
        eps: dict_vec_f64(input, "eps")?,
        landflag: dict_vec_i32(input, "landflag")?,
        finf: dict_vec_f64(input, "finf")?,
        pet: dict_vec_f64(input, "pet")?,
        extdp: dict_vec_f64(input, "extdp")?,
        extwc: dict_vec_f64(input, "extwc")?,
        ha: dict_vec_f64(input, "ha")?,
        hroot: dict_vec_f64(input, "hroot")?,
        rootact: dict_vec_f64(input, "rootact")?,
        simseep: dict_bool(input, "simseep", false)?,
        simulate_gwseep: dict_bool(input, "simulate_gwseep", false)?,
        linear_gwet: dict_bool(input, "linear_gwet", false)?,
        square_gwet: dict_bool(input, "square_gwet", false)?,
        linear_uzf: dict_bool(input, "linear_uzf", false)?,
        theta2: dict_bool(input, "theta2", false)?,
        unf_res: dict_bool(input, "unf_res", false)?,
        finf_input: dict_bool(input, "finf_input", false)?,
        pet_input: dict_bool(input, "pet_input", false)?,
        extdp_input: dict_bool(input, "extdp_input", false)?,
        extwc_input: dict_bool(input, "extwc_input", false)?,
        ha_input: dict_bool(input, "ha_input", false)?,
        hroot_input: dict_bool(input, "hroot_input", false)?,
        rootact_input: dict_bool(input, "rootact_input", false)?,
        tvk_input: dict_bool(input, "tvk_input", false)?,
        unf_input: dict_bool(input, "unf_input", false)?,
        thtr_input: dict_bool(input, "thtr_input", false)?,
        thts_input: dict_bool(input, "thts_input", false)?,
        eps_input: dict_bool(input, "eps_input", false)?,
        vkw_input: dict_bool(input, "vkw_input", false)?,
        pet: dict_vec_f64(input, "pet")?,
        gwrch: dict_vec_f64(input, "gwrch")?,
        gwet: dict_vec_f64(input, "gwet")?,
        gwd: dict_vec_f64(input, "gwd")?,
        seep: dict_vec_f64(input, "seep")?,
        finf_prev: dict_vec_f64(input, "finf_prev")?,
        unf_sat: dict_vec_f64(input, "unf_sat")?,
        vkw_sat: dict_vec_f64(input, "vkw_sat")?,
        thtr_state: dict_vec_f64(input, "thtr_state")?,
        thts_state: dict_vec_f64(input, "thts_state")?,
        eps_state: dict_vec_f64(input, "eps_state")?,
        finf_stage: dict_vec_f64(input, "finf_stage")?,
        pet_stage: dict_vec_f64(input, "pet_stage")?,
        extdp_stage: dict_vec_f64(input, "extdp_stage")?,
        extwc_stage: dict_vec_f64(input, "extwc_stage")?,
        ha_stage: dict_vec_f64(input, "ha_stage")?,
        hroot_stage: dict_vec_f64(input, "hroot_stage")?,
        rootact_stage: dict_vec_f64(input, "rootact_stage")?,
        tvk_stage: dict_vec_f64(input, "tvk_stage")?,
        unf_stage: dict_vec_f64(input, "unf_stage")?,
        thtr_st: dict_vec_f64(input, "thtr_st")?,
        thts_st: dict_vec_f64(input, "thts_st")?,
        eps_st: dict_vec_f64(input, "eps_st")?,
        vkw_st: dict_vec_f64(input, "vkw_st")?,
        unsat_cells: dict_vec_usize(input, "unsat_cells")?,
        thtr: dict_vec_f64(input, "thtr")?,
        thts: dict_vec_f64(input, "thts")?,
        eps: dict_vec_f64(input, "eps")?,
        vkw: dict_vec_f64(input, "vkw")?,
        layers: dict_vec_usize(input, "layers")?,
        landflag: dict_vec_i32(input, "landflag")?,
        sim_sto: dict_bool(input, "sim_sto", false)?,
        budget_finf: Vec::new(),
        budget_gwrch: Vec::new(),
        budget_gwet: Vec::new(),
        budget_gwd: Vec::new(),
        budget_seep: Vec::new(),
        budget_et: Vec::new(),
        budget_rech: Vec::new(),
        budget_dis: Vec::new(),
        budget_sto: Vec::new(),
        budget_area: Vec::new(),
        budget_head: Vec::new(),
        budget_bot: Vec::new(),
        budget_top: Vec::new(),
    };
    if v.iuzfbnd.is_empty() {
        v.iuzfbnd = (0..n).map(|i| i as i32).collect();
    }
    if v.landflag.is_empty() {
        v.landflag = vec![1; n];
    }
    if v.unsat_cells.is_empty() {
        v.unsat_cells = (0..n).collect();
    }
    if v.gwrch.is_empty() {
        v.gwrch = vec![0.0; n];
    }
    if v.gwet.is_empty() {
        v.gwet = vec![0.0; n];
    }
    if v.gwd.is_empty() {
        v.gwd = vec![0.0; n];
    }
    if v.seep.is_empty() {
        v.seep = vec![0.0; n];
    }
    Ok(v)
}

fn extract_lak(input: &Bound<'_, PyDict>) -> PyResult<LakInput> {
    let nlake = dict_usize(input, "nlake", 0)?;
    let nconn = dict_vec_usize(input, "nconn")?;
    Ok(LakInput {
        nlake,
        nconn: if nconn.is_empty() { vec![0; nlake] } else { nconn },
        lak_conn: dict_vec_i32(input, "lak_conn")?,
        lak_conrfcs: dict_vec_f64(input, "lak_conrfcs")?,
        lak_conbot: dict_vec_f64(input, "lak_conbot")?,
        lak_bedthick: dict_vec_f64(input, "lak_bedthick")?,
        lak_conarea: dict_vec_f64(input, "lak_conarea")?,
        lak_conn_type: dict_vec_i32(input, "lak_conn_type")?,
        lak_stage: dict_vec_f64(input, "lak_stage")?,
        lak_hsub: dict_vec_f64(input, "lak_hsub")?,
        lak_ss: dict_vec_f64(input, "lak_ss")?,
        lak_surfarea: dict_vec_f64(input, "lak_surfarea")?,
        lak_ssurfarea: dict_vec_f64(input, "lak_ssurfarea")?,
        lak_salt: dict_vec_f64(input, "lak_salt")?,
        lak_ticon: dict_vec_f64(input, "lak_ticon")?,
        lak_nosurf: dict_bool(input, "lak_nosurf", false)?,
        lak_noinf: dict_bool(input, "lak_noinf", false)?,
        lak_nolake: dict_bool(input, "lak_nolake", false)?,
        lak_status: dict_vec_i32(input, "lak_status")?,
        lak_sink: dict_vec_f64(input, "lak_sink")?,
        lak_ppt: dict_vec_f64(input, "lak_ppt")?,
        lak_evap: dict_vec_f64(input, "lak_evap")?,
        lak_inf: dict_vec_f64(input, "lak_inf")?,
        lak_gwrch: dict_vec_f64(input, "lak_gwrch")?,
        lak_gwet: dict_vec_f64(input, "lak_gwet")?,
        lak_inflow: dict_vec_f64(input, "lak_inflow")?,
        lak_outflow: dict_vec_f64(input, "lak_outflow")?,
        lak_frommvr: dict_vec_f64(input, "lak_frommvr")?,
        lak_mvr: dict_vec_f64(input, "lak_mvr")?,
        lak_tab6: dict_bool(input, "lak_tab6", false)?,
        lak_tab6_in: dict_vec_f64(input, "lak_tab6_in")?,
        lak_tab6_out: dict_vec_f64(input, "lak_tab6_out")?,
        lak_tab6_n: dict_vec_usize(input, "lak_tab6_n")?,
        lak_tab6_start: dict_vec_usize(input, "lak_tab6_start")?,
        lak_tab6_val: dict_vec_f64(input, "lak_tab6_val")?,
        lak_tab6_val2: dict_vec_f64(input, "lak_tab6_val2")?,
        lak_outlet_n: dict_vec_usize(input, "lak_outlet_n")?,
        lak_outlet_start: dict_vec_usize(input, "lak_outlet_start")?,
        lak_outlet_type: dict_vec_i32(input, "lak_outlet_type")?,
        lak_outlet_bed: dict_vec_f64(input, "lak_outlet_bed")?,
        lak_outlet_width: dict_vec_f64(input, "lak_outlet_width")?,
        lak_outlet_slope: dict_vec_f64(input, "lak_outlet_slope")?,
        lak_outlet_coef: dict_vec_f64(input, "lak_outlet_coef")?,
        lak_outlet_inv: dict_vec_f64(input, "lak_outlet_inv")?,
        lak_outlet_elev: dict_vec_f64(input, "lak_outlet_elev")?,
        lak_outlet_rate: dict_vec_f64(input, "lak_outlet_rate")?,
        lak_outlet_set: dict_vec_f64(input, "lak_outlet_set")?,
        lak_next_stage: Vec::new(),
        lak_in: Vec::new(),
        lak_out: Vec::new(),
        lak_seep: Vec::new(),
        lak_outlet_q: Vec::new(),
        lak_outlet_q_set: Vec::new(),
        lak_outlet_q_avail: Vec::new(),
        lak_outlet_q_tab: Vec::new(),
        lak_storage_in: Vec::new(),
        lak_storage_out: Vec::new(),
        lak_resident: Vec::new(),
        lak_infiltration: Vec::new(),
        lak_exfiltration: Vec::new(),
        lak_overland: Vec::new(),
        lak_evap_out: Vec::new(),
        lak_ppt_in: Vec::new(),
        lak_outlet_in: Vec::new(),
        lak_outlet_out: Vec::new(),
        lak_budget_in: Vec::new(),
        lak_budget_out: Vec::new(),
    })
}

fn sfr_channels(net: &Network, nch: usize) -> usize {
    if nch > 0 {
        nch
    } else {
        net.nodes.max(1)
    }
}

fn pyarray_f64<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec_bound(py, v.to_vec())
}

fn pyarray2_f64<'py>(py: Python<'py>, v: &[Vec<f64>]) -> Bound<'py, PyArray2<f64>> {
    let rows = v.len();
    let cols = if rows > 0 { v[0].len() } else { 0 };
    let flat: Vec<f64> = v.iter().flat_map(|r| r.iter().copied()).collect();
    PyArray1::from_vec_bound(py, flat).reshape_bound([rows, cols]).unwrap()
}

#[pyclass]
struct Engine {
    model: Model,
    inner: dw_core::flow::Engine,
    prev_net: Vec<f64>,
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature=(raw,types,area,cond,nbr,top,bottom,strt,storage,tie_sat,tie_nbr,tie_cond,drain_c,drain_e,riv_c,riv_b,riv_e,ss,sy,icelltype,iwetdry,limits,rows,cols,layers,chans,network=None,linear_storage=false,storage_always=false))]
    fn new(
        raw: PyReadonlyArray1<'_, f64>,
        types: PyReadonlyArray1<'_, i32>,
        area: PyReadonlyArray1<'_, f64>,
        cond: PyReadonlyArray2<'_, f64>,
        nbr: Vec<Vec<usize>>,
        top: PyReadonlyArray1<'_, f64>,
        bottom: PyReadonlyArray1<'_, f64>,
        strt: PyReadonlyArray1<'_, f64>,
        storage: PyReadonlyArray1<'_, f64>,
        tie_sat: PyReadonlyArray1<'_, f64>,
        tie_nbr: Vec<Vec<usize>>,
        tie_cond: Vec<Vec<f64>>,
        drain_c: PyReadonlyArray1<'_, f64>,
        drain_e: PyReadonlyArray1<'_, f64>,
        riv_c: PyReadonlyArray1<'_, f64>,
        riv_b: PyReadonlyArray1<'_, f64>,
        riv_e: PyReadonlyArray1<'_, f64>,
        ss: PyReadonlyArray1<'_, f64>,
        sy: PyReadonlyArray1<'_, f64>,
        icelltype: PyReadonlyArray1<'_, i32>,
        iwetdry: PyReadonlyArray1<'_, i32>,
        limits: &Bound<'_, PyDict>,
        rows: usize,
        cols: usize,
        layers: usize,
        chans: usize,
        network: Option<&Bound<'_, PyDict>>,
        linear_storage: bool,
        storage_always: bool,
    ) -> PyResult<Self> {
        let r = vec1(raw);
        let t = types.as_slice().unwrap().to_vec();
        let n = r.len();
        let lim = Limits {
            sat_min: dict_f64(limits, "sat_min", 1e-6)?,
            sat_max: dict_f64(limits, "sat_max", 1.0)?,
            swm: dict_f64(limits, "swm", 1e-6)?,
            low: dict_f64(limits, "low", 1.5)?,
            dry: dict_f64(limits, "dry", 0.5)?,
            closed: dict_f64(limits, "closed", 1e-5)?,
            extra: dict_f64(limits, "extra", 1.0)?,
        };
        let active: Vec<bool> = r.iter().map(|&x| x > 0.0).collect();
        let net = match network {
            Some(d) => parse_network(d)?,
            None => Network::empty(),
        };
        let s = Step {
            limits: lim,
            active,
            area: vec1(area),
            cond: vec2(cond, n, n.min(cond.shape()[1])),
            nbr,
            top: vec1(top),
            bottom: vec1(bottom),
            strt: vec1(strt),
            storage: vec1(storage),
            tie_sat: vec1(tie_sat),
            tie_nbr,
            tie_cond,
            drain_c: vec1(drain_c),
            drain_e: vec1(drain_e),
            riv_c: vec1(riv_c),
            riv_b: vec1(riv_b),
            riv_e: vec1(riv_e),
            ss: vec1(ss),
            sy: vec1(sy),
            icelltype: icelltype.as_slice().unwrap().to_vec(),
            iwetdry: iwetdry.as_slice().unwrap().to_vec(),
            linear_storage,
            storage_always,
            uzf: Vec::new(),
            lak: Vec::new(),
        };
        let _ = t;
        let model = Model {
            n,
            rows,
            cols,
            layers,
            chans: sfr_channels(&net, chans),
            network: net,
            global: s,
        };
        Ok(Self {
            inner: dw_core::flow::Engine::new(model.clone()),
            model,
            prev_net: vec![0.0; n],
        })
    }

    #[getter]
    fn n(&self) -> usize {
        self.model.n
    }

    #[pyo3(signature=(k,dt,forcing,channels,limits,tolerances,gmres,audit,schedule,compensated=false,forward_tol=None,ims=None,uzf=None,lak=None))]
    fn solve(
        &mut self,
        py: Python<'_>,
        k: usize,
        dt: f64,
        forcing: PyReadonlyArray1<'_, f64>,
        channels: PyReadonlyArray1<'_, f64>,
        limits: &Bound<'_, PyDict>,
        tolerances: &Bound<'_, PyDict>,
        gmres: &Bound<'_, PyDict>,
        audit: &str,
        schedule: Option<&Bound<'_, PyDict>>,
        compensated: bool,
        forward_tol: Option<f64>,
        ims: Option<[f64; 4]>,
        uzf: Option<Vec<Bound<'py, PyDict>>>,
        lak: Option<Vec<Bound<'py, PyDict>>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        if uzf.as_ref().is_some_and(|u| !u.is_empty()) || lak.as_ref().is_some_and(|l| !l.is_empty()) {
            if compensated || schedule.is_some() {
                return Err(valerr("UZF6/LAK6 native packages do not support compensated head or fixed schedules"));
            }
        }
        let lim = Limits {
            sat_min: dict_f64(limits, "sat_min", 1e-6)?,
            sat_max: dict_f64(limits, "sat_max", 1.0)?,
            swm: dict_f64(limits, "swm", 1e-6)?,
            low: dict_f64(limits, "low", 1.5)?,
            dry: dict_f64(limits, "dry", 0.5)?,
            closed: dict_f64(limits, "closed", 1e-5)?,
            extra: dict_f64(limits, "extra", 1.0)?,
        };
        let mut s = self.model.global.clone();
        s.limits = lim;
        s.uzf = match &uzf {
            Some(list) => list.iter().map(extract_uzf).collect::<PyResult<Vec<_>>>()?,
            None => Vec::new(),
        };
        s.lak = match &lak {
            Some(list) => list.iter().map(extract_lak).collect::<PyResult<Vec<_>>>()?,
            None => Vec::new(),
        };
        self.model.global = s.clone();
        let forcing_v = vec1(forcing);
        let channels_v = vec1(channels);
        let out = py
            .allow_threads(|| {
                self.inner.solve(
                    k,
                    dt,
                    &forcing_v,
                    &channels_v,
                    tolerances,
                    gmres,
                    audit,
                    schedule,
                    compensated,
                    forward_tol,
                    ims,
                    &s,
                )
            })
            .map_err(err)?;
        self.prev_net = out.net_rate.clone();
        let dict = PyDict::new_bound(py);
        dict.set_item("head", pyarray_f64(py, &out.head))?;
        dict.set_item("converged", out.converged)?;
        dict.set_item("outer", out.outer)?;
        dict.set_item("inner", out.inner)?;
        dict.set_item("f_norm", out.f_norm)?;
        dict.set_item("relative_cell_imbalance", out.relative_cell_imbalance)?;
        dict.set_item("local_balance_valid", out.local_balance_valid)?;
        dict.set_item("cell_imbalance", pyarray_f64(py, &out.cell_imbalance))?;
        dict.set_item("net_rate", pyarray_f64(py, &out.net_rate))?;
        dict.set_item("uzf_gwrch", pyarray2_f64(py, &out.uzf_gwrch))?;
        dict.set_item("uzf_gwet", pyarray2_f64(py, &out.uzf_gwet))?;
        dict.set_item("uzf_gwd", pyarray2_f64(py, &out.uzf_gwd))?;
        dict.set_item("uzf_seep", pyarray2_f64(py, &out.uzf_seep))?;
        dict.set_item("uzf_rej_inf", pyarray2_f64(py, &out.uzf_rej_inf))?;
        dict.set_item("uzf_finf_used", pyarray2_f64(py, &out.uzf_finf_used))?;
        dict.set_item("uzf_pet_used", pyarray2_f64(py, &out.uzf_pet_used))?;
        dict.set_item("uzf_uz_et", pyarray2_f64(py, &out.uzf_uz_et))?;
        dict.set_item("uzf_uz_sto_in", pyarray2_f64(py, &out.uzf_uz_sto_in))?;
        dict.set_item("uzf_uz_sto_out", pyarray2_f64(py, &out.uzf_uz_sto_out))?;
        dict.set_item("uzf_next_uzf_stage", pyarray2_f64(py, &out.uzf_next_uzf_stage))?;
        dict.set_item("uzf_next_unsaturated_storage", pyarray2_f64(py, &out.uzf_next_unsaturated_storage))?;
        dict.set_item("uzf_next_finf", pyarray2_f64(py, &out.uzf_next_finf))?;
        dict.set_item("uzf_next_pet", pyarray2_f64(py, &out.uzf_next_pet))?;
        dict.set_item("uzf_next_extdp", pyarray2_f64(py, &out.uzf_next_extdp))?;
        dict.set_item("uzf_next_extwc", pyarray2_f64(py, &out.uzf_next_extwc))?;
        dict.set_item("uzf_next_ha", pyarray2_f64(py, &out.uzf_next_ha))?;
        dict.set_item("uzf_next_hroot", pyarray2_f64(py, &out.uzf_next_hroot))?;
        dict.set_item("uzf_next_rootact", pyarray2_f64(py, &out.uzf_next_rootact))?;
        dict.set_item("uzf_next_theta", pyarray2_f64(py, &out.uzf_next_theta))?;
        dict.set_item("uzf_next_thtr", pyarray2_f64(py, &out.uzf_next_thtr))?;
        dict.set_item("uzf_next_thts", pyarray2_f64(py, &out.uzf_next_thts))?;
        dict.set_item("uzf_next_eps", pyarray2_f64(py, &out.uzf_next_eps))?;
        dict.set_item("uzf_next_vkw", pyarray2_f64(py, &out.uzf_next_vkw))?;
        dict.set_item("uzf_next_unsat_cells", out.uzf_next_unsat_cells.clone())?;
        dict.set_item("lak_next_stage", pyarray2_f64(py, &out.lak_next_stage))?;
        dict.set_item("lak_inflow_from_gw", pyarray2_f64(py, &out.lak_inflow_from_gw))?;
        dict.set_item("lak_outflow_to_gw", pyarray2_f64(py, &out.lak_outflow_to_gw))?;
        dict.set_item("lak_seepage", pyarray2_f64(py, &out.lak_seepage))?;
        dict.set_item("lak_outlet_q", pyarray2_f64(py, &out.lak_outlet_q))?;
        dict.set_item("lak_outlet_q_set", pyarray2_f64(py, &out.lak_outlet_q_set))?;
        dict.set_item("lak_outlet_q_avail", pyarray2_f64(py, &out.lak_outlet_q_avail))?;
        dict.set_item("lak_outlet_q_tab", pyarray2_f64(py, &out.lak_outlet_q_tab))?;
        dict.set_item("lak_storage_change", pyarray2_f64(py, &out.lak_storage_change))?;
        dict.set_item("lak_net_budget_in", pyarray2_f64(py, &out.lak_net_budget_in))?;
        dict.set_item("lak_net_budget_out", pyarray2_f64(py, &out.lak_net_budget_out))?;
        dict.set_item("uzf_lak_budget_in", pyarray_f64(py, &out.uzf_lak_budget_in))?;
        dict.set_item("uzf_lak_budget_out", pyarray_f64(py, &out.uzf_lak_budget_out))?;
        Ok(dict)
    }

    fn snapshot(&self, py: Python<'_>) -> PyResult<PyObject> {
        let d = PyDict::new_bound(py);
        d.set_item("head", pyarray_f64(py, self.inner.state_head()))?;
        Ok(d.into_any().unbind())
    }
}

fn parse_network(d: &Bound<'_, PyDict>) -> PyResult<Network> {
    let mut net = Network::empty();
    if d.get_item("nodes")?.is_none() {
        return Ok(net);
    }
    net.nodes = dict_usize(d, "nodes", 0)?;
    net.kind = dict_vec_i32(d, "kind")?;
    net.length = dict_vec_f64(d, "length")?;
    net.width = dict_vec_f64(d, "width")?;
    net.slope = dict_vec_f64(d, "slope")?;
    net.rough = dict_vec_f64(d, "rough")?;
    net.to = dict_vec_i32(d, "to")?;
    net.gwf_cells = dict_vec_i32(d, "gwf_cells")?;
    net.stage = dict_vec_f64(d, "stage")?;
    net.flow = dict_vec_f64(d, "flow")?;
    net.depth = dict_vec_f64(d, "depth")?;
    net.area = dict_vec_f64(d, "area")?;
    net.wetper = dict_vec_f64(d, "wetper")?;
    net.hyd_rad = dict_vec_f64(d, "hyd_rad")?;
    net.sediment = dict_vec_f64(d, "sediment")?;
    net.ppt = dict_vec_f64(d, "ppt")?;
    net.evp = dict_vec_f64(d, "evp")?;
    net.runoff = dict_vec_f64(d, "runoff")?;
    net.inflow = dict_vec_f64(d, "inflow")?;
    net.outflow = dict_vec_f64(d, "outflow")?;
    net.divflow = dict_vec_f64(d, "divflow")?;
    net.gain = dict_vec_f64(d, "gain")?;
    net.exchange = dict_vec_f64(d, "exchange")?;
    net.frommvr = dict_vec_f64(d, "frommvr")?;
    net.mvr = dict_vec_f64(d, "mvr")?;
    net.storage_in = dict_vec_f64(d, "storage_in")?;
    net.storage_out = dict_vec_f64(d, "storage_out")?;
    net.qinto = dict_vec_f64(d, "qinto")?;
    net.qoutto = dict_vec_f64(d, "qoutto")?;
    net.qout = dict_vec_f64(d, "qout")?;
    net.qext = dict_vec_f64(d, "qext")?;
    net.qin = dict_vec_f64(d, "qin")?;
    net.qgwf = dict_vec_f64(d, "qgwf")?;
    net.qmvr = dict_vec_f64(d, "qmvr")?;
    net.budget_in = dict_vec_f64(d, "budget_in")?;
    net.budget_out = dict_vec_f64(d, "budget_out")?;
    net.icelltype = dict_vec_i32(d, "icelltype")?;
    net.top = dict_vec_f64(d, "top")?;
    net.bot = dict_vec_f64(d, "bot")?;
    net.strt = dict_vec_f64(d, "strt")?;
    net.bedlev = dict_vec_f64(d, "bedlev")?;
    net.bedcond = dict_vec_f64(d, "bedcond")?;
    net.hcond = dict_vec_f64(d, "hcond")?;
    net.rcond = dict_vec_f64(d, "rcond")?;
    net.conn_type = dict_vec_i32(d, "conn_type")?;
    net.rno = dict_vec_i32(d, "rno")?;
    net.seg = dict_vec_i32(d, "seg")?;
    net.reach = dict_vec_i32(d, "reach")?;
    net.rgr = dict_vec_i32(d, "rgr")?;
    net.rnr = dict_vec_i32(d, "rnr")?;
    net.nreach = dict_vec_usize(d, "nreach")?;
    net.rch_start = dict_vec_usize(d, "rch_start")?;
    net.nconn = dict_vec_usize(d, "nconn")?;
    net.conn_start = dict_vec_usize(d, "conn_start")?;
    net.iseg = dict_vec_i32(d, "iseg")?;
    net.ireach = dict_vec_i32(d, "ireach")?;
    net.rch_cond = dict_vec_f64(d, "rch_cond")?;
    net.rch_len = dict_vec_f64(d, "rch_len")?;
    net.rch_slope = dict_vec_f64(d, "rch_slope")?;
    net.rch_width = dict_vec_f64(d, "rch_width")?;
    net.rch_bed = dict_vec_f64(d, "rch_bed")?;
    net.rch_bot = dict_vec_f64(d, "rch_bot")?;
    net.rch_top = dict_vec_f64(d, "rch_top")?;
    net.rch_thick = dict_vec_f64(d, "rch_thick")?;
    net.rch_k = dict_vec_f64(d, "rch_k")?;
    net.rch_strm = dict_vec_f64(d, "rch_strm")?;
    net.rch_strm2 = dict_vec_f64(d, "rch_strm2")?;
    net.rch_man = dict_vec_f64(d, "rch_man")?;
    net.rch_man2 = dict_vec_f64(d, "rch_man2")?;
    net.rch_qin = dict_vec_f64(d, "rch_qin")?;
    net.rch_qout = dict_vec_f64(d, "rch_qout")?;
    net.rch_stage = dict_vec_f64(d, "rch_stage")?;
    net.rch_flow = dict_vec_f64(d, "rch_flow")?;
    net.rch_depth = dict_vec_f64(d, "rch_depth")?;
    net.rch_area = dict_vec_f64(d, "rch_area")?;
    net.rch_wet = dict_vec_f64(d, "rch_wet")?;
    net.rch_hyd = dict_vec_f64(d, "rch_hyd")?;
    net.rch_top_width = dict_vec_f64(d, "rch_top_width")?;
    net.rch_bed_width = dict_vec_f64(d, "rch_bed_width")?;
    net.rch_side_slope = dict_vec_f64(d, "rch_side_slope")?;
    net.rch_nvert = dict_vec_i32(d, "rch_nvert")?;
    net.rch_vert_start = dict_vec_usize(d, "rch_vert_start")?;
    net.rch_x = dict_vec_f64(d, "rch_x")?;
    net.rch_z = dict_vec_f64(d, "rch_z")?;
    net.rch_d50 = dict_vec_f64(d, "rch_d50")?;
    net.rch_sedthick = dict_vec_f64(d, "rch_sedthick")?;
    net.rch_sedcond = dict_vec_f64(d, "rch_sedcond")?;
    net.rch_newton = dict_bool(d, "rch_newton", false)?;
    net.rch_mannings = dict_bool(d, "rch_mannings", false)?;
    net.rch_man_depth = dict_bool(d, "rch_man_depth", false)?;
    net.rch_stage_dep = dict_bool(d, "rch_stage_dep", false)?;
    net.rch_flw_dpt = dict_bool(d, "rch_flw_dpt", false)?;
    net.rch_calc_land_surf = dict_bool(d, "rch_calc_land_surf", false)?;
    net.rch_roughness = dict_bool(d, "rch_roughness", false)?;
    net.rch_sfr6 = dict_bool(d, "rch_sfr6", false)?;
    net.rch_igal = dict_vec_i32(d, "rch_igal")?;
    net.rch_obs = dict_vec_i32(d, "rch_obs")?;
    net.rch_specify_threshold = dict_bool(d, "rch_specify_threshold", false)?;
    net.rch_threshold = dict_vec_f64(d, "rch_threshold")?;
    net.rch_mvr_periodic = dict_bool(d, "rch_mvr_periodic", false)?;
    net.rch_no_mvr = dict_bool(d, "rch_no_mvr", false)?;
    net.rch_upstream_flow = dict_vec_f64(d, "upstream_flow")?;
    net.rch_downstream_flow = dict_vec_f64(d, "downstream_flow")?;
    net.rch_lateral_inflow = dict_vec_f64(d, "lateral_inflow")?;
    net.rch_runoff = dict_vec_f64(d, "runoff")?;
    net.rch_rainfall = dict_vec_f64(d, "rainfall")?;
    net.rch_evaporation = dict_vec_f64(d, "evaporation")?;
    net.rch_infiltration = dict_vec_f64(d, "infiltration")?;
    net.rch_qspecify = dict_vec_f64(d, "qspecify")?;
    net.rch_qmvr_in = dict_vec_f64(d, "qmvr_in")?;
    net.rch_qmvr_out = dict_vec_f64(d, "qmvr_out")?;
    net.rch_qfrommvr = dict_vec_f64(d, "qfrommvr")?;
    net.rch_qmvr_periodic = dict_vec_f64(d, "qmvr_periodic")?;
    net.rch_qsfr_in = dict_vec_f64(d, "qsfr_in")?;
    net.rch_qsfr_out = dict_vec_f64(d, "qsfr_out")?;
    net.rch_qsfr_out2 = dict_vec_f64(d, "qsfr_out2")?;
    net.rch_qgwf_out = dict_vec_f64(d, "qgwf_out")?;
    net.rch_qgwf_in = dict_vec_f64(d, "qgwf_in")?;
    net.rch_qout_spec = dict_vec_f64(d, "qout_spec")?;
    net.rch_qstatus = dict_vec_i32(d, "qstatus")?;
    net.rch_status = dict_vec_i32(d, "status")?;
    net.rch_qstage = dict_vec_f64(d, "qstage")?;
    net.rch_qstage_spec = dict_vec_f64(d, "qstage_spec")?;
    net.rch_qus = dict_vec_f64(d, "qus")?;
    net.rch_qds = dict_vec_f64(d, "qds")?;
    net.rch_hds = dict_vec_f64(d, "hds")?;
    net.rch_hus = dict_vec_f64(d, "hus")?;
    net.rch_hsat = dict_vec_f64(d, "hsat")?;
    net.rch_thickness = dict_vec_f64(d, "thickness")?;
    net.rch_strm_thick = dict_vec_f64(d, "strm_thick")?;
    net.rch_hcond_eff = dict_vec_f64(d, "hcond_eff")?;
    net.rch_cond_eff = dict_vec_f64(d, "cond_eff")?;
    net.rch_q_cond = dict_vec_f64(d, "q_cond")?;
    net.rch_q_spec = dict_vec_f64(d, "q_spec")?;
    net.rch_q_div = dict_vec_f64(d, "q_div")?;
    net.rch_q_net = dict_vec_f64(d, "q_net")?;
    net.rch_divergence = dict_vec_f64(d, "divergence")?;
    net.rch_diversions = dict_vec_i32(d, "diversions")?;
    net.rch_div_ids = dict_vec_i32(d, "div_ids")?;
    net.rch_div_frac = dict_vec_f64(d, "div_frac")?;
    net.rch_div_reach = dict_vec_i32(d, "div_reach")?;
    net.rch_div_node = dict_vec_i32(d, "div_node")?;
    net.rch_div_nodes = dict_vec_i32(d, "div_nodes")?;
    net.rch_div_target = dict_vec_i32(d, "div_target")?;
    net.rch_div_targets = dict_vec_i32(d, "div_targets")?;
    net.rch_reach_type = dict_vec_i32(d, "reach_type")?;
    net.rch_reach_length = dict_vec_f64(d, "reach_length")?;
    net.rch_cell = dict_vec_i32(d, "cell")?;
    net.rch_cell_id = dict_vec_i32(d, "cell_id")?;
    net.rch_cells = dict_vec_i32(d, "cells")?;
    net.rch_gwf = dict_vec_i32(d, "gwf")?;
    net.rch_gwf_cell = dict_vec_i32(d, "gwf_cell")?;
    net.rch_cell2d = dict_vec_i32(d, "cell2d")?;
    net.rch_cell_idx = dict_vec_i32(d, "cell_idx")?;
    net.rch_nodelist = dict_vec_i32(d, "nodelist")?;
    net.rch_node_list = dict_vec_i32(d, "node_list")?;
    net.rch_cellid = dict_vec_i32(d, "cellid")?;
    net.rch_cellids = dict_vec_i32(d, "cellids")?;
    Ok(net)
}

#[pymodule]
fn darcywarp_rust(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()?;
    m.add_function(wrap_pyfunction!(solve_layered, m)?)?;
    m.add_function(wrap_pyfunction!(run_sequence, m)?)?;
    m.add_function(wrap_pyfunction!(history_gradient, m)?)?;
    m.add_function(wrap_pyfunction!(setup_model, m)?)?;
    m.add_function(wrap_pyfunction!(mf6_reference, m)?)?;
    let _ = py;
    Ok(())
}

#[pyfunction]
#[pyo3(signature=(raw,types,area,cond,nbr,top,bottom,strt,storage,tie_sat,tie_nbr,tie_cond,drain_c,drain_e,riv_c,riv_b,riv_e,ss,sy,icelltype,iwetdry,limits,rows,cols,layers,chans,network=None,linear_storage=false,storage_always=false))]
fn setup_model(
    raw: PyReadonlyArray1<'_, f64>,
    types: PyReadonlyArray1<'_, i32>,
    area: PyReadonlyArray1<'_, f64>,
    cond: PyReadonlyArray2<'_, f64>,
    nbr: Vec<Vec<usize>>,
    top: PyReadonlyArray1<'_, f64>,
    bottom: PyReadonlyArray1<'_, f64>,
    strt: PyReadonlyArray1<'_, f64>,
    storage: PyReadonlyArray1<'_, f64>,
    tie_sat: PyReadonlyArray1<'_, f64>,
    tie_nbr: Vec<Vec<usize>>,
    tie_cond: Vec<Vec<f64>>,
    drain_c: PyReadonlyArray1<'_, f64>,
    drain_e: PyReadonlyArray1<'_, f64>,
    riv_c: PyReadonlyArray1<'_, f64>,
    riv_b: PyReadonlyArray1<'_, f64>,
    riv_e: PyReadonlyArray1<'_, f64>,
    ss: PyReadonlyArray1<'_, f64>,
    sy: PyReadonlyArray1<'_, f64>,
    icelltype: PyReadonlyArray1<'_, i32>,
    iwetdry: PyReadonlyArray1<'_, i32>,
    limits: &Bound<'_, PyDict>,
    rows: usize,
    cols: usize,
    layers: usize,
    chans: usize,
    network: Option<&Bound<'_, PyDict>>,
    linear_storage: bool,
    storage_always: bool,
) -> PyResult<usize> {
    let e = Engine::new(
        raw, types, area, cond, nbr, top, bottom, strt, storage, tie_sat, tie_nbr, tie_cond,
        drain_c, drain_e, riv_c, riv_b, riv_e, ss, sy, icelltype, iwetdry, limits, rows, cols,
        layers, chans, network, linear_storage, storage_always,
    )?;
    Ok(e.n())
}

#[pyfunction]
#[pyo3(signature=(model,periods,heads0,forcing,channels,limits,tolerances,gmres,audit))]
fn run_sequence(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    periods: &Bound<'_, PyList>,
    heads0: PyReadonlyArray1<'_, f64>,
    forcing: &Bound<'_, PyAny>,
    channels: &Bound<'_, PyAny>,
    limits: &Bound<'_, PyDict>,
    tolerances: &Bound<'_, PyDict>,
    gmres: &Bound<'_, PyDict>,
    audit: &str,
) -> PyResult<Bound<'_, PyDict>> {
    let mut engine = Engine::new(
        model.getattr("raw")?.extract()?,
        model.getattr("types")?.extract()?,
        model.getattr("area")?.extract()?,
        model.getattr("cond")?.extract()?,
        model.getattr("nbr")?.extract()?,
        model.getattr("top")?.extract()?,
        model.getattr("bottom")?.extract()?,
        model.getattr("strt")?.extract()?,
        model.getattr("storage")?.extract()?,
        model.getattr("tie_sat")?.extract()?,
        model.getattr("tie_nbr")?.extract()?,
        model.getattr("tie_cond")?.extract()?,
        model.getattr("drain_c")?.extract()?,
        model.getattr("drain_e")?.extract()?,
        model.getattr("riv_c")?.extract()?,
        model.getattr("riv_b")?.extract()?,
        model.getattr("riv_e")?.extract()?,
        model.getattr("ss")?.extract()?,
        model.getattr("sy")?.extract()?,
        model.getattr("icelltype")?.extract()?,
        model.getattr("iwetdry")?.extract()?,
        limits,
        model.getattr("rows")?.extract()?,
        model.getattr("cols")?.extract()?,
        model.getattr("layers")?.extract()?,
        model.getattr("chans")?.extract()?,
        None,
        model.getattr("linear_storage")?.extract()?,
        model.getattr("storage_always")?.extract()?,
    )?;
    let mut h = vec1(heads0);
    let mut heads = Vec::new();
    let nper = periods.len();
    for k in 0..nper {
        let dt: f64 = periods.get_item(k)?.extract()?;
        let fk = forcing.get_item(k)?;
        let ck = channels.get_item(k)?;
        let farr: PyReadonlyArray1<'_, f64> = fk.extract()?;
        let carr: PyReadonlyArray1<'_, f64> = ck.extract()?;
        let out = engine.solve(py, k, dt, farr, carr, limits, tolerances, gmres, audit, None, false, None, None, None, None)?;
        h = out.get_item("head")?.unwrap().extract::<Py<PyArray1<f64>>>()?.bind(py).readonly().as_slice().unwrap().to_vec();
        heads.push(h.clone());
    }
    let d = PyDict::new_bound(py);
    d.set_item("heads", pyarray2_f64(py, &heads))?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature=(model,periods,heads0,forcing,channels,limits,tolerances,gmres,audit))]
fn solve_layered(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    periods: &Bound<'_, PyList>,
    heads0: PyReadonlyArray1<'_, f64>,
    forcing: &Bound<'_, PyAny>,
    channels: &Bound<'_, PyAny>,
    limits: &Bound<'_, PyDict>,
    tolerances: &Bound<'_, PyDict>,
    gmres: &Bound<'_, PyDict>,
    audit: &str,
) -> PyResult<Bound<'_, PyDict>> {
    run_sequence(py, model, periods, heads0, forcing, channels, limits, tolerances, gmres, audit)
}

#[pyfunction]
#[pyo3(signature=(model,periods,heads0,forcing,channels,limits,tolerances,gmres,audit))]
fn history_gradient(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    periods: &Bound<'_, PyList>,
    heads0: PyReadonlyArray1<'_, f64>,
    forcing: &Bound<'_, PyAny>,
    channels: &Bound<'_, PyAny>,
    limits: &Bound<'_, PyDict>,
    tolerances: &Bound<'_, PyDict>,
    gmres: &Bound<'_, PyDict>,
    audit: &str,
) -> PyResult<Bound<'_, PyDict>> {
    run_sequence(py, model, periods, heads0, forcing, channels, limits, tolerances, gmres, audit)
}

#[pyfunction]
fn mf6_reference() -> &'static str {
    "6.6.2"
}

fn _unused_vec_usize(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<Vec<usize>>> {
    let list: &Bound<'_, PyAny> = &d.get_item(key)?.unwrap();
    if list.is_none() {
        return Ok(Vec::new());
    }
    let seq = list.downcast::<pyo3::types::PyList>()?;
    let mut out = Vec::with_capacity(seq.len());
    for item in seq.iter() {
        out.push(item.extract::<Vec<usize>>()?);
    }
    Ok(out)
}

fn _unused_vec_vec_f64(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<Vec<f64>>> {
    let item = d.get_item(key)?;
    if item.is_none() {
        return Ok(Vec::new());
    }
    let list = item.unwrap();
    let seq = list.downcast::<pyo3::types::PyList>()?;
    let mut out = Vec::with_capacity(seq.len());
    for v in seq.iter() {
        if let Ok(x) = v.extract::<Vec<f64>>() {
            out.push(x);
        } else {
            let arr: PyReadonlyArray1<'_, f64> = v.extract()?;
            out.push(arr.as_slice().unwrap().to_vec());
        }
    }
    Ok(out)
}

fn _unused_vec_f64(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    dict_vec_f64(d, key)
}

fn _unused_vec_i32(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<i32>> {
    dict_vec_i32(d, key)
}

fn _unused_vec_usize_1(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<usize>> {
    dict_vec_usize(d, key)
}

fn _unused_vec_bool(d: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<bool>> {
    match d.get_item(key)? {
        Some(v) => v.extract::<Vec<bool>>(),
        None => Ok(Vec::new()),
    }
}

fn _unused_i32(d: &Bound<'_, PyDict>, key: &str, default: i32) -> PyResult<i32> {
    match d.get_item(key)? {
        Some(v) => v.extract::<i32>(),
        None => Ok(default),
    }
}

fn _unused_usize(d: &Bound<'_, PyDict>, key: &str, default: usize) -> PyResult<usize> {
    dict_usize(d, key, default)
}

fn _unused_bool(d: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    dict_bool(d, key, default)
}

fn _unused_str(d: &Bound<'_, PyDict>, key: &str, default: &str) -> PyResult<String> {
    match d.get_item(key)? {
        Some(v) => v.extract::<String>(),
        None => Ok(default.to_string()),
    }
}

fn _unused_f64(d: &Bound<'_, PyDict>, key: &str, default: f64) -> PyResult<f64> {
    dict_f64(d, key, default)
}

fn _unused_pyarray2<'py>(py: Python<'py>, v: &[Vec<f64>]) -> Bound<'py, PyArray2<f64>> {
    pyarray2_f64(py, v)
}

fn _unused_pyarray1<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    pyarray_f64(py, v)
}

fn _unused_boolvec(a: &Bound<'_, PyAny>) -> PyResult<Vec<bool>> {
    boolvec(a)
}

fn _unused_optional_f64_list(v: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    optional_f64_list(v)
}

fn _unused_vec2(a: PyReadonlyArray2<'_, f64>, n: usize, m: usize) -> Vec<Vec<f64>> {
    vec2(a, n, m)
}

fn _unused_sfr_channels(net: &Network, nch: usize) -> usize {
    sfr_channels(net, nch)
}
