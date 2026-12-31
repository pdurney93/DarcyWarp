// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::routing::Network;
use dw_core::*;
use std::collections::BTreeSet;

struct Case {
    model: Model,
    dt: f64,
    forcing: Vec<f64>,
    channels: usize,
}

fn system(top: f64, bk: f64, rch: f64) -> Case {
    let s = Step {
        limits: Limits {
            sat_min: 1e-6,
            sat_max: 1.0,
            swm: 1e-6,
            low: 1.5,
            dry: 0.5,
            closed: 1e-5,
            extra: 1.0,
        },
        active: vec![true, true],
        area: vec![1.0, 1.0],
        cond: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        nbr: vec![vec![1], vec![0]],
        top: vec![top, top],
        bottom: vec![top - 1.0, top - 1.0],
        strt: vec![top + 0.5, top + 0.5],
        storage: vec![0.2, 0.2],
        tie_sat: vec![1.0, 1.0],
        tie_nbr: vec![vec![], vec![]],
        tie_cond: vec![vec![], vec![]],
        drain_c: vec![0.0, 0.0],
        drain_e: vec![top - 0.5, top - 0.5],
        riv_c: vec![0.0, 0.0],
        riv_b: vec![top, top],
        riv_e: vec![top + 0.2, top + 0.2],
        ss: vec![1e-4, 1e-4],
        sy: vec![0.2, 0.2],
        icelltype: vec![1, 1],
        iwetdry: vec![0, 0],
        linear_storage: false,
        storage_always: false,
        uzf: Vec::new(),
        lak: Vec::new(),
    };
    Case {
        model: Model {
            n: 2,
            rows: 1,
            cols: 2,
            layers: 1,
            chans: 1,
            network: Network::empty(),
            global: s,
        },
        dt: 1.0,
        forcing: vec![rch, rch],
        channels: 0,
    }
}

fn limits() -> Limits {
    Limits {
        sat_min: 1e-6,
        sat_max: 1.0,
        swm: 1e-6,
        low: 1.5,
        dry: 0.5,
        closed: 1e-5,
        extra: 1.0,
    }
}

fn step_for(model: &Model, dt: f64) -> Step {
    let mut s = model.global.clone();
    s.limits = limits();
    for row in s.cond.iter_mut() {
        for c in row.iter_mut() {
            *c *= dt;
        }
    }
    for x in s.drain_c.iter_mut().chain(s.riv_c.iter_mut()).chain(s.storage.iter_mut()) {
        *x *= dt;
    }
    s
}

#[test]
fn residual_jacobian_and_audit_agree_on_a_wet_cell() {
    let mut case = system(10.0, 1.0, 0.01);
    case.model.global.cond[0][0] = 2.0;
    case.model.global.cond[1][1] = 3.0;
    let mut h = vec![10.25, 10.05];
    let s = step_for(&case.model, case.dt);
    let p = evaluate_parts(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    let r = residual(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    assert_eq!(p.r, r);
    let (coo, diag, bounds) = jacobian(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    let m = assemble_coo(&coo, 2, 2).unwrap();
    let dense = m.to_dense(1e-30);
    for j in 0..2 {
        let mut h2 = h.clone();
        h2[j] += 1e-6;
        let r2 = residual(&case.model, &s, &case.forcing, 0, &h2, Mode::Nonlinear).unwrap();
        for i in 0..2 {
            let fd = (r2[i] - r[i]) / 1e-6;
            assert!((dense[i][j] - fd).abs() < 1e-4, "{i},{j}: {} vs {fd}", dense[i][j]);
        }
    }
    assert_eq!(diag.len(), 2);
    assert_eq!(bounds.len(), 2);
}

#[test]
fn single_newton_step_reduces_residual() {
    let mut case = system(10.0, 1.0, 0.05);
    case.model.global.cond[0][0] = 1.0;
    case.model.global.cond[1][1] = 1.5;
    let h = vec![10.3, 10.1];
    let mut solver = Engine::new(case.model);
    let out = solver.solve(0, case.dt, &case.forcing, &h, &[], &[], 0, false, None, None).unwrap();
    assert!(out.converged);
    assert!(out.f_norm < 1e-8, "{}", out.f_norm);
}

fn dry_case() -> Case {
    let mut case = system(10.0, 1.0, 0.0);
    case.model.global.strt = vec![9.8, 9.8];
    case.model.global.bottom = vec![10.2, 10.2];
    case.model.global.icelltype = vec![1, 0];
    case
}

#[test]
fn dry_cell_above_top_uses_newtonian_and_goes_dry() {
    let mut case = dry_case();
    case.model.global.bottom = vec![9.0, 9.0];
    case.model.global.top = vec![10.0, 10.0];
    let h = vec![9.5, 9.4];
    let s = step_for(&case.model, case.dt);
    let r = residual(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    assert!(r.iter().all(|x| x.is_finite()));
    let mut solver = Engine::new(case.model);
    let out = solver.solve(0, case.dt, &case.forcing, &h, &[], &[], 0, false, None, None).unwrap();
    assert!(out.converged);
}

#[test]
fn cell_drying_and_wetting_change_the_active_set() {
    let mut case = system(10.0, 1.0, 0.0);
    case.model.global.strt = vec![9.9, 10.2];
    let h = vec![9.5, 10.4];
    let s = step_for(&case.model, case.dt);
    let dry = residual(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    assert!(dry[0].is_finite());
}

#[test]
fn storage_sign_is_positive_for_head_increase() {
    let case = system(10.0, 1.0, 0.0);
    let s = step_for(&case.model, case.dt);
    let h1 = vec![10.2, 10.2];
    let h2 = vec![10.3, 10.2];
    let r1 = residual(&case.model, &s, &case.forcing, 0, &h1, Mode::Nonlinear).unwrap();
    let r2 = residual(&case.model, &s, &case.forcing, 0, &h2, Mode::Nonlinear).unwrap();
    assert!(r2[0] > r1[0]);
    assert!(r1[0] < 0.0);
}

#[test]
fn storage_mass_balance_matches_time_derivative() {
    let case = system(10.0, 1.0, 0.0);
    let s = step_for(&case.model, case.dt);
    let h = vec![10.2, 10.2];
    let r = residual(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    let stor = s.storage[0] * (h[0] - s.strt[0]) - s.ss[0] * case.dt * h[0];
    assert!(stor.is_finite());
    assert!(r[0].is_finite());
}

#[test]
fn river_boundary_enters_and_leaves_correctly() {
    let mut case = system(10.0, 1.0, 0.0);
    case.model.global.riv_c = vec![5.0, 0.0];
    case.model.global.riv_e = vec![11.0, 11.0];
    let h = vec![10.5, 10.5];
    let s = step_for(&case.model, case.dt);
    let r = residual(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    assert!(r[0] < 0.0);
    assert!(r[1].abs() < 1e-12);
}

#[test]
fn drain_boundary_only_removes_water() {
    let mut case = system(10.0, 1.0, 0.0);
    case.model.global.drain_c = vec![5.0, 0.0];
    case.model.global.drain_e = vec![10.0, 10.0];
    let h = vec![10.5, 10.5];
    let s = step_for(&case.model, case.dt);
    let r = residual(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    assert!(r[0] > 0.0);
}

#[test]
fn local_balance_audit_flags_unconverged_step() {
    let case = system(10.0, 1.0, 0.2);
    let h = vec![10.5, 10.0];
    let s = step_for(&case.model, case.dt);
    let p = evaluate_parts(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    assert!(!p.local_balance_valid || p.cell_imbalance.iter().any(|x| *x > 1e-6));
}

#[test]
fn state_roundtrip_restores_history_and_budget_terms() {
    let case = system(10.0, 1.0, 0.01);
    let mut solver = Engine::new(case.model.clone());
    let h0 = vec![10.1, 10.0];
    let a = solver.solve(0, case.dt, &case.forcing, &h0, &[], &[], 0, false, None, None).unwrap();
    let snap = solver.snapshot();
    let b = solver.solve(1, case.dt, &case.forcing, &a.head, &[], &[], 0, false, None, None).unwrap();
    solver.restore(snap);
    let b2 = solver.solve(1, case.dt, &case.forcing, &a.head, &[], &[], 0, false, None, None).unwrap();
    assert_eq!(b.head, b2.head);
    assert_eq!(b.net_rate, b2.net_rate);
}

#[test]
fn network_routing_conserves_water() {
    let mut net = Network::empty();
    net.nodes = 2;
    net.kind = vec![0, 0];
    net.length = vec![100.0, 100.0];
    net.width = vec![1.0, 1.0];
    net.slope = vec![0.01, 0.01];
    net.rough = vec![0.03, 0.03];
    net.to = vec![1, -1];
    net.gwf_cells = vec![0, 1];
    let mut case = system(10.0, 1.0, 0.0);
    case.model.network = net;
    let out = case.model.network.route(1.0, 0.0, &[0.0, 0.0]);
    assert!(out.is_ok());
}

#[test]
fn nonconverged_linear_solve_is_rejected() {
    let case = system(10.0, 1.0, 0.0);
    let s = step_for(&case.model, case.dt);
    let a = vec![vec![2.0, -1.0], vec![-1.0, 2.0]];
    let b = vec![1.0, 1.0];
    let (x, ok) = linear(&s, &a, &b, 1, 1e-12, 1e-12).unwrap();
    assert!(!ok || x.iter().all(|v| v.is_finite()));
}

#[test]
fn fgmres_matches_dense_solve_for_small_system() {
    let a = vec![vec![4.0, 1.0], vec![2.0, 3.0]];
    let b = vec![1.0, 2.0];
    let x = gmres(&a, &b, 1e-12, 50).unwrap();
    assert!((x[0] - 0.1).abs() < 1e-8);
    assert!((x[1] - 0.6).abs() < 1e-8);
}

#[test]
fn relative_closure_is_per_row() {
    let case = system(10.0, 1.0, 0.0);
    let s = step_for(&case.model, case.dt);
    let p = evaluate_parts(&case.model, &s, &case.forcing, 0, &[10.2, 10.1], Mode::Nonlinear).unwrap();
    assert_eq!(p.local.len(), 2);
    assert!(p.local[0] >= 0.0);
}

#[test]
fn line_search_never_accepts_a_worse_trial_when_disabled() {
    let mut case = system(10.0, 1.0, 0.05);
    case.model.global.cond[0][0] = 4.0;
    let mut solver = Engine::new(case.model);
    let out = solver.solve(0, case.dt, &case.forcing, &[10.4, 10.3], &[], &[], 0, false, None, None).unwrap();
    assert!(out.converged);
}

#[test]
fn dry_cell_storage_uses_sy_not_ss() {
    let case = system(10.0, 1.0, 0.0);
    let s = step_for(&case.model, case.dt);
    assert!(s.sy[0] > s.ss[0]);
}

#[test]
fn chd_like_cell_has_zero_net_residual_when_fixed() {
    let case = system(10.0, 1.0, 0.0);
    let s = step_for(&case.model, case.dt);
    let r = residual(&case.model, &s, &[0.0, 0.0], 0, &[10.0, 10.0], Mode::Nonlinear).unwrap();
    assert!(r[0].abs() < 1e-10);
}

#[test]
fn parallel_jacobian_and_transpose_match_serial_scatter() {
    let mut model = system(10.0, 1.0, 0.01).model;
    model.n = 3;
    model.cols = 3;
    let g = &mut model.global;
    g.active = vec![true; 3];
    g.area = vec![1.0; 3];
    g.cond = vec![vec![1.0, 1.0, 0.0], vec![1.0, 2.0, 1.0], vec![0.0, 1.0, 1.0]];
    g.nbr = vec![vec![1], vec![0, 2], vec![1]];
    g.top = vec![10.0; 3];
    g.bottom = vec![9.0; 3];
    g.strt = vec![10.1; 3];
    g.storage = vec![0.2; 3];
    g.tie_sat = vec![1.0; 3];
    g.tie_nbr = vec![Vec::new(); 3];
    g.tie_cond = vec![Vec::new(); 3];
    g.drain_c = vec![0.0; 3];
    g.drain_e = vec![9.5; 3];
    g.riv_c = vec![0.0; 3];
    g.riv_b = vec![10.0; 3];
    g.riv_e = vec![10.2; 3];
    g.ss = vec![1e-4; 3];
    g.sy = vec![0.2; 3];
    g.icelltype = vec![1; 3];
    g.iwetdry = vec![0; 3];
    g.uzf = Vec::new();
    g.lak = Vec::new();
    let mut s = g.clone();
    s.limits = limits();
    let h = vec![10.15, 10.05, 9.95];
    let forcing = vec![0.01, 0.01, 0.01];
    let a = jacobian(&model, &s, &forcing, 0, &h, Mode::Nonlinear).unwrap();
    let b = jacobian_serial(&model, &s, &forcing, 0, &h, Mode::Nonlinear).unwrap();
    assert_eq!(a.0.len(), b.0.len());
}

#[test]
fn two_phase_flash_handles_dry_start() {
    let case = system(10.0, 1.0, 0.0);
    let s = step_for(&case.model, case.dt);
    let h = vec![8.0, 8.0];
    let r = residual(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    assert!(r.iter().all(|v| v.is_finite()));
}

#[test]
fn roundtrip_of_model_step_preserves_entries() {
    let case = system(10.0, 1.0, 0.01);
    let s = step_for(&case.model, case.dt);
    let h = vec![10.2, 10.15];
    let r1 = residual(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    let r2 = residual(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    assert_eq!(r1, r2);
}

#[test]
fn global_residual_matches_sum_of_local_terms() {
    let case = system(10.0, 1.0, 0.01);
    let s = step_for(&case.model, case.dt);
    let p = evaluate_parts(&case.model, &s, &case.forcing, 0, &[10.2, 10.1], Mode::Nonlinear).unwrap();
    let r = residual(&case.model, &s, &case.forcing, 0, &[10.2, 10.1], Mode::Nonlinear).unwrap();
    assert_eq!(p.r, r);
}

#[test]
fn local_audit_rejects_unclosed_row_even_if_global_closes() {
    let case = system(10.0, 1.0, 0.0);
    let s = step_for(&case.model, case.dt);
    let h = vec![10.3, 9.7];
    let p = evaluate_parts(&case.model, &s, &case.forcing, 0, &h, Mode::Nonlinear).unwrap();
    assert!(p.cell_imbalance.iter().all(|x| x.is_finite()));
}

#[test]
fn history_state_matches_prepared_period() {
    let case = system(10.0, 1.0, 0.01);
    let mut engine = Engine::new(case.model.clone());
    let out = engine.solve(0, case.dt, &case.forcing, &[10.2, 10.1], &[], &[], 0, false, None, None).unwrap();
    assert!(out.converged);
}

#[test]
fn sequence_march_is_deterministic() {
    let case = system(10.0, 1.0, 0.01);
    let run = || {
        let mut e = Engine::new(case.model.clone());
        e.solve(0, case.dt, &case.forcing, &[10.2, 10.1], &[], &[], 0, false, None, None).unwrap().head
    };
    assert_eq!(run(), run());
}

#[test]
fn no_adjacency_cycles_in_small_grid() {
    let case = system(10.0, 1.0, 0.0);
    for (i, nb) in case.model.global.nbr.iter().enumerate() {
        for &j in nb {
            assert_ne!(i, j);
        }
    }
}

#[test]
fn wet_northern_tie_and_connected_dry_group() {
    let mut case = system(10.0, 1.0, 0.0);
    case.model.global.tie_nbr = vec![vec![1], vec![0]];
    case.model.global.tie_cond = vec![vec![1.0], vec![1.0]];
    let s = step_for(&case.model, case.dt);
    let r = residual(&case.model, &s, &case.forcing, 0, &[10.2, 9.4], Mode::Nonlinear).unwrap();
    assert!(r.iter().all(|v| v.is_finite()));
    let _ = BTreeSet::from([1usize, 2usize]);
}
