// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::kcycle::{
    unconfined::{Controls, Model, Storage},
    CycleKind,
};

fn strip(h: usize, w: usize) -> Model {
    let n = h * w;
    let mut fixed = vec![0; n];
    for j in 0..h {
        fixed[j * w] = 1;
        fixed[(j + 1) * w - 1] = 1;
    }
    Model {
        shape: [h, w],
        dx: 2.,
        active: vec![1; n],
        fixed,
        values: vec![5.; n],
        conductivity: vec![2.; n],
        bottom: vec![0.; n],
        top: vec![5.; n],
        recharge: vec![0.001; n],
        initial_head: vec![5.; n],
    }
}

fn precise(kind: CycleKind) -> Controls {
    Controls {
        kind,
        hclose: 1e-9,
        abs_tol_min: 1e-10,
        rel_tol: 1e-10,
        dh_rms_tol: 1e-9,
        min_coarse_cells: 32,
        ..Controls::default()
    }
}

#[test]
fn saturated_parabola_odd_edges_and_no_flow_gap() {
    let (h, w) = (29, 45);
    let mut model = strip(h, w);
    // Split the strip in two. Both have a prescribed left and right edge.
    model.active[14 * w..15 * w].fill(0);
    model.fixed[14 * w..15 * w].fill(0);
    for kind in [CycleKind::K, CycleKind::V] {
        let solution = model.solve(&precise(kind)).unwrap();
        for (i, &head) in solution.head.iter().enumerate() {
            let x = i % w;
            let exact = if i / w == 14 {
                0.
            } else {
                5. + 0.001 * 4. * (x * (w - 1 - x)) as f64 / (2. * 2. * 5.)
            };
            assert!((head - exact).abs() < 1e-8, "{kind:?} {i} {head} {exact}");
        }
        let b = solution.balance;
        assert!((b.inflow - 0.004 * ((h - 1) * (w - 2)) as f64).abs() < 1e-12);
        assert!((b.inflow - b.outflow).abs() < 1e-6);
    }
}

#[test]
fn storage_crosses_both_contacts_in_both_directions() {
    let mut m = strip(1, 3);
    let storage = Storage {
        dt: 2.,
        sy: 0.2,
        ss: 0.01,
    };
    // The centre cell moves from below the base to one metre above
    // the top. Both boundaries end at the new head, so face fluxes vanish.
    let dy = 5. * storage.sy;
    let ds = (5. * 5. / 2. + 5.) * storage.ss;
    for (old, new, sign) in [(-1., 6., 1.), (6., -1., -1.)] {
        m.initial_head.fill(old);
        m.values.fill(new);
        m.recharge.fill(sign * (dy + ds) / storage.dt);
        let result = m.solve_step(&precise(CycleKind::V), storage).unwrap();
        assert!((result.head[1] - new).abs() < 1e-8);
        let b = result.balance;
        assert!((b.sy_rate - sign * dy * 2.).abs() < 1e-8);
        assert!((b.ss_rate - sign * ds * 2.).abs() < 1e-8);
        assert!((b.inflow - b.outflow).abs() < 1e-7);
    }
}

#[test]
fn no_false_success_for_invalid_or_unconverged_models() {
    let mut m = strip(3, 7);
    let c = Controls {
        max_outer_iterations: 1,
        ..precise(CycleKind::V)
    };
    assert!(m.solve(&c).err().unwrap().contains("did not converge"));
    assert!(m
        .solve_step(
            &c,
            Storage {
                dt: 0.,
                ss: 0.,
                sy: 0.1
            }
        )
        .is_err());
    m.fixed.fill(0);
    assert!(m.solve(&c).err().unwrap().contains("unanchored"));
    m.fixed[0] = 1;
    m.recharge[2] = f64::NAN;
    assert!(m.solve(&c).is_err());
    m.initial_head.pop();
    assert!(m.solve(&c).is_err());
}

#[test]
fn v_cycle_parallel_is_bitwise_repeatable() {
    let mut m = strip(173, 191);
    m.top.fill(8.);
    let mut c = Controls::default();
    c.use_cpu_v(true);
    let step = Storage {
        dt: 7.,
        sy: 0.2,
        ss: 1e-5,
    };
    let solve = |n| {
        dw_core::worker_pool(n)
            .unwrap()
            .install(|| m.solve_step(&c, step))
            .unwrap()
    };
    let a = solve(1);
    let b = solve(4);
    assert!(a
        .head
        .iter()
        .zip(b.head)
        .all(|(x, y)| x.to_bits() == y.to_bits()));
    assert_eq!(a.cycles, b.cycles);
    assert_eq!(a.outer_iterations, b.outer_iterations);
    assert_eq!(a.balance.max_head_residual, b.balance.max_head_residual);
}

#[test]
fn closed_basin_is_anchored_by_storage_only_for_transient_flow() {
    let mut m = strip(5, 7);
    m.fixed.fill(0);
    m.initial_head.fill(2.);
    let c = precise(CycleKind::V);
    assert!(m.solve(&c).is_err());
    let sol = m
        .solve_step(
            &c,
            Storage {
                dt: 7.,
                sy: 0.2,
                ss: 0.,
            },
        )
        .unwrap();
    let expected = 2. + 7. * 0.001 / 0.2;
    for h in sol.head {
        assert!((h - expected).abs() < 1e-8);
    }
    assert!((sol.balance.inflow - sol.balance.outflow).abs() < 1e-8);
}
