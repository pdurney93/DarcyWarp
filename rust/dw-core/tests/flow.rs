// SPDX-License-Identifier: AGPL-3.0-only
use dw_core::routing::Network;
use dw_core::*;

fn system(status: Vec<i32>, threads: usize) -> (Model, Step) {
    let n = status.len();
    let grid = Grid {
        shape: [1, 1, n],
        dx: vec![1.; n],
        dy: vec![1.],
        interfaces: [vec![1.; n], vec![0.; n]].concat(),
        status,
        barriers: vec![],
    };
    let model = Model::new(grid, vec![1.; 3 * n], threads).unwrap();
    let step = Step {
        initial: vec![0.; n],
        fixed: vec![0.; n],
        source: vec![0.; n],
        ghb: vec![0.; n],
        ghb_head: vec![0.; n],
        convertible: vec![0; n],
        previous: vec![0.; n],
        previous_low: Vec::new(),
        ss: vec![0.; n],
        sy: vec![0.; n],
        dt: 0.,
        stresses: vec![],
        streams: Network::default(),
        uzf: Vec::new(),
        lak: Vec::new(),
        mvr: Vec::new(),
    };
    (model, step)
}

#[test]
fn fixed_endpoints_and_duplicate_observations() {
    let (mut m, mut s) = system(vec![2, 1, 1, 1, 2], 1);
    s.fixed[0] = 1.;
    m.solve(s.clone(), Controls::default()).unwrap();
    for (j, h) in m.state().unwrap().head.iter().enumerate() {
        assert!((h - (1. - j as f64 / 4.)).abs() < 1e-12);
    }
    let (cost, g) = m.log_k_gradient(&[(2, 0., 1.), (2, 0., 2.)]).unwrap();
    assert!((cost - 0.625).abs() < 1e-12);
    assert!((g[0] - 5. / 32.).abs() < 1e-12);
    let rev = m.revision();
    s.source[0] = f64::NAN;
    assert!(m.solve(s, Controls::default()).is_err());
    assert_eq!(m.revision(), rev);
    assert_eq!(
        m.log_k_gradient(&[(2, 0., 1.), (2, 0., 2.)]).unwrap(),
        (cost, g)
    );
    m.update_k(vec![2.; 15]).unwrap();
    assert!(m.state().is_err());
}
#[test]
fn signed_storage_and_old_head() {
    let (mut m, mut s) = system(vec![1], 1);
    s.ss[0] = 2.;
    s.previous[0] = 12.;
    s.dt = 0.25;
    s.source[0] = -2.4;
    m.solve(s, Controls::default()).unwrap();
    let a = m.state().unwrap();
    assert!((a.head[0] - 11.7).abs() < 1e-13);
    assert!((a.storage[0] + 2.4).abs() < 1e-13);
    let d = Fields::from([("head".into(), vec![1.])]);
    let g = m
        .action(&d, &["source".into(), "previous".into(), "ss".into()], true)
        .unwrap()
        .values;
    assert!((g["previous"][0] - 1.).abs() < 1e-13);
    assert!((g["ss"][0] - 0.15).abs() < 1e-13);
    assert!((g["source"][0] - 0.125).abs() < 1e-13);
}
#[test]
fn reject_floating_component_even_if_balanced() {
    let (mut m, s) = system(vec![2, 1, 0, 1, 1], 1);
    assert!(m
        .solve(s, Controls::default())
        .unwrap_err()
        .contains("ungrounded"));
}

#[test]
fn sealed_horizontal_barrier_survives_conductivity_updates() {
    let status = vec![2, 1, 1, 2];
    let (_, mut step) = system(status.clone(), 1);
    let grid = Grid {
        shape: [1, 1, 4],
        dx: vec![1.; 4],
        dy: vec![1.],
        interfaces: [vec![1.; 4], vec![0.; 4]].concat(),
        status,
        barriers: vec![(1, 2, 0.)],
    };
    let mut model = Model::new(grid.clone(), vec![1.; 12], 1).unwrap();
    step.fixed[0] = 1.;
    for k in [1., 2.] {
        model.update_k(vec![k; 12]).unwrap();
        model.solve(step.clone(), Controls::default()).unwrap();
        let state = model.state().unwrap();
        assert!((state.head[1] - 1.).abs() < 1e-12 && state.head[2].abs() < 1e-12);
        assert!(state.flux.iter().all(|q| q.abs() < 1e-12));
    }
    let mut floating = grid;
    floating.status[3] = 1;
    let mut model = Model::new(floating, vec![1.; 12], 1).unwrap();
    assert!(model
        .solve(step, Controls::default())
        .unwrap_err()
        .contains("ungrounded"));
}

#[test]
fn recharge_predictor_preserves_transient_storage_at_the_dry_transition() {
    let (mut m, mut s) = system(vec![1], 1);
    s.dt = 1.;
    s.convertible[0] = 1;
    s.sy[0] = 0.2;
    s.initial[0] = 1e-10;
    s.previous[0] = s.initial[0];
    s.source[0] = 0.001;
    let r = m.solve(s.clone(), Controls::default()).unwrap();
    assert_eq!((r.dry_source_cells, r.seeded_cells), (1, 1));
    let state = m.state().unwrap();
    assert!((state.storage[0] - s.source[0]).abs() < 1e-12);
    assert!((state.head[0] - 0.005).abs() < 1e-6);
    s.initial[0] = 2e-7;
    let r = m.solve(s, Controls::default()).unwrap();
    assert_eq!(r.seeded_cells, 0);
}

#[test]
fn transient_rewetting_is_local_and_preserves_the_storage_datum() {
    let (mut m, mut s) = system(vec![1, 0, 1], 1);
    s.dt = 1.;
    s.convertible.fill(1);
    s.initial.fill(-0.5);
    s.source = vec![0.05, 0., 0.025];
    s.ghb[0] = 1.;
    s.sy[2] = 0.1;
    s.previous[2] = 0.25;
    // The GHB already grounds cell 0. Cell 2 needs a nonzero yield slope.
    let r = m.solve(s.clone(), Controls::default()).unwrap();
    assert_eq!(
        (r.dry_source_cells, r.seeded_cells, r.stalled_seeds),
        (2, 1, 0)
    );
    let a = m.state().unwrap();
    assert!((a.head[0] - 0.05).abs() < 1e-12);
    assert!((a.head[2] - 0.5).abs() < 1e-6);
    assert!((a.storage[2] - s.source[2]).abs() < 1e-12);
    let heads = a.head.clone();
    let checkpoint = m.checkpoint().unwrap();
    let revision = m.revision();

    // Removing the only restraint cannot be repaired by raising a head.
    s.sy[2] = 0.;
    assert!(m
        .solve(s, Controls::default())
        .unwrap_err()
        .contains("ungrounded"));
    assert_eq!(m.revision(), revision);
    assert_eq!(m.state().unwrap().head, heads);
    m.restore(&checkpoint).unwrap();
    assert_eq!(m.state().unwrap().head, heads);
}

#[test]
fn confined_column_uses_one_vertical_block_in_pcg_and_replay() {
    let status = vec![2, 1, 1, 1, 1, 1, 1, 2];
    let (_, mut step) = system(status.clone(), 1);
    let grid = Grid {
        shape: [8, 1, 1],
        dx: vec![1.],
        dy: vec![1.],
        interfaces: (0..=8).rev().map(f64::from).collect(),
        status,
        barriers: vec![],
    };
    let mut model = Model::new(grid, vec![1.; 24], 1).unwrap();
    step.fixed[0] = 7.;
    let report = model.solve(step.clone(), Controls::default()).unwrap();
    assert!(report.pcg && report.vertical_lines);
    assert_eq!(report.iterations, 1);
    for (k, h) in model.state().unwrap().head.iter().enumerate() {
        assert!((h - (7. - k as f64)).abs() < 1e-12);
    }
    let mut replay = model.workspace().unwrap();
    let report = replay.solve(step, Controls::default()).unwrap();
    assert!(report.vertical_lines);
    assert_eq!(model.state().unwrap().head, replay.state().unwrap().head);
}

#[test]
fn dry_vertical_connection_preserves_an_equilibrated_warm_start() {
    let status = vec![1, -1, 2];
    let (_, mut s) = system(status.clone(), 1);
    let grid = Grid {
        shape: [3, 1, 1],
        dx: vec![1.],
        dy: vec![1.],
        interfaces: vec![1., 0., -1., -2.],
        status,
        barriers: vec![],
    };
    let mut m = Model::new(grid, vec![1.; 9], 1).unwrap();
    s.dt = 1.;
    s.convertible[0] = 1;
    s.source[0] = 0.125;
    s.sy[0] = 0.2;
    s.fixed[2] = -1.5;
    s.initial[0] = -1.;
    s.previous[0] = -1.;
    m.solve(s.clone(), Controls::default()).unwrap();
    s.initial = m.state().unwrap().head.clone();
    assert!(s.initial[0] < 0.);
    s.previous = s.initial.clone();
    let r = m.solve(s.clone(), Controls::default()).unwrap();
    assert_eq!((r.dry_source_cells, r.seeded_cells, r.outer), (1, 0, 0));
    assert_eq!(m.state().unwrap().head, s.previous);
    m.update_k(vec![2.; 9]).unwrap();
    let r = m.solve(s.clone(), Controls::default()).unwrap();
    assert_eq!(r.seeded_cells, 0);
    assert!(m.state().unwrap().head[0] < s.previous[0]);
    s.dt = 0.;
    assert_eq!(m.solve(s, Controls::default()).unwrap().seeded_cells, 1);
}

#[test]
fn dry_source_can_open_a_face_into_a_floating_neighbour() {
    let (mut m, mut s) = system(vec![1, 1], 1);
    s.dt = 1.;
    s.convertible.fill(1);
    s.ghb[0] = 1.;
    s.source[0] = 0.25;
    let r = m.solve(s, Controls::default()).unwrap();
    assert_eq!((r.dry_source_cells, r.seeded_cells), (1, 1));
    for h in &m.state().unwrap().head {
        assert!((h - 0.25).abs() < 1e-10);
    }
}

#[test]
fn near_dry_line_search_recovers_once_within_the_newton_budget() {
    let (mut m, mut s) = system(vec![1, 2], 1);
    s.dt = 1.;
    s.convertible.fill(1);
    s.source[0] = 0.25;
    s.initial[0] = 1e-12;
    s.previous[0] = s.initial[0];
    let limited = Controls {
        max_outer: 1,
        ..Default::default()
    };
    assert!(m
        .solve(s.clone(), limited)
        .unwrap_err()
        .contains("outer iteration limit"));
    assert!(m.state().is_err());
    let r = m.solve(s.clone(), Controls::default()).unwrap();
    assert_eq!(
        (r.dry_source_cells, r.seeded_cells, r.stalled_seeds),
        (1, 1, 1)
    );
    assert!(r.trials >= 28 + r.outer);
    let recovered = m.state().unwrap().head[0];
    assert!((recovered - 0.5).abs() < 1e-6);
    // The undamped 1% seed would overshoot the small-inflow solution.
    s.source[0] = 1e-8;
    let r = m.solve(s.clone(), Controls::default()).unwrap();
    assert_eq!(r.stalled_seeds, 1);
    assert!(r.trials > 28 + r.outer);
    assert!((m.state().unwrap().flux[0] - s.source[0]).abs() < 1e-12);
    s.source[0] = 0.25;
    s.initial[0] = 1e-6;
    let r = m.solve(s, Controls::default()).unwrap();
    assert_eq!((r.dry_source_cells, r.seeded_cells), (1, 0));
    assert!((m.state().unwrap().head[0] - recovered).abs() < 1e-9);
}

#[test]
fn hierarchy_recovers_affine_profile() {
    let mut cells = vec![1; 513];
    cells[0] = 2;
    cells[512] = 2;
    let (mut m, mut s) = system(cells, 2);
    s.fixed[512] = 8.;
    let opts = Controls {
        relative: 1e-10,
        absolute: 1e-15,
        ..Default::default()
    };
    m.solve(s.clone(), opts).unwrap();
    let a = m.state().unwrap().head.clone();
    for (j, h) in a.iter().enumerate() {
        assert!((h - j as f64 / 64.).abs() < 1e-8);
    }
    // Exercise renormalisation from the verified residual after a restart.
    let report = m
        .solve(
            s,
            Controls {
                force_gmres: true,
                restart: 3,
                ..opts
            },
        )
        .unwrap();
    assert!(report.iterations > 3);
    for (x, y) in a.iter().zip(&m.state().unwrap().head) {
        assert!((x - y).abs() < 1e-8);
    }
}

#[test]
fn checkpoint_is_bound_to_the_operator_even_at_equilibrium() {
    // A constant head passes the residual test for either conductivity.
    // Its sensitivity to pumping is different, so a residual check alone
    // cannot authenticate the checkpoint.
    let (mut model, step) = system(vec![2, 1, 2], 1);
    model.solve(step.clone(), Controls::default()).unwrap();
    let receipt = model.checkpoint().unwrap();
    let mut replay = model.workspace().unwrap();
    replay.restore(&receipt).unwrap();
    model.update_k(vec![2.; 9]).unwrap();
    model.solve(step, Controls::default()).unwrap();
    assert!(
        model.restore(&receipt).is_err(),
        "stale conductivity accepted"
    );
    let (mut other, _) = system(vec![2, 1, 2], 1);
    assert!(other.restore(&receipt).is_err());
    let tangent = Fields::from([("source".into(), vec![0., 1., 0.])]);
    let solve =
        |m: &mut Model| m.action(&tangent, &["head".into()], false).unwrap().values["head"][1];
    assert_eq!(solve(&mut model), 0.25);
    assert_eq!(solve(&mut replay), 0.5);
    replay.restore(&receipt).unwrap();
}

#[test]
fn cached_hierarchy_tracks_storage_boundary_k_and_rollback() {
    for force_gmres in [false, true] {
        verify_hierarchy_reuse(Controls {
            force_gmres,
            ..Default::default()
        });
    }
}

fn verify_hierarchy_reuse(opts: Controls) {
    let size = 257;
    let mut status = vec![1; size];
    status[0] = 2;
    let (mut model, mut step) = system(status.clone(), 2);
    step.dt = 1.;
    step.source[125] = 0.2;
    step.ss.fill(0.15);
    step.fixed[0] = 1.5;
    let solve = |m: &mut Model, s: &Step| {
        m.solve(s.clone(), opts).unwrap();
        (
            m.state().unwrap().head.clone(),
            m.log_k_gradient(&[(125, 1., 1.)]).unwrap(),
        )
    };
    let first = solve(&mut model, &step);
    let receipt = model.checkpoint().unwrap();
    step.dt = 0.25;
    step.ghb[123] = 2.;
    step.ghb_head[123] = 0.45;
    let next = solve(&mut model, &step);
    assert_ne!(first, next);
    assert_eq!(next, solve(&mut model.workspace().unwrap(), &step));
    model.restore(&receipt).unwrap();
    assert_eq!(model.log_k_gradient(&[(125, 1., 1.)]).unwrap(), first.1);
    // Fail after changing the diagonal, then use the old accepted adjoint.
    let limit = Controls {
        max_linear: 1,
        ..opts
    };
    assert!(model.solve(step.clone(), limit).is_err());
    assert_eq!(model.state().unwrap().head, first.0);
    assert_eq!(model.log_k_gradient(&[(125, 1., 1.)]).unwrap(), first.1);
    // Positive finite input, but the two half resistances overflow.
    assert!(model.update_k(vec![f64::from_bits(1); size * 3]).is_err());
    assert_eq!(model.log_k_gradient(&[(125, 1., 1.)]).unwrap(), first.1);
    let mut replay = model.workspace().unwrap();
    model.update_k(vec![2.; size * 3]).unwrap();
    replay.restore(&receipt).unwrap();
    assert_eq!(replay.log_k_gradient(&[(125, 1., 1.)]).unwrap(), first.1);
    let after = solve(&mut model, &step);
    assert_ne!(after, next);
    let (mut fresh, _) = system(status, 2);
    fresh.update_k(vec![2.; size * 3]).unwrap();
    assert_eq!(after, solve(&mut fresh, &step));
}

#[test]
fn storage_cannot_mask_a_later_floating_component() {
    let (mut m, mut s) = system(vec![1, 1, 0, 1, 1], 1);
    s.ss.fill(1.);
    s.dt = 1.;
    m.solve(s.clone(), Controls::default()).unwrap();
    s.ss[3..].fill(0.);
    assert!(m
        .solve(s, Controls::default())
        .unwrap_err()
        .contains("ungrounded"));
}

#[test]
fn parallel_jacobian_and_transpose_match_serial_scatter() {
    // Exercise both sides of the gather threshold with the same model.
    let (nx, ny) = (133, 131);
    let plane = nx * ny;
    let n = 4 * plane;
    let mut status = vec![1; n];
    for (i, s) in status.iter_mut().enumerate() {
        if i % nx == 0 || i % nx == nx - 1 {
            *s = 2;
        } else if i % 101 == 0 {
            *s = if i / plane == 1 { -1 } else { 0 };
        }
    }
    let grid = Grid {
        shape: [4, ny, nx],
        dx: vec![2.; nx],
        dy: vec![3.; ny],
        interfaces: (0..5 * plane).map(|p| 4. - (p / plane) as f64).collect(),
        barriers: vec![(1, 2, 0.1), (2, 3, -0.2)],
        status,
    };
    let run = |threads| {
        let mut model = Model::new(grid.clone(), vec![0.2; 3 * n], threads).unwrap();
        assert!(model.rows() >= 65536);
        let mut head = vec![3.5; n];
        head[0] = 3.8;
        let mut source = vec![0.; n];
        source[4] = -0.01;
        let step = Step {
            initial: head.clone(),
            previous: head.clone(),
            previous_low: Vec::new(),
            fixed: head,
            source,
            ghb: vec![0.; n],
            ghb_head: vec![0.; n],
            convertible: (0..n).map(|i| i32::from(i < plane)).collect(),
            ss: vec![1.; n],
            sy: vec![0.1; n],
            dt: 1.,
            stresses: vec![],
            streams: Network::default(),
            uzf: Vec::new(),
            lak: Vec::new(),
            mvr: Vec::new(),
        };
        let report = model.solve(step, Controls::default()).unwrap();
        assert!(!report.pcg);
        let gradient = model.log_k_gradient(&[(4, 3., 1.), (2, 3.5, 1.)]).unwrap();
        let state = model.state().unwrap();
        (
            report.iterations,
            state.head.clone(),
            state.flux.clone(),
            gradient,
        )
    };
    let serial = run(1);
    let threaded = run(3);
    assert_eq!(serial.0, threaded.0);
    assert!(serial.1 == threaded.1);
    assert!(serial.2 == threaded.2);
    assert!(serial.3 == threaded.3);
}

#[test]
fn switching_drain_retains_physical_derivative_and_rejects_unrestrained_replay() {
    // Recharge at a drain switch gives a zero initial tangent. Two
    // coincident entries share the discharge in proportion to conductance.
    let (mut m, mut s) = system(vec![1], 1);
    s.initial[0] = 1.;
    s.convertible[0] = 1;
    s.source[0] = 0.25;
    for c in [1.5, 0.5] {
        s.stresses.push(Stress {
            cell: 0,
            kind: 0,
            values: [c, 1., 0., 0.],
            knots: vec![],
        });
    }
    let report = m.solve(s.clone(), Controls::default()).unwrap();
    assert!(report.shifted_corrections > 0);
    assert_eq!(report.seeded_cells, 0);
    let checkpoint = m.checkpoint().unwrap();
    let revision = m.revision();
    let a = m.state().unwrap();
    assert!((a.head[0] - 1.125).abs() < 1e-11);
    assert!((a.stress[0] - 0.1875).abs() < 1e-11);
    assert!(a.residual[0].abs() <= 1e-12);
    // Balanced but floating at the initial head. Artificial diagonals
    // must never ground this step or survive a failed solve.
    s.source[0] = 0.;
    assert!(m
        .solve(s, Controls::default())
        .unwrap_err()
        .contains("ungrounded"));
    assert_eq!(revision, m.revision());
    let seed = Fields::from([("head".into(), vec![1.])]);
    for restore in [false, true] {
        if restore {
            m.restore(&checkpoint).unwrap();
        }
        let gradient = m.action(&seed, &["source".into()], true).unwrap().values;
        assert!((gradient["source"][0] - 0.5).abs() < 1e-12);
    }
}

#[test]
fn drain_switch_cannot_hide_an_unrelated_floating_component() {
    let (mut m, mut s) = system(vec![1, 0, 1], 1);
    s.convertible.fill(1);
    s.initial.fill(1.);
    s.source[0] = 0.1;
    s.stresses.push(Stress {
        cell: 0,
        kind: 0,
        values: [1., 1., 0., 0.],
        knots: vec![],
    });
    assert!(m
        .solve(s, Controls::default())
        .unwrap_err()
        .contains("ungrounded"));
    assert!(m.state().is_err());
}

#[test]
fn isolated_dry_equation_preserves_flux_and_has_no_unique_gradient() {
    // The unforced second cell can drain only to a fixed head below
    // its bottom. Once dry it has a zero equation and a zero column.
    let (_, mut s) = system(vec![2, 1, 0, 1], 1);
    let grid = Grid {
        shape: [1, 1, 4],
        dx: vec![1.; 4],
        dy: vec![1.],
        interfaces: vec![0., 1., 1., 1., -1., 0., 0., 0.],
        status: vec![2, 1, 0, 1],
        barriers: vec![],
    };
    let mut m = Model::new(grid, vec![1.; 12], 1).unwrap();
    s.initial.fill(1.);
    s.fixed[0] = -0.5;
    s.convertible.fill(1);
    s.source[3] = 0.25;
    s.stresses.push(Stress {
        cell: 3,
        kind: 0,
        values: [1., 1., 0., 0.],
        knots: vec![],
    });
    let report = m.solve(s, Controls::default()).unwrap();
    assert_eq!(report.dry_zero_rows, 1);
    let cp = m.checkpoint().unwrap();
    for restore in [false, true] {
        if restore {
            m.restore(&cp).unwrap();
        }
        let a = m.state().unwrap();
        assert_eq!(a.head[1], 0.);
        assert_eq!(a.residual[1], 0.);
        assert_eq!(a.flux[0], 0.);
        assert!((a.head[3] - 1.25).abs() < 1e-11);
        assert!(m
            .log_k_gradient(&[(1, 0., 1.)])
            .unwrap_err()
            .contains("no unique derivative"));
    }
}

#[test]
fn compensated_perched_trial_preserves_inflow_and_head_restraint() {
    // A dry free row can take a range of heads when the only wet
    // neighbour is below its bottom. A weak GHB still
    // supplies water above the bottom. A higher wet CHD must rewet the cell.
    let (_, mut s) = system(vec![2, 1, 0, 1], 1);
    let grid = Grid {
        shape: [1, 1, 4],
        dx: vec![1.; 4],
        dy: vec![1.],
        interfaces: vec![4., 4., 4., 4., 0., 2., 0., 0.],
        status: vec![2, 1, 0, 1],
        barriers: vec![],
    };
    let mut m = Model::new(grid, vec![1.; 12], 1).unwrap();
    s.initial.fill(4.);
    s.convertible.fill(1);
    s.source[3] = 0.25;
    s.stresses.push(Stress {
        cell: 3,
        kind: 0,
        values: [1., 4., 0., 0.],
        knots: vec![],
    });
    // The last two trials start inside the quadratic cap. A decrease
    // towards a lower wet neighbour can reach the exact dry endpoint.
    // A wet donor even just above bottom must keep the equation active.
    for (initial, fixed, ghb, want, dry) in [
        (4., 1., 0., 2., 1),
        (4., 1., 0.01, 2.5, 0),
        (4., 3., 0., 3., 0),
        (2. + 1e-8, 1., 0., 2., 1),
        (2. + 1e-8, 2. + 5e-9, 0., 2. + 5e-9, 0),
    ] {
        s.initial[1] = initial;
        s.fixed[0] = fixed;
        s.ghb[1] = ghb;
        s.ghb_head[1] = 2.5;
        let mut controls = Controls::default();
        if initial < 3. {
            // Resolve the wet solution five nanometres above bottom.
            controls.head_tol = 1e-11;
        }
        let report = m.solve_compensated(s.clone(), controls).unwrap();
        let a = m.state().unwrap();
        assert_eq!(report.dry_zero_rows, dry);
        if ghb > 0. {
            assert!(a.head[1] > 2. && a.head[1] < want);
        } else {
            assert!(
                (a.head[1] - want).abs() < 1e-9,
                "initial {initial}, got {}, want {want}",
                a.head[1]
            );
        }
        assert!(a.residual[1].abs() < 1e-11);
    }
}

#[test]
fn polish_weak_chd_row_even_after_global_convergence() {
    let (mut m, mut s) = system(vec![2, 1, 1], 1);
    s.convertible.fill(1);
    s.initial.fill(1.);
    s.fixed[0] = 1.;
    // The first row balances a unit GHB discharge. The second row
    // sees no flux yet. Global residual and head RMS pass initially,
    // but the second source exceeds its own flow scale by 50x.
    s.source[1] = 1.;
    s.ghb[1] = 1.;
    s.source[2] = 5e-11;
    s.stresses.push(Stress {
        cell: 1,
        kind: 0,
        values: [1., 1., 0., 0.],
        knots: vec![],
    });
    let report = m.solve(s, Controls::default()).unwrap();
    assert!(report.outer > 0);
    assert_eq!(report.shifted_corrections, 0);
    let a = m.state().unwrap();
    assert!(a.head[2] > a.head[1]);
    assert!(a.residual[2].abs() <= 1e-12);
}

#[test]
fn compensated_drain_keeps_depth_and_snapshot() {
    let (_, mut s) = system(vec![2, 1], 1);
    let grid = Grid {
        shape: [1, 1, 2],
        dx: vec![1.; 2],
        dy: vec![1.],
        interfaces: vec![0., 840., -1., 740.],
        status: vec![2, 1],
        barriers: vec![],
    };
    let mut m = Model::new(grid, vec![1000., 1000., 1000., 10., 10., 10.], 1).unwrap();
    s.initial[1] = 840.;
    s.convertible.fill(1);
    s.source[1] = 0.125;
    s.stresses.push(Stress {
        cell: 1,
        kind: 0,
        values: [1., 840., 0., 0.],
        knots: vec![],
    });
    m.solve_compensated(s.clone(), Controls::default()).unwrap();
    let snapshot = m.checkpoint().unwrap();
    let state = m.state().unwrap();
    let hi = state.head[1];
    let lo = state.head_low[1];
    let factor = hi * 1000. / (2. * 0.999999 * 1e-6 * 10000.);
    assert!((factor * (hi - 740.).powi(2) - 0.125).abs() > 1e-10);
    assert!((factor * ((hi - 740.) + lo).powi(2) - 0.125).abs() < 1e-13);
    assert!(lo.abs() <= 0.5 * (hi.next_up() - hi));
    assert!(m.log_k_gradient(&[(1, 740., 1.)]).is_err());
    s.source[1] = 1.;
    m.solve_compensated(s.clone(), Controls::default()).unwrap();
    m.restore(&snapshot).unwrap();
    let restored = m.state().unwrap();
    assert_eq!((restored.head[1], restored.head_low[1]), (hi, lo));
    assert!(restored.residual[1].abs() < 1e-13);
    s.stresses.clear();
    assert!(m.solve_compensated(s, Controls::default()).is_err());
    assert_eq!(m.state().unwrap().head_low[1], lo);
}

#[test]
fn disconnected_weak_component_must_move_from_nine_to_eight() {
    for force_gmres in [false, true] {
        let (mut m, mut s) = system(vec![2, 1, 0, 1, 1], 1);
        s.initial.fill(9.);
        s.fixed[0] = 9.;
        s.ghb[3] = 1e-12;
        s.ghb_head[3] = 8.;
        let report = m
            .solve(
                s,
                Controls {
                    force_gmres,
                    ..Controls::default()
                },
            )
            .unwrap();
        let state = m.state().unwrap();
        assert!((state.head[3] - 8.).abs() < 1e-7, "{:?}", state.head);
        assert!((state.head[4] - 8.).abs() < 1e-7);
        assert!(report.outer > 0);
        assert_eq!(state.head[1], 9.);
        assert_eq!(report.datum_corrections, 1);
        assert!(state.residual[3].abs() < 1e-20);
    }
}

#[test]
fn weak_storage_after_steady_uses_the_previous_head() {
    let (mut m, mut s) = system(vec![1, 1], 1);
    s.initial.fill(8.);
    s.ghb[0] = 1.;
    s.ghb_head[0] = 8.;
    m.solve(s.clone(), Controls::default()).unwrap();
    s.previous = m.state().unwrap().head.clone();
    s.ghb[0] = 0.;
    s.initial.fill(9.);
    s.ss.fill(1e-13);
    s.dt = 1.;
    m.solve(s, Controls::default()).unwrap();
    for &h in &m.state().unwrap().head {
        assert!((h - 8.).abs() < 1e-7);
    }
}

#[test]
fn remote_ghb_cannot_mask_an_unbalanced_interior_row() {
    let (mut m, mut s) = system(vec![1, 1, 1], 1);
    s.initial.fill(1.);
    s.ghb[0] = 1e10;
    s.source[0] = 1e10;
    // Global relative, head RMS and component-mean tests all pass at
    // the initial state. The last cell has no discharge yet.
    s.source[2] = 5e-9;
    let report = m.solve(s, Controls::default()).unwrap();
    let a = m.state().unwrap();
    assert!(report.outer > 0);
    assert!(a.head[2] > a.head[1]);
    assert!(a.residual[2].abs() < 1e-12);
}

#[test]
fn wet_northern_tie_and_connected_dry_group() {
    // At equal heads the northern donor stays wet. A trial below the
    // perched bottom must not settle on that end of the zero-flow interval.
    let (_, mut s) = system(vec![2, 1, 1, 0, 1], 1);
    let grid = Grid {
        shape: [1, 5, 1],
        dx: vec![1.],
        dy: vec![1.; 5],
        interfaces: vec![4., 4., 4., 4., 4., 0., 2., 2., 0., 0.],
        status: vec![2, 1, 1, 0, 1],
        barriers: vec![],
    };
    let mut m = Model::new(grid, vec![1.; 15], 1).unwrap();
    s.initial.fill(4.);
    s.convertible.fill(1);
    s.source[4] = 0.25;
    s.stresses.push(Stress {
        cell: 4,
        kind: 0,
        values: [1., 4., 0., 0.],
        knots: vec![],
    });
    for fixed in [1., 3.] {
        s.fixed[0] = fixed;
        m.solve(s.clone(), Controls::default()).unwrap();
        let a = m.state().unwrap();
        for i in [1, 2] {
            assert!((a.head[i] - fixed.max(2.)).abs() < 1e-8, "{:?}", a.head);
            assert!(a.residual[i].abs() < 1e-11);
        }
        assert!((a.head[4] - 4.25).abs() < 1e-9);
    }
}
