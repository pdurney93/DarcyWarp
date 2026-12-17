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
        ss: vec![0.; n],
        sy: vec![0.; n],
        dt: 0.,
        stresses: vec![],
        streams: Network::default(),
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
    m.solve(
        s,
        Controls {
            force_gmres: true,
            ..opts
        },
    )
    .unwrap();
    for (x, y) in a.iter().zip(&m.state().unwrap().head) {
        assert!((x - y).abs() < 1e-8);
    }
}
