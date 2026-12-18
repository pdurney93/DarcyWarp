// SPDX-License-Identifier: AGPL-3.0-only
//! Run with cargo run --release --locked -p dw-core --example five_cells
use dw_core::{routing::Network, Controls, Grid, Model, Result, Step};

fn main() -> Result<()> {
    let grid = Grid {
        shape: [1, 1, 5],
        dx: vec![1.; 5],
        dy: vec![1.],
        interfaces: [vec![1.; 5], vec![0.; 5]].concat(),
        status: vec![2, 1, 1, 1, 2],
        barriers: vec![],
    };
    // Consecutive kx, ky and kz for each C-order cell.
    let mut model = Model::new(grid, vec![1.; 15], 1)?;
    let step = Step {
        initial: vec![0.; 5],
        fixed: vec![1., 0., 0., 0., 0.],
        source: vec![0.; 5],
        ghb: vec![0.; 5],
        ghb_head: vec![0.; 5],
        convertible: vec![0; 5],
        previous: vec![0.; 5],
        ss: vec![0.; 5],
        sy: vec![0.; 5],
        dt: 0.,
        stresses: vec![],
        streams: Network::default(),
    };
    let report = model.solve(step, Controls::default())?;
    let (cost, gradient) = model.log_k_gradient(&[(2, 0., 1.), (2, 0., 2.)])?;
    println!("Heads {:?}", model.state()?.head);
    println!(
        "Krylov iterations {}  Loss {cost}  Gradient {gradient:?}",
        report.iterations
    );
    assert!((cost - 0.625).abs() < 1e-12 && (gradient[0] - 5. / 32.).abs() < 1e-12);
    Ok(())
}
