// SPDX-License-Identifier: AGPL-3.0-only
//! Warm package evaluation including Newton derivatives, excluding setup.
use dw_core::lake::*;
use dw_core::uzf::*;
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let package = args.next().expect("uzf or lak");
    let n: usize = args.next().expect("cell count").parse().unwrap();
    let h = vec![5.; n];
    let mut samples = Vec::new();
    if package == "uzf" {
        let c = UzfConfig {
            cell: (0..n).collect(),
            landflag: vec![1; n],
            below: vec![-1; n],
            surfdep: vec![0.4; n],
            vks: vec![0.8; n],
            thtr: vec![0.08; n],
            thts: vec![0.35; n],
            thti: vec![0.2; n],
            eps: vec![5.; n],
            area: vec![100.; n],
            celtop: vec![10.; n],
            celbot: vec![0.; n],
            ntrail: 6,
            capacity: 60,
            stride: 68,
        };
        let f = UzfForcing {
            finf: vec![0.02; n],
            pet: vec![0.001; n],
            extdp: vec![3.; n],
            extwc: vec![0.1; n],
            ha: vec![-0.5; n],
            hroot: vec![-2.; n],
            rootact: vec![0.9; n],
            ietflag: 1,
            igwetflag: 1,
            iseepflag: 1,
            steady: false,
            reset_waves: false,
            dt: 1.,
            feps1: 1e-6,
            feps2: 1e-6,
        };
        let state = initial_uzf_state(&c, &h);
        let active = vec![1.; n];
        for _ in 0..6 {
            let now = Instant::now();
            let out = evaluate_uzf(&c, &f, &state, &h, &active).unwrap();
            black_box(&out);
            samples.push(now.elapsed());
        }
    } else {
        assert_eq!(package, "lak");
        let (c, f) = lake(n);
        let ib = vec![1; n];
        for _ in 0..6 {
            let now = Instant::now();
            let out = evaluate_lak(&c, &f, &[6.], &h, &ib).unwrap();
            black_box(&out);
            samples.push(now.elapsed());
        }
    }
    let cold = samples.remove(0);
    samples.sort();
    println!(
        "{package},{n},{:.9},{:.9}",
        cold.as_secs_f64(),
        samples[2].as_secs_f64()
    );
}

fn lake(n: usize) -> (LakConfig, LakForcing) {
    let c = LakConfig {
        nlakes: 1,
        noutlets: 0,
        conn_lake: vec![0; n],
        conn_cell: (0..n).collect(),
        conn_offsets: vec![0, n],
        ictype: vec![1; n],
        telev: vec![4.; n],
        belev: vec![4.; n],
        warea0: vec![100.; n],
        sarea0: vec![100.; n],
        satcond: vec![5.; n],
        icelltype: vec![0; n],
        lakebot: vec![4.],
        laketop: vec![10.],
        sareamax: vec![100. * n as f64],
        tab_offsets: vec![0, 0],
        tabstage: vec![],
        tabvolume: vec![],
        tabsarea: vec![],
        tabwarea: vec![],
        lakein: vec![],
        lakeout: vec![],
        iouttype: vec![],
        convlength: 1.,
        convtime: 1.,
        outdmax: 0.,
        igwhcopt: 0,
        inewton: 1,
        maxlakit: 100,
        dmaxchg: 1e-5,
        delh: 9.99e-6,
        layer_stride: n,
        ncells: n,
    };
    let f = LakForcing {
        iboundpak: vec![1],
        stage_spec: vec![6.],
        rainfall: vec![0.01],
        evaporation: vec![0.002],
        runoff: vec![0.],
        inflow: vec![0.],
        withdrawal: vec![0.],
        outrate: vec![],
        outinvert: vec![],
        outwidth: vec![],
        outrough: vec![],
        outslope: vec![],
        gwfiss: 0,
        dt: 1.,
    };
    (c, f)
}

#[test]
fn connected_stage_action() {
    let (mut c, mut f) = lake(4);
    c.nlakes = 2;
    c.conn_lake = vec![0, 0, 1, 1];
    c.conn_offsets = vec![0, 2, 4];
    c.lakebot = vec![4.; 2];
    c.laketop = vec![10.; 2];
    c.sareamax = vec![200.; 2];
    c.tab_offsets = vec![0; 3];
    c.noutlets = 1;
    c.lakein = vec![1];
    c.lakeout = vec![0];
    c.iouttype = vec![2];
    f.iboundpak = vec![1; 2];
    f.stage_spec = vec![6.; 2];
    f.rainfall = vec![0.01; 2];
    f.evaporation = vec![0.002; 2];
    f.runoff = vec![0.; 2];
    f.inflow = vec![0.; 2];
    f.withdrawal = vec![0.; 2];
    f.outrate = vec![0.];
    f.outinvert = vec![5.];
    f.outwidth = vec![1.];
    f.outrough = vec![0.03];
    f.outslope = vec![0.01];
    let heads = [5., 5.1, 5.25, 5.4];
    let x = [0.1, 0.2, -0.4, 0.8];
    let seed = [0.8, -0.4, 0.2, 0.3];
    let slots = [0, 1, 2, 3];
    let base = evaluate_lak(&c, &f, &[6.; 2], &heads, &[1; 4]).unwrap();
    let mut action = [0.; 4];
    let mut transpose = [0.; 4];
    base.stage_action.apply(&slots, &x, &mut action, false);
    base.stage_action.apply(&slots, &seed, &mut transpose, true);
    let mut plus = heads;
    let mut minus = heads;
    let mut dot = 0.;
    for i in 0..4 {
        dot += action[i] * seed[i] - transpose[i] * x[i];
        plus[i] += 1e-4 * x[i];
        minus[i] -= 1e-4 * x[i];
    }
    assert!(dot.abs() < 1e-12);
    let p = evaluate_lak(&c, &f, &[6.; 2], &plus, &[1; 4]).unwrap();
    let m = evaluate_lak(&c, &f, &[6.; 2], &minus, &[1; 4]).unwrap();
    for i in 0..4 {
        let fd = (p.conn_flow[i] - m.conn_flow[i]) / 2e-4;
        assert!((action[i] + base.tangent_diag[i] * x[i] - fd).abs() < 1e-7);
    }
}
