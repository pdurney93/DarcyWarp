// SPDX-License-Identifier: AGPL-3.0-only
//! Scalar ports of MODFLOW 6.6.2 SmoothingFunctions.f90 returning (value, dydx).

pub(crate) const DPREC: f64 = 2.220446049250313e-16;

pub(crate) fn sscurve(x: f64, range: f64) -> (f64, f64) {
    let s = range.max(DPREC);
    let xs = (x / s).max(0.0);
    if xs <= 0.0 {
        return (0.0, 0.0);
    }
    if xs < 1.0 {
        return (
            -2.0 * xs.powi(3) + 3.0 * xs.powi(2),
            -6.0 * xs.powi(2) + 6.0 * xs,
        );
    }
    (1.0, 0.0)
}

pub(crate) fn scubic_linear(x: f64, range: f64) -> (f64, f64) {
    let s = range.max(DPREC);
    let xs = (x / s).max(0.0);
    if xs <= 0.0 {
        return (0.0, 0.0);
    }
    if xs < 1.0 {
        return (-xs.powi(3) + 2.0 * xs.powi(2), -3.0 * xs.powi(2) + 4.0 * xs);
    }
    (1.0, 0.0)
}

pub(crate) fn scubic(x: f64, range: f64) -> (f64, f64) {
    let s = range.max(DPREC);
    let xx = x.max(DPREC);
    let y = xx * xx * (-(2.0 * xx) / s.powi(3) + 3.0 / s.powi(2));
    let d = (-6.0 / s.powi(3)) * xx * xx - (-6.0 / s.powi(2)) * xx;
    if xx <= 0.0 {
        return (0.0, 0.0);
    }
    if xx - s > -DPREC {
        return (1.0, 0.0);
    }
    (y, d)
}

pub(crate) fn slinear(x: f64, range: f64) -> (f64, f64) {
    let s = range.max(DPREC);
    let xx = x.max(DPREC);
    let y = 1.0 - (s - xx) / s;
    let d = 1.0 / s;
    if y > 1.0 {
        return (1.0, 0.0);
    }
    (y, d)
}

pub(crate) fn quadratic_saturation(top: f64, bot: f64, x: f64) -> f64 {
    let eps = 1.0e-6;
    let b = top - bot;
    if b <= 0.0 {
        return if x < bot { 0.0 } else { 1.0 };
    }
    let br = if x < bot {
        0.0
    } else if x > top {
        1.0
    } else {
        (x - bot) / b
    };
    let av = 1.0 / (1.0 - eps);
    let bri = 1.0 - br;
    if br < eps {
        av * 0.5 * (br * br) / eps
    } else if br < 1.0 - eps {
        av * br + 0.5 * (1.0 - av)
    } else if br < 1.0 {
        1.0 - (av * 0.5 * (bri * bri)) / eps
    } else {
        1.0
    }
}
