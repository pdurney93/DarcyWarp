# SPDX-License-Identifier: AGPL-3.0-or-later
"""MODFLOW 6.6.2 SmoothingFunctions.f90 scalar functions returning (value, dydx)."""

DPREC = 2.220446049250313e-16


def sscurve(x, range_):
    s = max(range_, DPREC)
    xs = max(x / s, 0.0)
    if xs <= 0.0:
        return 0.0, 0.0
    if xs < 1.0:
        return -2.0 * xs**3 + 3.0 * xs**2, -6.0 * xs**2 + 6.0 * xs
    return 1.0, 0.0


def scubic_linear(x, range_):
    s = max(range_, DPREC)
    xs = max(x / s, 0.0)
    if xs <= 0.0:
        return 0.0, 0.0
    if xs < 1.0:
        return -xs**3 + 2.0 * xs**2, -3.0 * xs**2 + 4.0 * xs
    return 1.0, 0.0


def scubic(x, range_):
    s = max(range_, DPREC)
    xx = max(x, DPREC)
    y = xx**2 * (-(2.0 * xx) / (s**3) + 3.0 / (s**2))
    d = (-6.0 / (s**3)) * xx**2 - (-6.0 / (s**2)) * xx
    if xx <= 0.0:
        return 0.0, 0.0
    if (xx - s) > -DPREC:
        return 1.0, 0.0
    return y, d


def slinear(x, range_):
    s = max(range_, DPREC)
    xx = max(x, DPREC)
    y = 1.0 - (s - xx) / s
    d = 1.0 / s
    if y > 1.0:
        return 1.0, 0.0
    return y, d


def quadratic_saturation(top, bot, x, eps=1.0e-6):
    """Return sQuadraticSaturation value."""
    b = top - bot
    if b <= 0.0:
        return 0.0 if x < bot else 1.0
    br = 0.0 if x < bot else (1.0 if x > top else (x - bot) / b)
    av = 1.0 / (1.0 - eps)
    bri = 1.0 - br
    if br < eps:
        return av * 0.5 * (br * br) / eps
    if br < 1.0 - eps:
        return av * br + 0.5 * (1.0 - av)
    if br < 1.0:
        return 1.0 - (av * 0.5 * (bri * bri)) / eps
    return 1.0
