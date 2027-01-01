"""Replay one Sagehen UZF column and sweep its head with fixed MF6 neighbors."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import flopy
import numpy as np
from scipy.optimize import brentq

from DARCY_WARP_PACKAGE.mf6_setup import PreparedSetup
from DARCY_WARP_PACKAGE.physics.mf6_smoothing import quadratic_saturation
from DARCY_WARP_PACKAGE.physics.uzf6 import evaluate_uzf, initial_uzf6_state


def take(obj, i):
    return replace(
        obj,
        **{k: v[i : i + 1] for k, v in vars(obj).items() if isinstance(v, np.ndarray)},
    )


def sweep(setup, stock, run, period=180, row=30, column=17):
    x = PreparedSetup(path=setup)
    m = x.model
    hf = flopy.utils.HeadFile(stock / "stock.hds")
    key = (0, period - 1)
    heads = hf.get_data(kstpkper=key)
    dw = flopy.utils.HeadFile(run / "darcywarp.hds").get_data(kstpkper=key)
    cell = (0, row - 1, column - 1)
    neighbor = [
        (0, row - 2, column - 1),
        (0, row, column - 1),
        (0, row - 1, column - 2),
        (0, row - 1, column),
    ]
    idx = np.ravel_multi_index(cell, m.shape)
    (i,) = np.flatnonzero(x.surface["uzf"][0].cell == idx)
    static = replace(take(x.surface["uzf"][0], i), cell=np.array([0]))
    state = initial_uzf6_state(static, [m.initial[cell]])
    old = m.initial[cell]
    with x.for_run(routing_backend="device") as reader:
        for k in range(period):
            data, _ = reader.read(kper=k, kstp=0)
            f = take(data["uzf_packages"][0].forcing, i)
            if k + 1 == period:
                break
            old = hf.get_data(kstpkper=(0, k))[cell]
            state = evaluate_uzf(
                static, f, state, np.array([old]), tangent_eps=0.0
            ).next_state

    # Specific to this square single-layer cell in the Newton AMT-HMK case.
    top, bot = m.interfaces[:, row - 1, column - 1]
    t = top - bot
    so = quadratic_saturation(top, bot, old)
    area = static.area[0]
    ((_, cond, level),) = [
        record for record in data["drn_entries"] if record[0] == cell
    ]
    depth = 0.25
    assert level == top - depth and m.amt_hmk and f.dt == 1.0 and area == 8100.0

    def residual(h):
        u = evaluate_uzf(static, f, state, np.array([h]), tangent_eps=0.0)
        s = quadratic_saturation(top, bot, h)
        storage = (
            area
            * t
            * (
                m.sy[cell] * (s - so)
                + m.ss[cell]
                * (s * (h - bot - t * s / 2) - so * (old - bot - t * so / 2))
            )
        )
        flux = 0.0
        for b in neighbor:
            z, w = m.interfaces[:, b[1], b[2]]
            sat = s if h >= heads[b] else quadratic_saturation(z, w, heads[b])
            flux += sat * (t + z - w) / (1 / m.kx[cell] + 1 / m.kx[b]) * (h - heads[b])
        fraction = np.clip((h - level) / depth, 0.0, 1.0)
        drain = cond * max(h - level, 0.0) * fraction**2 * (2.0 - fraction)
        return float(u.outflow_gw[0] + storage + flux + drain)

    roots = []
    prev = old
    last = residual(old)
    for h in np.linspace(old, top, 501)[1:]:
        v = residual(h)
        if last * v < 0:
            r = brentq(residual, prev, h, xtol=1.0e-12)
            roots.append({"head": r, "residual": residual(r)})
        prev, last = h, v
    return {
        "period": period,
        "row": row,
        "column": column,
        "previous": old,
        "stock": heads[cell],
        "stock_residual": residual(heads[cell]),
        "dw": dw[cell],
        "dw_residual_with_stock_neighbors": residual(dw[cell]),
        "roots": roots,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("setup", "stock", "run"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps(sweep(args.setup, args.stock, args.run), indent=2))
