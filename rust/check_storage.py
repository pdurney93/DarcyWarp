# SPDX-License-Identifier: AGPL-3.0-or-later
"""Independent MF6 head, intercell flow, and storage checks for bench_storage."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import flopy
import numpy as np

from rust.bench_mf6 import SETTINGS
from rust.bench_storage import DX, SS, SY, conductivity


def compare(d, heads, closure):
    with TemporaryDirectory() as tmp:
        return _run(d, heads, closure, Path(tmp))


def _run(d, heads, closure, path):
    n = len(d["initial"])
    schedule = d["schedule"]
    transient = schedule[0][0] is not None
    convertible = int(d["convertible"])
    mf = flopy.mf6
    sim = mf.MFSimulation(sim_name="flow", sim_ws=path, exe_name="mf6")
    sim.simulation_data.float_characters = 25
    sim.simulation_data.float_precision = 16
    sim.simulation_data.set_sci_note_upper_thres(0.0)
    mf.ModflowTdis(
        sim,
        nper=len(schedule),
        time_units="DAYS",
        perioddata=[(dt or 1.0, 1, 1.0) for dt, _ in schedule],
    )
    model = mf.ModflowGwf(sim, modelname="flow", save_flows=True)
    mf.ModflowIms(sim, print_option="SUMMARY", **SETTINGS[closure + "-extended"])
    mf.ModflowGwfdis(
        model,
        nlay=1,
        nrow=n,
        ncol=n,
        delr=DX,
        delc=DX,
        top=d["top"],
        botm=d["bottom"][None],
    )
    mf.ModflowGwfic(model, strt=d["initial"][None])
    mf.ModflowGwfnpf(model, icelltype=convertible, k=d["k"][None])
    if transient:
        mf.ModflowGwfsto(
            model,
            iconvert=convertible,
            ss=SS,
            sy=SY if convertible else 0.0,
            transient={0: True},
        )
    mf.ModflowGwfchd(
        model,
        stress_period_data=[
            ((0, i, j), d["initial"][i, j]) for i, j in zip(*np.where(d["fixed"]))
        ],
    )
    mf.ModflowGwfrcha(model, recharge={i: q for i, (_, q) in enumerate(schedule)})
    mf.ModflowGwfoc(
        model,
        head_filerecord="flow.hds",
        budget_filerecord="flow.cbb",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    sim.write_simulation(silent=True)
    start = perf_counter()
    ok, log = sim.run_simulation(silent=True, report=True)
    elapsed = perf_counter() - start
    if not ok or any("failed to converge" in line.lower() for line in log):
        raise ArithmeticError(log[-15:])
    grid = flopy.mf6.utils.MfGrdFile(path / "flow.dis.grb")
    src = np.repeat(np.arange(n * n), np.diff(grid.ia))
    dst = grid.ja
    free = d["fixed"] == 0
    keep = (src < dst) & (free.ravel()[src] | free.ravel()[dst])
    a, b = src[keep], dst[keep]
    if len(a) != 2 * (n - 1) ** 2 or set(np.unique(b - a)) != {1, n}:
        raise ArithmeticError("Unexpected MF6 grid connectivity")
    records = []
    previous = d["initial"]
    with (
        flopy.utils.HeadFile(path / "flow.hds") as f,
        flopy.utils.CellBudgetFile(path / "flow.cbb", precision="double") as cbb,
    ):
        if f.get_kstpkper() != [(0, i) for i in range(len(schedule))]:
            raise ArithmeticError("Missing MF6 time steps")
        for i, head in enumerate(heads):
            ref = f.get_data(kstpkper=(0, i))[0]
            if not (
                np.isfinite(ref).all()
                and np.array_equal(ref[~free], d["initial"][~free])
            ):
                raise ArithmeticError("Invalid MF6 heads")
            flow = -cbb.get_data(text="FLOW-JA-FACE", kstpkper=(0, i))[0].ravel()[keep]
            t = conductivity(d, head).ravel()
            q = 2 * t[a] * t[b] / (t[a] + t[b]) * (head.ravel()[a] - head.ravel()[b])
            dh = float(abs(head - ref).max())
            dq = float(np.linalg.norm(q - flow) / np.linalg.norm(flow))
            row = {"max_head_m": dh, "relative_flow_l2": dq}
            if transient:
                # STO-SS and STO-SY are positive into the groundwater equation.
                terms = ["STO-SS", "STO-SY"] if convertible else ["STO-SS"]
                sta = -sum(
                    cbb.get_data(text=key, kstpkper=(0, i))[0][0] for key in terms
                )
                coeff = (
                    SY + SS * ((previous + head) * 0.5 - d["bottom"])
                    if convertible
                    else SS * 100.0
                )
                sto = (head - previous) * coeff * DX**2 / schedule[i][0]
                ds = float(
                    np.linalg.norm((sto - sta)[free]) / np.linalg.norm(sta[free])
                )
                row["relative_storage_l2"] = ds
            if closure == "strict" and not (
                dh < 5e-4 and dq < 1e-4 and row.get("relative_storage_l2", 0.0) < 1e-4
            ):
                raise ArithmeticError(f"Strict MF6 step {i + 1} check failed: {row}")
            previous = head
            records.append(row)
    return {"engine_s": elapsed, "faces_per_step": len(a), "steps": records}
