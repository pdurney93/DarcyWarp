"""Reproduce an acyclic SFR mover case on a requested backend with stock controls."""

from pathlib import Path
import argparse
import json
import resource
import time
import subprocess

import flopy
import numpy as np

from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup


def create(path):
    mf = flopy.mf6
    sim = mf.MFSimulation(sim_name="rights", sim_ws=path)
    mf.ModflowTdis(
        sim, nper=2, perioddata=[(1.0, 1, 1.0), (2.0, 2, 1.0)], time_units="DAYS"
    )
    mf.ModflowIms(
        sim,
        outer_dvclose=1.0e-10,
        outer_maximum=300,
        inner_maximum=200,
        inner_dvclose=1.0e-12,
        rcloserecord=[1.0e-10, "strict"],
        linear_acceleration="bicgstab",
    )
    model = mf.ModflowGwf(sim, modelname="rights", newtonoptions=True)
    mf.ModflowGwfdis(
        model, nrow=1, ncol=7, nlay=1, top=12.0, botm=0.0, delr=10.0, delc=10.0
    )
    mf.ModflowGwfic(model, strt=8.0)
    mf.ModflowGwfnpf(model, k=1.0, icelltype=1)
    mf.ModflowGwfsto(
        model,
        ss=1.0e-5,
        sy=0.1,
        iconvert=1,
        steady_state={0: True},
        transient={1: True},
    )
    mf.ModflowGwfghb(
        model, stress_period_data={0: [((0, 0, i), 8.0, 2.0) for i in range(7)]}
    )
    data = [
        (i, (0, 0, i), 10.0, 2.0, 0.002, 9.0, 0.2, 1.0e-4, 0.03, 0, 1.0, 0)
        for i in range(7)
    ]
    mf.ModflowGwfsfr(
        model,
        pname="stream",
        mover=True,
        nreaches=7,
        packagedata=data,
        connectiondata=[(i,) for i in range(7)],
        time_conversion=86400.0,
        maximum_depth_change=1.0e-11,
        maximum_iterations=200,
        perioddata={0: [(0, "INFLOW", 10.0)], 1: [(0, "INFLOW", 8.0)]},
        budget_filerecord="stream.bud",
    )
    rules = [
        (2, "FACTOR", 0.25),
        (1, "FACTOR", 0.25),
        (3, "THRESHOLD", 6.0),
        (5, "EXCESS", 3.0),
        (4, "THRESHOLD", 1.0),
        (6, "UPTO", 5.0),
    ]
    mf.ModflowGwfmvr(
        model,
        maxmvr=6,
        maxpackages=1,
        packages=[("stream",)],
        perioddata={0: [("stream", 0, "stream", j, rule, v) for j, rule, v in rules]},
        budget_filerecord="rights.bud",
    )
    mf.ModflowGwfoc(
        model,
        head_filerecord="rights.hds",
        budget_filerecord="rights.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    sim.write_simulation(silent=True)


def qualify(path, device, backend):
    setup = path / "rights.dw"
    stock = path / "stock"
    budget = flopy.utils.CellBudgetFile(stock / "rights.bud", precision="double")
    expected = np.stack([-v["q"] for v in budget.get_data(text="MOVER-FLOW")])
    heads = flopy.utils.HeadFile(stock / "rights.hds").get_alldata()
    dest = path / f"{device}-{backend}"
    start = time.perf_counter()
    result = run_mf6_model(
        setup,
        dest,
        device=device,
        backend=backend,
        precision="float64",
        threads=4 if backend == "rust" else None,
        overwrite=True,
        detailed_diagnostics=True,
        verbose=False,
    )
    prepared = time.perf_counter() - start
    actual = np.array([s["mvr_rates"] for s in result["steps"]])
    trial = flopy.utils.HeadFile(result["head_file"]).get_alldata()
    print(
        device,
        result["backend"],
        "max head",
        np.max(abs(trial - heads)),
        "max transfer",
        np.max(abs(actual - expected)),
        "rates",
        actual,
    )
    np.testing.assert_allclose(trial, heads, atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(actual, expected, atol=1.0e-8, rtol=0.0)
    steps = result["steps"]
    for step in steps:
        np.testing.assert_allclose(
            step["final_metrics"]["internal_mvr_rate"],
            sum(step["mvr_rates"]),
            atol=1e-12,
            rtol=0.0,
        )
    summary = dict(
        device=device,
        backend=result["backend"],
        prepared_seconds=prepared,
        numerical_seconds=sum(s["numerical_solution_seconds"] for s in steps),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        max_abs_global=max(
            abs(s["physical_acceptance"]["signed_imbalance"]) for s in steps
        ),
        max_local_relative=max(
            s["physical_acceptance"]["relative_cell_imbalance"] for s in steps
        ),
        outer=sum(s["outer_iterations"] for s in steps),
        krylov=sum(s["krylov_iterations"] for s in steps),
        max_head=float(np.max(abs(trial - heads))),
        rms_head=float(np.sqrt(np.mean((trial - heads) ** 2))),
        max_mover=float(np.max(abs(actual - expected))),
        rates=actual.tolist(),
        stock=expected.tolist(),
    )
    (dest / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("device")
    parser.add_argument("--backend", choices=["warp", "rust"])
    args = parser.parse_args()
    stock = args.path / "stock"
    if not (stock / "rights.hds").is_file():
        create(stock)
        subprocess.run(["mf6"], cwd=stock, check=True)
    if not (args.path / "rights.dw").is_file():
        prepare_mf6_setup(model_directory=stock, setup_file=args.path / "rights.dw")
    qualify(args.path, args.device, args.backend)
