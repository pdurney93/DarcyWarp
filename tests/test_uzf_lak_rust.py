# SPDX-License-Identifier: AGPL-3.0-or-later
"""MF6 UZF6 and LAK6 physics, native Rust parity and run_mf6_model integration tests."""

import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from DARCY_WARP_PACKAGE.physics.lak6 import evaluate_lak, initial_lak6_state
from DARCY_WARP_PACKAGE.physics.mf6_smoothing import (
    quadratic_saturation,
    scubic,
    scubic_linear,
    slinear,
    sscurve,
)
from DARCY_WARP_PACKAGE.physics.uzf6 import Uzf6Package, evaluate_uzf, initial_uzf6_state


@pytest.fixture
def native_module():
    return pytest.importorskip("darcywarp_rust")


@pytest.fixture
def mf6_binary():
    exe = shutil.which("mf6")
    if exe is None and Path("/bin/modflow/mf6").is_file():
        exe = "/bin/modflow/mf6"
    if exe is None:
        pytest.skip("MODFLOW 6 executable unavailable")
    from DARCY_WARP_PACKAGE.validation.npf662_mf6 import pinned_native_executable

    try:
        binary, _, _, _ = pinned_native_executable(executable=exe)
    except (ValueError, FileNotFoundError, subprocess.SubprocessError) as exc:
        pytest.skip(f"Pinned MODFLOW 6.6.2 executable unavailable: {exc}")
    return Path(binary)


def _build_uzf_lak_ts6_ws(path, use_ts=True):
    """Build UZF chains plus two multi-connection LAKs with optional TS6 forcing."""
    import flopy.mf6 as mf6

    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    nlay, nrow, ncol = 2, 2, 4
    top = np.full((nrow, ncol), 12.0)
    top[0, 2] = 9.6
    top[0, 3] = 9.5
    top[1, 3] = 9.4
    botm = [6.0, 0.0]
    sim = mf6.MFSimulation(sim_name="mfsim", sim_ws=path, version="mf6")
    mf6.ModflowTdis(
        sim, nper=2, time_units="DAYS",
        perioddata=[(6.0, 3, 1.2), (8.0, 4, 1.3)], filename="mfsim.tdis",
    )
    mf6.ModflowIms(sim, pname="ims", filename="ims.ims", complexity="MODERATE")
    gwf = mf6.ModflowGwf(sim, modelname="g", newtonoptions=True)
    mf6.ModflowGwfdis(
        gwf, nlay=nlay, nrow=nrow, ncol=ncol, delr=15.0, delc=15.0,
        top=top, botm=botm, filename="g.dis",
    )
    strt = np.array([11.0, 5.0])[:, None, None] * np.ones((nlay, nrow, ncol))
    mf6.ModflowGwfic(gwf, strt=strt, filename="g.ic")
    mf6.ModflowGwfnpf(gwf, icelltype=0, k=1.0, k33=0.5, filename="g.npf")
    mf6.ModflowGwfsto(
        gwf, iconvert=0, ss=1e-4, sy=0.15,
        steady_state={0: True, 1: False}, transient={0: False, 1: True}, filename="g.sto",
    )
    mf6.ModflowGwfghb(
        gwf,
        stress_period_data={
            0: [((1, r, 0), 5.5, 3.0) for r in range(nrow)],
            1: [((1, r, 0), 5.8, 3.0) for r in range(nrow)],
        },
        filename="g.ghb",
    )

    pd_u = [
        (0, (0, 0, 0), 1, 1, 0.4, 0.8, 0.08, 0.35, 0.25, 5.0),
        (1, (1, 0, 0), 0, -1, 0.4, 0.5, 0.07, 0.33, 0.22, 6.0),
        (2, (0, 0, 1), 1, -1, 0.4, 0.8, 0.08, 0.35, 0.25, 5.0),
    ]
    if use_ts:
        uzf_per = {
            kp: [(i, "finf_ts", "pet_ts", 3.0, 0.1, -0.5, -2.0, 0.9) for i in range(3)]
            for kp in (0, 1)
        }
    else:
        uzf_per = {
            kp: [(i, 0.01, 0.003, 3.0, 0.1, -0.5, -2.0, 0.9) for i in range(3)]
            for kp in (0, 1)
        }
    uzf = mf6.ModflowGwfuzf(
        gwf, nuzfcells=3, packagedata=pd_u, perioddata=uzf_per,
        ntrailwaves=6, nwavesets=30, simulate_et=True, unsat_etwc=True,
        linear_gwet=True, save_flows=True, budget_filerecord="u.cbc",
        pname="uzf", filename="g.uzf",
    )
    if use_ts:
        uzf.ts.initialize(
            time_series_namerecord="finf_ts", interpolation_methodrecord="LINEAR",
            timeseries=[(0.0, 0.004), (4.0, 0.018), (12.0, 0.008), (20.0, 0.012), (30.0, 0.005)],
        )
        uzf.ts.append_package(
            time_series_namerecord="pet_ts", interpolation_methodrecord="STEPWISE",
            timeseries=[(0.0, 0.002), (5.0, 0.005), (14.0, 0.003), (30.0, 0.004)],
        )

    pd_l = [(0, 11.2, 2), (1, 10.8, 1)]
    cd_l = [
        (0, 0, (0, 0, 2), "VERTICAL", 0.2, 0.0, 0.0, 0.0, 0.0),
        (0, 1, (0, 0, 3), "VERTICAL", 0.15, 0.0, 0.0, 0.0, 0.0),
        (1, 0, (0, 1, 3), "VERTICAL", 0.18, 0.0, 0.0, 0.0, 0.0),
    ]
    od_l = [(0, 0, -1, "MANNING", 10.8, 1.5, 0.03, 0.02)]
    if use_ts:
        lak_per = {
            0: [(0, "RAINFALL", "rain_ts"), (1, "INFLOW", 0.15)],
            1: [(0, "INFLOW", "qin_ts"), (0, "RATE", 0.25), (1, "RAINFALL", 0.002)],
        }
    else:
        lak_per = {
            0: [(0, "RAINFALL", 0.003), (1, "INFLOW", 0.15)],
            1: [(0, "INFLOW", 0.15), (0, "RATE", 0.25), (1, "RAINFALL", 0.002)],
        }
    lak = mf6.ModflowGwflak(
        gwf, nlakes=2, noutlets=1, ntables=0,
        packagedata=pd_l, connectiondata=cd_l, outlets=od_l,
        perioddata=lak_per, surfdep=0.2, save_flows=True,
        budget_filerecord="l.cbc", stage_filerecord="l.stage",
        filename="g.lak", pname="lak",
    )
    if use_ts:
        lak.ts.initialize(
            time_series_namerecord="rain_ts", interpolation_methodrecord="LINEAR",
            timeseries=[(0.0, 0.001), (5.0, 0.006), (14.0, 0.002), (25.0, 0.004)],
        )
        lak.ts.append_package(
            time_series_namerecord="qin_ts", interpolation_methodrecord="LINEAR",
            timeseries=[(0.0, 0.05), (7.0, 0.35), (15.0, 0.03), (25.0, 0.12)],
        )
    mf6.ModflowGwfoc(
        gwf, head_filerecord="g.hds", budget_filerecord="g.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")], filename="g.oc",
    )
    sim.write_simulation(silent=True)
    return path


def _build_uzf_lak_sfr_ws(path):
    """Build combined UZF chain, LAK with MANNING outlet and stored SFR chain."""
    import flopy.mf6 as mf6

    ws = Path(path)
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    nlay, nrow, ncol = 2, 3, 5
    top = np.full((nrow, ncol), 14.0)
    top[2, 4] = 12.0
    botm = [8.0, 2.0]
    sim = mf6.MFSimulation(sim_name="mfsim", sim_ws=ws, version="mf6")
    mf6.ModflowTdis(
        sim, nper=2, time_units="DAYS",
        perioddata=[(10.0, 4, 1.2), (12.0, 4, 1.2)], filename="mfsim.tdis",
    )
    mf6.ModflowIms(sim, pname="ims", filename="ims.ims", complexity="MODERATE")
    gwf = mf6.ModflowGwf(sim, modelname="g", newtonoptions=True)
    mf6.ModflowGwfdis(
        gwf, nlay=nlay, nrow=nrow, ncol=ncol, delr=20.0, delc=20.0,
        top=top, botm=botm, filename="g.dis",
    )
    strt = np.array([13.0, 7.0])[:, None, None] * np.ones((nlay, nrow, ncol))
    mf6.ModflowGwfic(gwf, strt=strt, filename="g.ic")
    mf6.ModflowGwfnpf(gwf, icelltype=1, k=1.0, filename="g.npf")
    mf6.ModflowGwfsto(gwf, iconvert=1, ss=1e-4, sy=0.15, filename="g.sto")
    mf6.ModflowGwfghb(
        gwf, stress_period_data={0: [((l, 2, 4), 13.0 - 3.0 * l, 5.0) for l in range(nlay)]},
        filename="g.ghb",
    )

    pd_u = [
        (0, (0, 0, 0), 1, 2, 0.4, 0.8, 0.08, 0.35, 0.25, 5.0),
        (1, (0, 0, 1), 1, -1, 0.4, 0.8, 0.08, 0.35, 0.25, 5.0),
        (2, (1, 0, 0), 0, -1, 0.4, 0.5, 0.07, 0.33, 0.22, 6.0),
    ]
    per_u = {
        0: [(i, 0.02, 0.006, 4.0, 0.12, -0.5, -2.0, 0.8) for i in range(3)],
        1: [(i, 0.005, 0.008, 4.0, 0.12, -0.5, -2.0, 0.8) for i in range(3)],
    }
    mf6.ModflowGwfuzf(
        gwf, nuzfcells=3, packagedata=pd_u, perioddata=per_u,
        ntrailwaves=7, nwavesets=40, simulate_et=True, unsat_etwc=True,
        linear_gwet=True, save_flows=True, budget_filerecord="u.cbc",
        pname="uzf", filename="g.uzf",
    )
    pd_l = [(0, 13.5, 1)]
    cd_l = [(0, 0, (0, 2, 4), "VERTICAL", 0.15, 0.0, 0.0, 0.0, 0.0)]
    od_l = [(0, 0, -1, "MANNING", 13.0, 1.2, 0.03, 0.02)]
    mf6.ModflowGwflak(
        gwf, nlakes=1, noutlets=1, ntables=0,
        packagedata=pd_l, connectiondata=cd_l, outlets=od_l,
        surfdep=0.2, save_flows=True, budget_filerecord="l.cbc",
        stage_filerecord="l.stage", filename="g.lak", pname="lak",
    )
    width, manning, time_conv = 3.0, 0.03, 86400.0
    slope = 1e-3
    bed_top = [12.5, 12.48]
    upstream = 1000.0
    data = [
        (0, (0, 1, 0), 20.0, width, slope, bed_top[0], 0.5, 0.0005, manning, 1, 1.0, 0),
        (1, (0, 1, 1), 20.0, width, slope, bed_top[1], 0.5, 0.0005, manning, 1, 1.0, 0),
    ]
    forcing = {0: [(0, "INFLOW", upstream)], 1: [(0, "INFLOW", upstream * 1.1)]}
    stages = [(0, bed_top[0] + 0.5), (1, bed_top[1] + 0.5)]
    mf6.ModflowGwfsfr(
        gwf, pname="sfr", nreaches=2, packagedata=data,
        connectiondata=[(0, -1), (1, 0)], perioddata=forcing,
        time_conversion=time_conv, storage=True, initialstages=stages,
        maximum_depth_change=1e-9, maximum_iterations=150,
        stage_filerecord="s.stg", budget_filerecord="s.cbc", save_flows=True,
    )
    mf6.ModflowGwfoc(
        gwf, head_filerecord="g.hds", budget_filerecord="g.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")], filename="g.oc",
    )
    sim.write_simulation(silent=True)
    return ws


def _build_lak_table_ws(path):
    """Build LAK TAB6 table with WEIR and SPECIFIED outlets and two connections."""
    import flopy.mf6 as mf6

    ws = Path(path)
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    trows = [(7.0, 0.0, 90.0), (8.5, 60.0, 110.0), (10.0, 190.0, 130.0), (11.5, 360.0, 150.0)]
    lines = ["BEGIN dimensions", "  NCOL 3", f"  NROW {len(trows)}", "END dimensions", "", "BEGIN table"]
    lines.extend("  " + " ".join(f"{v:.8f}" for v in row) for row in trows)
    lines.extend(["END table", ""])
    (ws / "lake.t6").write_text("\n".join(lines))

    nlay, nrow, ncol = 2, 2, 4
    top = np.full((nrow, ncol), 12.0)
    top[0, 1] = 7.5
    top[0, 2] = 7.5
    botm = [4.0, -2.0]
    sim = mf6.MFSimulation(sim_name="mfsim", sim_ws=ws, version="mf6")
    mf6.ModflowTdis(
        sim, nper=2, time_units="DAYS",
        perioddata=[(8.0, 3, 1.2), (10.0, 3, 1.2)], filename="mfsim.tdis",
    )
    mf6.ModflowIms(sim, pname="ims", filename="ims.ims", complexity="MODERATE")
    gwf = mf6.ModflowGwf(sim, modelname="g", newtonoptions=True)
    mf6.ModflowGwfdis(
        gwf, nlay=nlay, nrow=nrow, ncol=ncol, delr=12.0, delc=12.0,
        top=top, botm=botm, filename="g.dis",
    )
    strt = np.array([9.0, 3.0])[:, None, None] * np.ones((nlay, nrow, ncol))
    mf6.ModflowGwfic(gwf, strt=strt, filename="g.ic")
    mf6.ModflowGwfnpf(gwf, icelltype=0, k=0.6, k33=0.4, filename="g.npf")
    mf6.ModflowGwfsto(gwf, iconvert=0, ss=1e-4, filename="g.sto")
    mf6.ModflowGwfghb(
        gwf, stress_period_data={0: [((1, 0, 3), 2.0, 2.0)], 1: [((1, 1, 3), 2.4, 2.0)]},
        filename="g.ghb",
    )
    pd = [(0, 9.8, 2)]
    cd = [
        (0, 0, (0, 0, 1), "VERTICAL", 0.2, 0.0, 0.0, 0.0, 0.0),
        (0, 1, (0, 0, 2), "VERTICAL", 0.12, 0.0, 0.0, 0.0, 0.0),
    ]
    od = [(0, 0, -1, "WEIR", 10.4, 1.5, 0.0, 0.0), (1, 0, -1, "SPECIFIED", 0.0, 0.0, 0.0, 0.0)]
    per = {
        0: [(0, "RAINFALL", 0.004), (1, "RATE", 0.15)],
        1: [(0, "INFLOW", 0.6), (0, "EVAPORATION", 0.002), (1, "RATE", 0.25)],
    }
    mf6.ModflowGwflak(
        gwf, nlakes=1, noutlets=2, ntables=1,
        packagedata=pd, connectiondata=cd, tables=[(0, "lake.t6")],
        outlets=od, perioddata=per, surfdep=0.2, save_flows=True,
        budget_filerecord="l.cbc", stage_filerecord="l.stage",
        filename="g.lak", pname="lak",
    )
    mf6.ModflowGwfoc(
        gwf, head_filerecord="g.hds", budget_filerecord="g.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")], filename="g.oc",
    )
    sim.write_simulation(silent=True)
    return ws


@pytest.fixture(scope="session")
def uzf_lak_ts6_ws(tmp_path_factory):
    pytest.importorskip("flopy")
    return _build_uzf_lak_ts6_ws(tmp_path_factory.mktemp("uzf_lak_ts6"))


@pytest.fixture(scope="session")
def uzf_lak_sfr_ws(tmp_path_factory):
    pytest.importorskip("flopy")
    return _build_uzf_lak_sfr_ws(tmp_path_factory.mktemp("uzf_lak_sfr"))


def _build_uzf_only_ws(path):
    """Build standalone UZF6 chains with seepage and square-root GWET, without LAK."""
    import flopy.mf6 as mf6

    ws = Path(path)
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    nlay, nrow, ncol = 2, 2, 4
    top = np.full((nrow, ncol), 12.0)
    botm = [6.0, 0.0]
    sim = mf6.MFSimulation(sim_name="mfsim", sim_ws=ws, version="mf6")
    mf6.ModflowTdis(
        sim, nper=2, time_units="DAYS",
        perioddata=[(6.0, 3, 1.2), (8.0, 4, 1.3)], filename="mfsim.tdis",
    )
    mf6.ModflowIms(sim, pname="ims", filename="ims.ims", complexity="MODERATE")
    gwf = mf6.ModflowGwf(sim, modelname="g", newtonoptions=True)
    mf6.ModflowGwfdis(
        gwf, nlay=nlay, nrow=nrow, ncol=ncol, delr=15.0, delc=15.0,
        top=top, botm=botm, filename="g.dis",
    )
    strt = np.array([10.5, 4.5])[:, None, None] * np.ones((nlay, nrow, ncol))
    mf6.ModflowGwfic(gwf, strt=strt, filename="g.ic")
    mf6.ModflowGwfnpf(gwf, icelltype=0, k=1.0, k33=0.5, filename="g.npf")
    mf6.ModflowGwfsto(gwf, iconvert=0, ss=1e-4, sy=0.15, filename="g.sto")
    mf6.ModflowGwfghb(
        gwf,
        stress_period_data={
            0: [((1, r, 3), 5.0, 2.5) for r in range(nrow)],
            1: [((1, r, 3), 4.6, 2.5) for r in range(nrow)],
        },
        filename="g.ghb",
    )
    pd_u = [
        (0, (0, 0, 0), 1, 1, 0.4, 0.8, 0.08, 0.35, 0.25, 5.0),
        (1, (1, 0, 0), 0, -1, 0.4, 0.5, 0.07, 0.33, 0.22, 6.0),
        (2, (0, 1, 1), 1, -1, 0.4, 0.7, 0.08, 0.34, 0.24, 5.0),
        (3, (0, 0, 2), 1, -1, 0.3, 0.6, 0.07, 0.32, 0.23, 4.0),
    ]
    per_u = {
        0: [(0, 0.012, 0.004, 3.5, 0.1, -0.5, -2.0, 0.9),
            (1, 0.0, 0.004, 3.5, 0.1, -0.5, -2.0, 0.9),
            (2, 0.008, 0.003, 3.5, 0.1, -0.5, -2.0, 0.9),
            (3, 0.015, 0.005, 3.5, 0.1, -0.5, -2.0, 0.9)],
        1: [(0, 0.006, 0.003, 3.5, 0.1, -0.5, -2.0, 0.9),
            (1, 0.0, 0.003, 3.5, 0.1, -0.5, -2.0, 0.9),
            (2, 0.004, 0.004, 3.5, 0.1, -0.5, -2.0, 0.9),
            (3, 0.01, 0.003, 3.5, 0.1, -0.5, -2.0, 0.9)],
    }
    mf6.ModflowGwfuzf(
        gwf, nuzfcells=4, packagedata=pd_u, perioddata=per_u,
        ntrailwaves=6, nwavesets=30, simulate_et=True, unsat_etwc=True,
        simulate_gwseep=True, square_gwet=True, save_flows=True, budget_filerecord="u.cbc",
        pname="uzf", filename="g.uzf",
    )
    mf6.ModflowGwfoc(
        gwf, head_filerecord="g.hds", budget_filerecord="g.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")], filename="g.oc",
    )
    sim.write_simulation(silent=True)
    return ws


@pytest.fixture(scope="session")
def lak_table_ws(tmp_path_factory):
    pytest.importorskip("flopy")
    return _build_lak_table_ws(tmp_path_factory.mktemp("lak_table"))


@pytest.fixture(scope="session")
def uzf_only_ws(tmp_path_factory):
    pytest.importorskip("flopy")
    return _build_uzf_only_ws(tmp_path_factory.mktemp("uzf_only"))


@pytest.fixture(scope="session")
def surface_workspaces(uzf_lak_ts6_ws, uzf_lak_sfr_ws, lak_table_ws, uzf_only_ws):
    return {"ts6": uzf_lak_ts6_ws, "sfr": uzf_lak_sfr_ws, "tab": lak_table_ws, "uzf_only": uzf_only_ws}


def _step_time_window(model, kper, kstp):
    lengths = model.periods[kper][1]
    start = sum(float(np.sum(pl)) for _, pl in model.periods[:kper]) + float(np.sum(lengths[:kstp]))
    return start, start + float(lengths[kstp])


def _load_step_forcing(ws, kper=1, kstp=0):
    from DARCY_WARP_PACKAGE.mf6_import import (
        _schedules, _stress_period, import_simulation, load_mf6_workspace,
    )

    imp = import_simulation(load_mf6_workspace(directory=Path(ws)))
    sched = _schedules(model=imp)
    window = _step_time_window(imp, kper, kstp)
    forcing = _stress_period(model=imp, schedules=sched, kper=kper, time_window=window)
    return imp, forcing, window[1] - window[0]


def _build_native_solver(imp, forcing, threads=2):
    from DARCY_WARP_PACKAGE.solvers.rust_cpu import RustDarcySolver3D

    solver = RustDarcySolver3D(
        nx=imp.shape[2], ny=imp.shape[1], nz=imp.shape[0],
        dx=imp.dx, dy=imp.dy, threads=threads,
    )
    extra = {
        k: v for k, v in forcing.items()
        if k in ("wel_entries", "ghb_conductance", "ghb_head", "drn_entries", "riv_entries", "hfb_entries")
    }
    solver.build_from_layers(
        z_interfaces=imp.interfaces, kx_field=imp.kx, ky_field=imp.ky, kz_field=imp.kz,
        active=imp.active, bc_mask=forcing["bc_mask"], bc_values=forcing["bc_values"],
        initial_head=imp.initial, uzf_packages=forcing.get("uzf_packages", ()),
        lak_packages=forcing.get("lak_packages", ()), **extra,
    )
    return solver


def _states_identical(a, b):
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        for name in ("dp", "th", "fl", "sp", "nwav", "watabold", "wcold", "landtop", "petmax", "stage"):
            if hasattr(x, name) and not np.array_equal(getattr(x, name), getattr(y, name)):
                return False
    return True


def test_smoothing_values_and_derivatives():
    assert sscurve(0.5, 1.0) == pytest.approx((0.5, 1.5), abs=1e-14)
    assert sscurve(-0.1, 1.0) == (0.0, 0.0)
    assert sscurve(1.2, 1.0) == (1.0, 0.0)
    assert scubic_linear(0.5, 1.0) == pytest.approx((0.375, 1.25), abs=1e-14)
    assert scubic_linear(1.5, 1.0) == (1.0, 0.0)
    for x in (0.2, 0.6, 1.4, 1.8):
        value, deriv = scubic(x, 2.0)
        eps = 1e-6
        fd = (scubic(x + eps, 2.0)[0] - scubic(x - eps, 2.0)[0]) / (2.0 * eps)
        assert 0.0 <= value <= 1.0
        assert deriv == pytest.approx(fd, rel=1e-6, abs=1e-8)
    assert slinear(0.3, 1.0) == pytest.approx((0.3, 1.0), abs=1e-12)
    assert slinear(1.5, 1.0) == (1.0, 0.0)

    xs = np.linspace(3.0, 13.0, 401)
    s = np.array([quadratic_saturation(11.0, 5.0, x) for x in xs])
    assert np.all(np.diff(s) >= -1e-14)
    assert s.min() >= 0.0 and s.max() <= 1.0
    assert quadratic_saturation(11.0, 5.0, 5.0) == pytest.approx(0.0, abs=1e-14)
    assert quadratic_saturation(11.0, 5.0, 11.0) == pytest.approx(1.0, abs=1e-14)
    assert quadratic_saturation(11.0, 5.0, 8.0) == pytest.approx(0.5, abs=1e-14)


def test_uzf_physics_and_local_tangent(uzf_lak_ts6_ws):
    imp, forcing, _ = _load_step_forcing(uzf_lak_ts6_ws, kper=1, kstp=0)
    pkg = forcing["uzf_packages"][0]
    st = pkg.static
    state = initial_uzf6_state(st, imp.initial.ravel())
    free_flat = (imp.active.ravel() != 0) & (forcing["bc_mask"].ravel() == 0)
    act = free_flat[st.cell].astype(np.float64)
    assert int(st.below[0]) == 1 and int(st.below[2]) == -1

    h = imp.initial.ravel().copy() + 0.05
    res = evaluate_uzf(st, pkg.forcing, state, h, active=act, tangent_eps=1.0e-6)
    assert np.all(np.isfinite(res.outflow_gw))
    assert np.allclose(res.outflow_gw, (res.rhs - res.hcof * h[st.cell]) * act, rtol=0.0, atol=1.0e-12)
    for field in ("th", "dp", "fl", "sp"):
        assert getattr(res.next_state, field).shape == getattr(state, field).shape

    idx = 2
    c = int(st.cell[idx])
    eps = 1.0e-5
    hp = h.copy()
    hp[c] += eps
    hm = h.copy()
    hm[c] -= eps
    op = evaluate_uzf(st, pkg.forcing, state, hp, active=act, tangent_eps=0.0).outflow_gw[idx]
    om = evaluate_uzf(st, pkg.forcing, state, hm, active=act, tangent_eps=0.0).outflow_gw[idx]
    fd = (op - om) / (2.0 * eps)
    assert abs(fd) > 1.0e-8
    assert res.local_slope[idx] == pytest.approx(fd, rel=1.0e-3, abs=1.0e-8)


def test_lak_cross_tangent_matches_fd(uzf_lak_ts6_ws):
    imp, forcing, _ = _load_step_forcing(uzf_lak_ts6_ws, kper=1, kstp=0)
    pkg = forcing["lak_packages"][0]
    st = pkg.static
    state = initial_lak6_state(st)
    free_flat = (imp.active.ravel() != 0) & (forcing["bc_mask"].ravel() == 0)
    ibound = free_flat.astype(np.int64)
    h = imp.initial.ravel() + 0.03

    res = evaluate_lak(st, pkg.forcing, state, h, ibound=ibound, tangent_eps=1.0e-5, include_cross=True)
    free_cells = res.tangent_cells
    assert len(free_cells) == 3
    cell_lake = {int(st.conn_cell[j]): int(st.conn_lake[j]) for j in range(st.nconn)}
    off_diag = [t for t in res.cross_tangent if t[0] != t[1]]
    assert len(off_diag) >= 2
    for ra, cb, val in off_diag:
        assert cell_lake[int(ra)] == cell_lake[int(cb)]
        assert val != 0.0

    pos = {int(c): i for i, c in enumerate(free_cells)}
    mat = np.zeros((len(free_cells), len(free_cells)), dtype=np.float64)
    for i, _ in enumerate(free_cells):
        mat[i, i] = res.tangent_diag[i]
    for ra, cb, val in res.cross_tangent:
        mat[pos[int(ra)], pos[int(cb)]] += val

    def cell_out(hv):
        r = evaluate_lak(st, pkg.forcing, state, hv, ibound=ibound, tangent_eps=0.0)
        out = np.bincount(r.conn_cell, weights=r.outflow_gw, minlength=st.ncells)
        return out[free_cells]

    eps = 1.0e-4
    fd = np.zeros_like(mat)
    for k, c in enumerate(free_cells):
        hp = h.copy()
        hm = h.copy()
        hp[c] += eps
        hm[c] -= eps
        fd[:, k] = (cell_out(hp) - cell_out(hm)) / (2.0 * eps)
    rel_err = float(np.max(np.abs(mat - fd))) / float(np.max(np.abs(fd)))
    assert rel_err < 1.0e-4


@pytest.mark.parametrize("none_uzf_state", [False, True])
def test_reference_jacobian_matches_fd(native_module, uzf_lak_ts6_ws, none_uzf_state):
    from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference

    imp, forcing, _ = _load_step_forcing(uzf_lak_ts6_ws, kper=1, kstp=0)
    solver = _build_native_solver(imp, forcing)
    case = solver._case
    if none_uzf_state:
        case = replace(
            case,
            uzf_packages=tuple(Uzf6Package(p.static, p.forcing, None) for p in case.uzf_packages),
        )
    else:
        uz_st, lk_st = solver.uzf_lak_state()
        case = replace(
            case,
            uzf_packages=tuple(replace(p, state=uz_st[i]) for i, p in enumerate(case.uzf_packages)),
            lak_packages=tuple(replace(p, state=lk_st[i]) for i, p in enumerate(case.lak_packages)),
        )
    ref = NPF662Reference(case=case)
    rng = np.random.default_rng(17)
    h = imp.initial + 0.02 * rng.standard_normal(imp.initial.shape)
    h = np.where(case.fixed != 0, case.values, h)

    jmat = ref.jacobian(head=h).toarray()
    eps = 1.0e-5
    shape = case.active.shape
    jfd = np.zeros_like(jmat)
    for c in range(h.size):
        hp = h.ravel().copy()
        hm = h.ravel().copy()
        hp[c] += eps
        hm[c] -= eps
        _, fp = ref.evaluate(
            head=hp.reshape(shape), physical_tolerance=1e-10, relative_tolerance=1e-10,
            head_tolerance_m=1e-6,
        )
        _, fm = ref.evaluate(
            head=hm.reshape(shape), physical_tolerance=1e-10, relative_tolerance=1e-10,
            head_tolerance_m=1e-6,
        )
        jfd[:, c] = -(fp["residual"].ravel() - fm["residual"].ravel()) / (2.0 * eps)

    free_idx = np.flatnonzero((case.active.ravel() != 0) & (case.fixed.ravel() == 0))
    jff = jmat[np.ix_(free_idx, free_idx)]
    dff = jfd[np.ix_(free_idx, free_idx)]
    rel_err = float(np.max(np.abs(jff - dff))) / float(np.max(np.abs(dff)))
    assert rel_err < 1.0e-4
    off_cross = [jmat[int(ca), int(cb)] for ca in free_idx for cb in free_idx if ca != cb]
    assert max(abs(v) for v in off_cross) > 0.0

    m1, _ = ref.evaluate(head=h, physical_tolerance=1e-10, relative_tolerance=1e-10, head_tolerance_m=1e-6)
    bare = replace(case, uzf_packages=(), lak_packages=())
    m0, _ = NPF662Reference(case=bare).evaluate(
        head=h, physical_tolerance=1e-10, relative_tolerance=1e-10, head_tolerance_m=1e-6,
    )
    assert m1["uzf_lak_inflow"] > 0.0
    assert m1["boundary_inflow"] - m0["boundary_inflow"] == pytest.approx(m1["uzf_lak_inflow"], rel=1e-9, abs=1e-9)
    assert m1["boundary_outflow"] - m0["boundary_outflow"] == pytest.approx(m1["uzf_lak_outflow"], rel=1e-9, abs=1e-9)


def test_native_engine_matches_python_physics(native_module, uzf_lak_ts6_ws):
    imp, forcing, dt0 = _load_step_forcing(uzf_lak_ts6_ws, kper=1, kstp=0)
    solver = _build_native_solver(imp, forcing, threads=2)
    uz_before, lk_before = solver.uzf_lak_state()
    h, info = solver.solve(
        transient=True, dt=dt0, head_prev=imp.initial, ss=imp.ss, sy=imp.sy,
        unconfined=False, npf_cell_type=imp.cell_type, acceptance_mode="independent",
        return_info=True, surface_dt=dt0, surface_first_step=True,
    )
    assert info["independent_acceptance"]["independent_accepted"]

    free_flat = (imp.active.ravel() != 0) & (forcing["bc_mask"].ravel() == 0)
    h_flat = h.ravel()
    base = solver._case
    uz_py = [
        evaluate_uzf(p.static, replace(p.forcing, dt=dt0), uz_before[i], h_flat,
                     active=free_flat[p.static.cell].astype(np.float64), tangent_eps=0.0)
        for i, p in enumerate(base.uzf_packages)
    ]
    lak_py = [
        evaluate_lak(p.static, replace(p.forcing, dt=dt0), lk_before[i], h_flat,
                     ibound=free_flat.astype(np.int64), tangent_eps=0.0)
        for i, p in enumerate(base.lak_packages)
    ]
    assert np.max(np.abs(info["uzf_recharge"] - np.concatenate([r.recharge for r in uz_py]))) < 1e-11
    assert np.max(np.abs(info["uzf_outflow_gw"] - np.concatenate([r.outflow_gw for r in uz_py]))) < 1e-11
    assert np.max(np.abs(info["uzf_next_th"] - np.concatenate([r.next_state.th.ravel() for r in uz_py]))) < 1e-11
    assert np.max(np.abs(info["lak_outflow_gw"] - np.concatenate([r.outflow_gw for r in lak_py]))) < 1e-11
    assert np.max(np.abs(info["lak_next_stage"] - np.concatenate([r.next_state.stage for r in lak_py]))) < 1e-11

    uz_after, lk_after = solver.uzf_lak_state()
    for i in range(len(uz_after)):
        assert np.array_equal(uz_after[i].th, uz_py[i].next_state.th)
    for i in range(len(lk_after)):
        assert np.allclose(lk_after[i].stage, lak_py[i].next_state.stage, rtol=0.0, atol=1e-12)


def test_native_rollback_and_solver_guards(native_module, uzf_lak_ts6_ws):
    imp, forcing, dt0 = _load_step_forcing(uzf_lak_ts6_ws, kper=1, kstp=0)
    solver = _build_native_solver(imp, forcing, threads=2)
    solver_ref = _build_native_solver(imp, forcing, threads=2)
    common = dict(
        transient=True, dt=dt0, head_prev=imp.initial, ss=imp.ss, sy=imp.sy,
        unconfined=False, npf_cell_type=imp.cell_type, acceptance_mode="independent",
        return_info=True,
    )
    h1, _ = solver.solve(**common)
    h1_ref, _ = solver_ref.solve(**common)
    assert np.array_equal(h1, h1_ref)

    st_u, st_l = solver.uzf_lak_state()
    bad = dict(common, head_prev=h1, npf_final_relative_tolerance=1e-30,
               npf_final_physical_tolerance=1e-30, npf_final_head_tolerance_m=1e-25, max_outer=3)
    with pytest.raises(RuntimeError):
        solver.solve(**bad)
    st_u2, st_l2 = solver.uzf_lak_state()
    assert _states_identical(st_u, st_u2)
    assert _states_identical(st_l, st_l2)

    dt1 = dt0 * 1.2
    h2, _ = solver.solve(**dict(common, head_prev=h1), surface_dt=dt1, surface_first_step=False)
    h2_ref, _ = solver_ref.solve(**dict(common, head_prev=h1_ref), surface_dt=dt1, surface_first_step=False)
    assert np.array_equal(h2, h2_ref)
    ua, la = solver.uzf_lak_state()
    ub, lb = solver_ref.uzf_lak_state()
    assert _states_identical(ua, ub) and _states_identical(la, lb)

    with pytest.raises(ValueError, match="compensated|schedules"):
        solver.solve(**dict(common, npf_compensated_head=True))
    with pytest.raises(ValueError, match="schedules"):
        solver.solve(**dict(common, _schedule=(np.array([dt0]), dt0, None)))
    with pytest.raises(ValueError):
        solver.update_uzf_packages(packages=())
    with pytest.raises(ValueError):
        solver.update_lak_packages(packages=())


@pytest.mark.parametrize("et", [0, 1, 2])
def test_warp_uzf_transition(lake_device, et):
    """Shuffled chain, ET, groundwater rise, saturated seepage and drainage."""
    from types import SimpleNamespace
    import warp as wp
    from DARCY_WARP_PACKAGE.physics.uzf6_device import DeviceUzf
    from DARCY_WARP_PACKAGE.physics.uzf6 import Uzf6Forcing, Uzf6Static

    dev = lake_device
    s = Uzf6Static.create(cell=[1, 0, 2], landflag=[0, 1, 1], below=[-1, 0, -1],
                          surfdep=.4, vks=.8, thtr=.08, thts=.35, thti=.24, eps=5., area=400.,
                          top=[8., 14., 14.], bot=[2., 8., 8.], ntrailwaves=7, nwavesets=40)
    case = SimpleNamespace(active=np.ones(3), fixed=np.zeros(3))
    state = initial_uzf6_state(s, [9., 4., 11.])
    previous = None
    for k in range(16):
        h = np.array([[7., 6., 12.], [7.999995, 6.5, 13.9], [11., 4., 14.], [10., 3., 11.]][k % 4])
        f = Uzf6Forcing.create(n=3, finf=[.05, .001, .3, .02][k % 4], pet=.006, extdp=9.,
                               extwc=.12, ha=-.5, hroot=-2., rootact=.8, ietflag=et,
                               igwetflag=1, iseepflag=1, dt=1. + k * .7)
        pkg = Uzf6Package(s, f, state)
        ref = evaluate_uzf(s, f, state, h)
        head = wp.array(h, dtype=wp.float64, device=dev)
        cells = wp.zeros(3, dtype=wp.vec4d, device=dev)
        u = DeviceUzf(pkg, case, dev, previous)
        u.evaluate(head, cells)
        terms = u.terms.numpy().copy()
        u.evaluate(wp.zeros_like(head), wp.zeros_like(cells), trial=True)
        np.testing.assert_array_equal(terms, u.terms.numpy())
        state, fields = u.endpoint(head, cells)
        for key in ('recharge', 'gwd', 'gwet', 'uzet', 'storage_volume', 'outflow_gw', 'qsto'):
            np.testing.assert_allclose(fields['uzf_'+key], getattr(ref, key), atol=1.e-9, err_msg=key)
        positive = cells.numpy()[:, 1][s.cell]
        assert np.all(positive >= 0.)
        actual = positive + terms[u.adverse_start:]
        np.testing.assert_allclose(actual, ref.local_slope, atol=2.e-5, rtol=1.e-5)
        np.testing.assert_array_equal(state.nwav, ref.next_state.nwav)
        off_diagonal = sum(value for row, col, value in ref.cross_tangent if (row, col) == (1, 0))
        np.testing.assert_allclose(terms[:u.adverse_start], off_diagonal, atol=2.e-5, rtol=1.e-5)
        previous = u


def test_warp_uzf_wetting_bracket(lake_device):
    """Only net inflow, adverse slope and a descending update trigger wetting."""
    from types import SimpleNamespace
    import warp as wp
    from DARCY_WARP_PACKAGE.physics.uzf6_device import DeviceUzf, wetting_upper, wetting_midpoint
    from DARCY_WARP_PACKAGE.physics.uzf6 import Uzf6Forcing, Uzf6Static

    dev = lake_device
    def vector(values):
        return wp.array(np.asarray(values, dtype=np.float64), dtype=wp.float64, device=dev)

    n = 5
    s = Uzf6Static.create(cell=np.arange(n), landflag=np.ones(n, dtype=int),
                          below=np.full(n, -1), surfdep=.4, vks=.8, thtr=.08,
                          thts=.35, thti=.24, eps=5., area=400., top=np.full(n, 14.2),
                          bot=np.full(n, 2.), ntrailwaves=7, nwavesets=40)
    h = np.full(n, 8.)
    f = Uzf6Forcing.create(n=n, finf=.01, pet=0., extdp=1., extwc=.1, dt=1.)
    case = SimpleNamespace(active=np.ones(n), fixed=np.zeros(n))
    u = DeviceUzf(Uzf6Package(s, f, initial_uzf6_state(s, h)), case, dev)
    left = wp.array(np.full((n, 3), -1, dtype=np.int32), dtype=int, device=dev)
    conductance = vector(np.zeros((n, 3)))
    lower, upper = vector(h), vector(h)
    wp.launch(wetting_upper, dim=n, device=dev,
              inputs=[u.data, vector([-2, -2, -2, -2, -.5]), u.adverse_start,
                      lower, vector([1, 1, -1, 1, 1]), vector([-1, -1, -1, 1, -1]),
                      vector(np.ones(n)), left, left, conductance, upper])
    np.testing.assert_equal(upper.numpy(), [14, 14, 8, 8, 8])
    trial = wp.clone(upper)
    wp.launch(wetting_midpoint, dim=n, device=dev,
              inputs=[lower, upper, vector([-1, -1, 0, 0, 0]), trial])
    wp.launch(wetting_midpoint, dim=n, device=dev,
              inputs=[lower, upper, vector([1, -1, 0, 0, 0]), trial])
    np.testing.assert_equal(trial.numpy(), [12.5, 9.5, 8, 8, 8])


def _head_map(path):
    from flopy.utils.binaryfile import HeadFile

    hf = HeadFile(str(path))
    return {k: hf.get_data(kstpkper=k) for k in hf.get_kstpkper()}


@pytest.mark.parametrize("kind", ["uzf_only", "ts6", "sfr", "tab"])
def test_run_mf6_model_acceptance_modes_and_budget(native_module, surface_workspaces, tmp_path, kind):
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    ws = surface_workspaces[kind]
    runs = {
        "independent": dict(backend="rust", acceptance_mode="independent"),
        "device": dict(backend="rust", acceptance_mode="device"),
        "periodic": dict(backend="rust", acceptance_mode="periodic", acceptance_interval=3),
        "default": dict(acceptance_mode="independent"),
    }
    results = {}
    for name, kwargs in runs.items():
        out = tmp_path / name
        report = run_mf6_model(ws, out, device="cpu", threads=4, verbose=False, overwrite=True,
                               convergence_mode="strict", **kwargs)
        assert report["accepted_steps"] == len(report["steps"])
        assert len(report["steps"]) > 0
        results[name] = (report, _head_map(out / "darcywarp.hds"))

    ref_heads = results["independent"][1]
    for name, (_, heads) in results.items():
        assert set(heads.keys()) == set(ref_heads.keys())
        for k in ref_heads:
            assert np.array_equal(heads[k], ref_heads[k], equal_nan=True), (name, k)

    ind_report = results["independent"][0]
    for s in ind_report["steps"]:
        assert s["converged"] and s["independent_audit_performed"]
        assert s["physical_acceptance"]["independent_accepted"]
        assert s["physical_acceptance"]["relative_cell_imbalance"] < 1e-9
        budget = s["budget"]
        assert ("lak" in budget) == (kind != "uzf_only")
        assert ("uzf" in budget) == (kind != "tab")
        if kind == "sfr":
            assert "sfr" in budget
        nets = sum(v["net"] for v in budget.values())
        gross = sum(v["inflow"] + v["outflow"] for v in budget.values())
        assert abs(nets) <= 1e-8 * max(1.0, gross)


def _ssum(arr):
    items = arr if isinstance(arr, list) else [arr]
    total = 0.0
    for a in items:
        total += float(np.sum(a["q"] if a.dtype.names and "q" in a.dtype.names else a))
    return total


@pytest.mark.parametrize("kind", ["uzf_only", "ts6", "sfr", "tab"])
def test_mf6_662_tight_head_and_budget_parity(native_module, mf6_binary, surface_workspaces, tmp_path, kind):
    from flopy.utils.binaryfile import CellBudgetFile

    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    ws = surface_workspaces[kind]
    ref_dir = tmp_path / f"{kind}_mf6_tight"
    shutil.copytree(ws, ref_dir)
    ims = ref_dir / "ims.ims"
    text = ims.read_text()
    assert text.count("END options") == 1
    ims.write_text(
        text.replace(
            "END options",
            "END options\n\nBEGIN nonlinear\n  OUTER_DVCLOSE  1.0e-8\n"
            "  OUTER_MAXIMUM  300\nEND nonlinear",
            1,
        )
    )
    proc = subprocess.run([str(mf6_binary)], cwd=ref_dir, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0 and "Normal termination" in proc.stdout

    out = tmp_path / f"{kind}_dw"
    report = run_mf6_model(
        ws, out, device="cpu", backend="rust", threads=4, acceptance_mode="independent",
        convergence_mode="strict", verbose=False, overwrite=True,
    )
    mf_heads = _head_map(ref_dir / "g.hds")
    dw_heads = _head_map(out / "darcywarp.hds")
    assert set(mf_heads.keys()) == set(dw_heads.keys())
    for k in mf_heads:
        diff = float(np.max(np.abs(mf_heads[k] - dw_heads[k])))
        assert diff < 1e-5, (k, diff)

    cb = CellBudgetFile(str(ref_dir / "g.cbc"), precision="double")
    raw_names = cb.get_unique_record_names()
    names = [(r.decode() if isinstance(r, bytes) else r).strip() for r in raw_names]
    for k in cb.get_kstpkper():
        sums = {
            nm: _ssum(cb.get_data(kstpkper=k, text=raw.decode() if isinstance(raw, bytes) else raw))
            for raw, nm in zip(raw_names, names)
        }
        matches = [
            s for s in report["steps"]
            if (s["kper"], s["kstp"]) == (int(k[1]) + 1, int(k[0]) + 1)
        ]
        assert len(matches) == 1
        budget = matches[0]["budget"]
        assert ("LAK" in sums) == (kind != "uzf_only")
        assert ("UZF-GWRCH" in sums) == (kind != "tab")
        assert ("SFR" in sums) == (kind == "sfr")
        if "LAK" in sums:
            assert abs(budget["lak"]["net"] - sums["LAK"]) <= 1e-4 * max(1.0, abs(sums["LAK"]))
        if "UZF-GWRCH" in sums:
            mf_uzf = (
                sums.get("UZF-GWRCH", 0.0)
                + sums.get("UZF-GWET", 0.0)
                + sums.get("UZF-GWD", 0.0)
            )
            assert abs(budget["uzf"]["net"] - mf_uzf) <= 1e-4 * max(1.0, abs(mf_uzf))
        if "SFR" in sums:
            assert abs(budget["sfr"]["net"] - sums["SFR"]) <= 1e-4 * max(1.0, abs(sums["SFR"]))


def test_ts6_series_change_forcing_and_heads(native_module, uzf_lak_ts6_ws, tmp_path):
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    imp, f_first, _ = _load_step_forcing(uzf_lak_ts6_ws, kper=1, kstp=0)
    _, f_last, _ = _load_step_forcing(uzf_lak_ts6_ws, kper=1, kstp=3)
    uz_first = f_first["uzf_packages"][0].forcing
    uz_last = f_last["uzf_packages"][0].forcing
    assert not np.allclose(uz_first.finf, uz_last.finf)
    lk_first = f_first["lak_packages"][0].forcing
    lk_last = f_last["lak_packages"][0].forcing
    assert not np.allclose(lk_first.rainfall, lk_last.rainfall) or not np.allclose(lk_first.inflow, lk_last.inflow)

    const_ws = _build_uzf_lak_ts6_ws(tmp_path / "constant_inputs", use_ts=False)
    ts_out = tmp_path / "ts_out"
    const_out = tmp_path / "const_out"
    run_mf6_model(uzf_lak_ts6_ws, ts_out, device="cpu", backend="rust", acceptance_mode="independent",
                  verbose=False, overwrite=True)
    run_mf6_model(const_ws, const_out, device="cpu", backend="rust", acceptance_mode="independent",
                  verbose=False, overwrite=True)
    ts_h = _head_map(ts_out / "darcywarp.hds")
    const_h = _head_map(const_out / "darcywarp.hds")
    max_diff = max(float(np.max(np.abs(ts_h[k] - const_h[k]))) for k in ts_h if k in const_h)
    assert max_diff > 1e-3


def test_run_mf6_model_and_setup_guards(native_module, uzf_lak_ts6_ws, tmp_path):
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    for i, kw in enumerate([
        dict(backend="warp", solver_options={"npf_compensated_head": True}),
        dict(backend="rust", device="cuda"),
        dict(backend="rust", device="vulkan"),
        dict(backend="rust", solver_options={"npf_compensated_head": True}),
        dict(backend="rust", existing_heads=tmp_path / "missing_heads.npz"),
        dict(backend="rust", checkpoint_interval=2),
        dict(backend="rust", closure="mf6"),
    ]):
        device = kw.pop("device", "cpu")
        with pytest.raises(ValueError):
            run_mf6_model(uzf_lak_ts6_ws, tmp_path / f"bad_{i}", device=device, verbose=False, **kw)



def test_import_simulation_uzf_lak_present(uzf_lak_ts6_ws):
    from DARCY_WARP_PACKAGE.mf6_import import import_simulation, load_mf6_workspace

    imp = import_simulation(load_mf6_workspace(directory=uzf_lak_ts6_ws))
    kinds = sorted(p.package_type for p in imp.packages)
    assert "uzf" in kinds and "lak" in kinds
    ts = {k: sorted(v.keys()) for k, v in imp.time_series.items()}
    assert ts["uzf"] == ["finf_ts", "pet_ts"]
    assert ts["lak"] == ["qin_ts", "rain_ts"]


@pytest.mark.parametrize("kind", [0, 1, 2])
@pytest.mark.parametrize("status", [-1, 0, 1])
def test_internal_lake_ledger(native_module, uzf_lak_ts6_ws, kind, status):
    imp, forcing, dt = _load_step_forcing(uzf_lak_ts6_ws)
    pkg, = forcing["lak_packages"]
    static = replace(pkg.static, lakeout=np.array([1]), iouttype=np.array([kind]))
    step = replace(pkg.forcing, iboundpak=np.array([-1, status]), stage_spec=static.strt,
                   outrate=np.array([-0.125]), dt=dt)
    forcing["lak_packages"] = (replace(pkg, static=static, forcing=step),)
    solver = _build_native_solver(imp, forcing)
    h, info = solver.solve(transient=True, dt=dt, head_prev=imp.initial, ss=imp.ss,
                           sy=imp.sy, unconfined=False, npf_cell_type=imp.cell_type,
                           acceptance_mode="independent", return_info=True)
    ref = evaluate_lak(static, step, initial_lak6_state(static), h.ravel(), tangent_eps=0)
    np.testing.assert_allclose(info["lak_chterm"], ref.chterm, atol=1e-11)
    np.testing.assert_allclose(info["lak_volume"], ref.volume, atol=1e-11)
    np.testing.assert_array_equal(info["lak_ext_outlet"], 0.)
    q, = info["lak_simoutrate"]
    if status == 0:
        assert q == 0.0
        assert info["lak_volume"][1] > 0
    else:
        assert q < 0.0
    leak = np.bincount(static.conn_lake, weights=info["lak_outflow_gw"])
    ledger = (info["lak_chterm"] + info["lak_precip"] + info["lak_evap"]
              + info["lak_withr"] + info["lak_qsto"] + leak
              + (step.inflow + step.runoff) * (step.iboundpak != 0))
    np.testing.assert_allclose(ledger, [-q, q], atol=1e-9, rtol=0)
    np.testing.assert_allclose(info["lak_residual"], ledger + [q, -q], atol=1e-11, rtol=0)
    assert abs(ledger.sum()) < 1e-9


def test_lake_exhaustion_preserves_state(native_module, uzf_lak_ts6_ws):
    imp, forcing, dt = _load_step_forcing(uzf_lak_ts6_ws)
    pkg, = forcing["lak_packages"]
    short = replace(pkg, static=replace(pkg.static, maxlakit=1))
    forcing["lak_packages"] = (short,)
    solver = _build_native_solver(imp, forcing)
    old = solver.uzf_lak_state()
    with pytest.raises(RuntimeError, match="LAK failed to converge"):
        evaluate_lak(short.static, short.forcing, old[1][0], imp.initial.ravel())
    with pytest.raises((RuntimeError, ValueError), match="LAK failed to converge"):
        solver.solve(transient=True, dt=dt, head_prev=imp.initial, ss=imp.ss,
                     sy=imp.sy, unconfined=False, npf_cell_type=imp.cell_type)
    for a, b in zip(old, solver.uzf_lak_state(), strict=True):
        assert _states_identical(a, b)


def test_uzf_downstream_derivative_and_mask():
    from DARCY_WARP_PACKAGE.physics.uzf6 import Uzf6Static, Uzf6Forcing
    static = Uzf6Static.create(cell=[2, 0, 1], landflag=[0, 1, 0], below=[-1, 2, 0],
                               area=10., top=[4., 12., 8.], bot=[0., 8., 4.],
                               vks=1., thtr=.05, thts=.35, thti=.22, eps=4., surfdep=.2)
    forcing = Uzf6Forcing.create(n=3, finf=.2, pet=.002, extdp=10., extwc=.11,
                                 dt=2., ietflag=1, igwetflag=1, iseepflag=1)
    h = np.array([7.999995, 3.5, 2.5])
    state = initial_uzf6_state(static, h)
    result = evaluate_uzf(static, forcing, state, h)
    assert result.percolation[1] > 0 and result.percolation[2] > 0
    np.testing.assert_allclose(result.infiltration - result.percolation,
                               result.recharge + result.uzet + result.qsto, atol=3e-8, rtol=0)
    np.testing.assert_allclose(result.outflow_gw, result.gwet + result.gwd - result.recharge)
    dh = np.array([3.e-9, 0., 0.])
    plus = evaluate_uzf(static, forcing, state, h + dh, tangent_eps=0)
    minus = evaluate_uzf(static, forcing, state, h - dh, tangent_eps=0)
    fd = (plus.outflow_gw - minus.outflow_gw) / (2 * dh[0])
    assert abs(fd[0]) > 1
    cross = {(a, b): v for a, b, v in result.cross_tangent}
    assert cross[2, 0] == pytest.approx(fd[0], rel=2.e-5)
    masked = evaluate_uzf(static, forcing, state, h, active=[1, 1, 0])
    assert masked.percolation[1] == masked.outflow_gw[2] == masked.infiltration[0] == 0
    np.testing.assert_array_equal(masked.next_state.th[2], state.th[2])
    assert masked.recharge[1] == pytest.approx(result.recharge[1] + result.percolation[1])


def test_package_record_permutation(native_module, uzf_lak_ts6_ws, tmp_path):
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
    shuffled = tmp_path / "shuffled"
    shutil.copytree(uzf_lak_ts6_ws, shuffled)
    for name in ("g.uzf", "g.lak"):
        path = shuffled / name
        lines = path.read_text().splitlines(keepends=True)
        first = lines.index("BEGIN packagedata\n") + 1
        last = lines.index("END packagedata\n")
        lines[first:last] = reversed(lines[first:last])
        path.write_text("".join(lines))
    for i, workspace in enumerate((uzf_lak_ts6_ws, shuffled)):
        run_mf6_model(workspace, tmp_path / str(i), device="cpu", backend="rust",
                      threads=4, acceptance_mode="independent", verbose=False)
    assert (tmp_path / "0/darcywarp.hds").read_bytes() == (tmp_path / "1/darcywarp.hds").read_bytes()


@pytest.mark.parametrize("kind", ["ts6", "sfr", "uzf_only", "tab"])
def test_surface_prepared_resume(native_module, surface_workspaces, tmp_path, monkeypatch, kind):
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
    from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup
    from DARCY_WARP_PACKAGE.mf6_checkpoint import RunCheckpoint

    source = surface_workspaces[kind]
    prepared = tmp_path / "compiled.dw"
    prepare_mf6_setup(model_directory=source, setup_file=prepared)
    options = dict(backend="rust", threads=4, device="cpu", verbose=False, acceptance_mode="independent")
    direct = run_mf6_model(source, tmp_path / "direct", **options)
    dest = tmp_path / "continued"
    original = RunCheckpoint.save
    stop = len(direct["steps"]) - 1

    def interrupt(self, **kwargs):
        if kwargs["record"]["totim"] == direct["steps"][stop]["totim"]:
            raise InterruptedError("test interruption")
        original(self, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpoint, "save", interrupt)
        with pytest.raises(InterruptedError):
            run_mf6_model(prepared, dest, **options)
    resumed = run_mf6_model(prepared, dest, resume=True, **options)
    assert direct["physical_model_id"] == resumed["physical_model_id"]
    assert Path(direct["head_file"]).read_bytes() == Path(resumed["head_file"]).read_bytes()
    with np.load(direct["checkpoint_file"]) as a, np.load(resumed["checkpoint_file"]) as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            if key != "metadata":
                np.testing.assert_array_equal(a[key], b[key])


def test_lake_conductivity_rebind(native_module, uzf_lak_ts6_ws):
    imp, forcing, dt = _load_step_forcing(uzf_lak_ts6_ws)
    solver = _build_native_solver(imp, forcing)
    pkg, = forcing["lak_packages"]
    solver.update_K_fields(kx_field=imp.kx, ky_field=imp.ky, kz_field=2 * imp.kz)
    solver.update_lak_packages(packages=(pkg,))
    rebound, = solver._case.lak_packages
    assert np.all(rebound.static.satcond > pkg.static.satcond)
    expected = 225. / (1. / np.array([.2, .15, .18]) + (np.array([9.6, 9.5, 9.4]) - 6.) / 2.)
    np.testing.assert_allclose(rebound.static.satcond, expected)
    solver.solve(transient=True, dt=dt, head_prev=imp.initial, ss=imp.ss, sy=imp.sy,
                 unconfined=False, npf_cell_type=imp.cell_type, acceptance_mode="independent")


def test_surface_physical_identity(uzf_lak_ts6_ws):
    from DARCY_WARP_PACKAGE.mf6_import import _schedules, import_simulation, load_mf6_workspace
    from DARCY_WARP_PACKAGE.mf6_setup import workspace_physical_id

    model = import_simulation(load_mf6_workspace(directory=uzf_lak_ts6_ws))
    schedules = _schedules(model=model)

    def identity():
        return workspace_physical_id(model=model, schedules=schedules, ignore_inactive_boundaries=False)

    original = identity()
    for package, records, controls in schedules:
        if package.package_type not in ("uzf", "lak"):
            continue
        st = controls["static"]
        data = st.vks if package.package_type == "uzf" else st.outwidth0
        value = data[0]
        data[0] += .05
        assert identity() != original
        data[0] = value
        assert identity() == original
        field = "finf" if package.package_type == "uzf" else "laksetting_data"
        old = records[-1][0][field]
        records[-1][0][field] = .123 if field == "finf" else "inactive"
        assert identity() != original
        records[-1][0][field] = old


def _mover_workspace(path, *, storage=True):
    """All four rights compete for one pumped supply, then change allocation."""
    import flopy.mf6 as mf6

    _build_uzf_lak_sfr_ws(path)
    sim = mf6.MFSimulation.load(sim_ws=path, verbosity_level=0)
    gwf = sim.get_model()
    if not storage:
        gwf.sfr.storage = False
        gwf.sfr.initialstages.set_data(None)
    for package in (gwf.uzf, gwf.lak, gwf.sfr):
        package.mover = True
    mf6.ModflowGwfwel(gwf, mover=True, pname="wel",
                      stress_period_data={0: [((1, 1, 3), -10.)]})
    rights = [
        ("wel", 0, "uzf", 0, "factor", .25),
        ("wel", 0, "sfr", 1, "factor", .25),
        ("wel", 0, "lak", 0, "threshold", 6.),
        ("wel", 0, "lak", 0, "excess", 3.),
        ("wel", 0, "uzf", 1, "threshold", 1.),
        ("wel", 0, "sfr", 0, "upto", 4.),
    ]
    mf6.ModflowGwfmvr(gwf, maxmvr=len(rights), maxpackages=4,
                      packages=[("wel",), ("uzf",), ("lak",), ("sfr",)],
                      perioddata={0: rights, 1: [("wel", 0, "lak", 0, "upto", 1.)]},
                      budget_filerecord="mvr.bud")
    sim.write_simulation(silent=True)
    return path


def test_mvr_order_and_restart(native_module, tmp_path, monkeypatch):
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model

    source = _mover_workspace(tmp_path / "input")
    run = run_mf6_model(source, tmp_path / "run", backend="rust", threads=4,
                        device="cpu", verbose=False, acceptance_mode="independent")
    for i, step in enumerate(run["steps"]):
        expected = [2.5, 2.5, 0., 2., 1., 2.] if i < 4 else [1.]
        np.testing.assert_array_equal(step["mvr_rates"], expected)
        assert sum(step["mvr_rates"]) <= 10.
    test_surface_prepared_resume(native_module, {"mvr": source}, tmp_path, monkeypatch, "mvr")


def test_stream_mover_device_schedule(native_module, tmp_path):
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
    from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup
    from working_tests.mf6_stream_mover import create

    source = tmp_path / "input"
    create(source)
    setup = tmp_path / "mover.dw"
    prepare_mf6_setup(model_directory=source, setup_file=setup)
    direct = run_mf6_model(source, tmp_path / "native", backend="rust", threads=4,
                           acceptance_mode="independent", verbose=False)
    prepared = run_mf6_model(setup, tmp_path / "warp", backend="warp", device="cpu",
                             precision="float64", verbose=False)
    assert direct["physical_model_id"] == prepared["physical_model_id"]
    for x, y in zip(direct["steps"], prepared["steps"], strict=True):
        a = x["mvr_rates"]
        np.testing.assert_allclose(a, y["mvr_rates"], rtol=0., atol=1.e-10)
        for row in (x, y):
            assert row["final_metrics"]["internal_mvr_rate"] == pytest.approx(sum(a))
        assert a[0] == a[1]
        assert a[2] == 0.
        stream, = x["sfr_reaches"].values()
        np.testing.assert_allclose(sum(a), stream["outflow"][0])
        assert stream["outlet"][0] < 1.e-12


def test_wave_storage_grows_without_losing_state(uzf_only_ws):
    from DARCY_WARP_PACKAGE.solvers.rust_cpu import _initial_waves, _trial_waves

    imp, forcing, _ = _load_step_forcing(uzf_only_ws)
    static = replace(forcing["uzf_packages"][0].static, capacity=2250)
    state = _initial_waves(static, imp.initial.ravel())
    state.nwav[:] = state.dp.shape[1] - 8
    state.dp[:, 2] = 0.1234
    cfg, grown = _trial_waves(static, state)
    assert state.dp.shape[1] < grown.dp.shape[1] == cfg.capacity + 8
    assert cfg.capacity >= state.nwav.max() + static.ntrail + 4
    assert cfg.capacity < static.capacity
    for name in ("dp", "th", "fl", "sp"):
        x, y = getattr(state, name), getattr(grown, name)
        np.testing.assert_array_equal(x, y[:, :x.shape[1]])
        assert not np.shares_memory(x, y)


@pytest.fixture
def lake_device():
    import os
    return os.getenv("DW_LAKE_DEVICE", "cpu")


@pytest.mark.parametrize("kind", ["tab", "uzf_only", "sfr", "ts6"])
def test_warp_lake_prepared_resume(lake_device, native_module, surface_workspaces, tmp_path, monkeypatch, kind):
    from DARCY_WARP_PACKAGE.mf6_checkpoint import RunCheckpoint
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
    from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup

    setup = tmp_path / "test.dw"
    prepare_mf6_setup(model_directory=surface_workspaces[kind], setup_file=setup)
    rust = run_mf6_model(surface_workspaces[kind], tmp_path / "rust", backend="rust", threads=4, convergence_mode="strict",
                         acceptance_mode="independent", verbose=False, detailed_diagnostics=True)
    options = dict(backend="warp", convergence_mode="strict", device=lake_device, verbose=False, detailed_diagnostics=True,
                   checkpoint_interval=2 if lake_device.startswith(("cuda", "vulkan")) else None,
                   precision="float64", acceptance_mode="independent")
    if kind != "tab":
        options["solver_options"] = {"npf_final_relative_tolerance": 1.e-9}
    original = RunCheckpoint.save_batch
    def interrupt(self, **kwargs):
        if kwargs["records"][-1]["kper"] > 1:
            raise InterruptedError("Uncommitted timestep")
        original(self, **kwargs)

    dest = tmp_path / "resume"
    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpoint, "save_batch", interrupt)
        with pytest.raises(InterruptedError):
            run_mf6_model(setup, dest, **options)
    resumed = run_mf6_model(setup, dest, resume=True, **options)
    assert resumed["physical_model_id"] == rust["physical_model_id"]
    for x, y in zip(resumed["steps"], rust["steps"], strict=True):
        assert x["converged"]
        assert x["npf_layout"] == "packed"
        assert x["multigrid_cycle"] == "v"
        settings = x["effective_solver_settings"]
        assert settings["restart"] == 24
        assert settings["max_outer"] == 80
        assert settings["krylov_budget_per_outer"] == 400
        target = 1.e-10 if kind == "tab" else 1.e-9
        assert settings["convergence"]["relative_cell_imbalance"] == target
        assert settings["convergence"]["head_equivalent_rms_m"] == 1.e-8
        if lake_device.startswith("vulkan"):
            assert settings["linear_tolerance"] == 1.e-6
        else:
            assert settings["nonlinear"]["inner_forcing"] == 1.e-6
        if "sfr_reaches" in x or "sfr_reaches" in y:
            assert x["sfr_reaches"].keys() == y["sfr_reaches"].keys()
            for package, reference in y["sfr_reaches"].items():
                actual = x["sfr_reaches"][package]
                for field in ("upstream", "outflow", "exchange", "storage"):
                    np.testing.assert_allclose(actual[field], reference[field], rtol=1.e-7, atol=1.e-7)
        for name in ("mvr_rates", "lak_next_stage", "lak_volume", "lak_outflow_gw", "lak_qsto", "lak_simoutrate",
                     "uzf_next_wcold", "uzf_storage_volume", "uzf_recharge", "uzf_uzet", "uzf_qsto"):
            if name not in y:
                assert name not in x
                continue
            np.testing.assert_allclose(x[name], y[name], atol=1e-7, rtol=1e-7)
    for x, y in zip(_head_map(resumed["head_file"]).values(), _head_map(rust["head_file"]).values(), strict=True):
        np.testing.assert_allclose(x, y, rtol=0., atol=1.e-7)


@pytest.mark.parametrize("status", [-1, 0, 1])
@pytest.mark.parametrize("kind", [0, 1, 2])
def test_warp_lake_routing(lake_device, uzf_lak_ts6_ws, status, kind):
    from types import SimpleNamespace
    import warp as wp
    from DARCY_WARP_PACKAGE.physics.lak6_device import DeviceLake

    model, data, dt = _load_step_forcing(uzf_lak_ts6_ws)
    pkg, = data["lak_packages"]
    st = replace(pkg.static, lakeout=np.array([1]), iouttype=np.array([kind]))
    f = replace(pkg.forcing, iboundpak=np.array([-1, status]), stage_spec=st.strt,
                outrate=np.array([-0.125]), dt=dt)
    case = SimpleNamespace(active=model.active, fixed=data["bc_mask"])
    h = model.initial.ravel()
    state = initial_lak6_state(st)
    ref = evaluate_lak(st, f, state, h, tangent_eps=0.)
    lake = DeviceLake(replace(pkg, static=st, forcing=f, state=state), case, lake_device)
    cells = wp.zeros(h.size, dtype=wp.vec4d, device=lake_device)
    lake.evaluate(wp.array(h, dtype=wp.float64, device=lake_device), cells)
    new, metrics = lake.endpoint()
    np.testing.assert_allclose(new.stage, ref.stage, rtol=0., atol=1e-9)
    np.testing.assert_allclose(metrics["lak_simoutrate"], ref.simoutrate, rtol=1.e-10, atol=1.e-10)
    np.testing.assert_allclose(metrics["lak_chterm"], ref.chterm, rtol=1.e-10, atol=1.e-10)
    np.testing.assert_array_equal(metrics["lak_ext_outlet"], 0.)
    np.testing.assert_allclose(metrics["lak_residual"], 0., rtol=0., atol=1e-9)
    np.testing.assert_array_equal(state.stage, st.strt)


def test_warp_lake_stage_action(lake_device, uzf_lak_ts6_ws):
    """Test a shared-stage response and a downstream lake without a dense Jacobian."""
    from types import SimpleNamespace
    import warp as wp
    from DARCY_WARP_PACKAGE.physics.lak6_device import DeviceLake

    model, data, dt = _load_step_forcing(uzf_lak_ts6_ws)
    pkg, = data["lak_packages"]
    st = replace(pkg.static, lakeout=np.array([1]), iouttype=np.array([2]))
    f = replace(pkg.forcing, iboundpak=np.array([1, 1]), dt=dt,
                outinvert=np.array([9.]), outwidth=np.array([0.01]))
    case = SimpleNamespace(active=model.active, fixed=data["bc_mask"])
    h = np.full(model.initial.size, 11.)
    state = initial_lak6_state(st)
    lake = DeviceLake(replace(pkg, static=st, forcing=f, state=state), case, lake_device)
    cells = wp.zeros(h.size, dtype=wp.vec4d, device=lake_device)
    lake.evaluate(wp.array(h, dtype=wp.float64, device=lake_device), cells)
    reference = evaluate_lak(st, f, state, h, tangent_eps=0.)
    np.testing.assert_allclose(lake.endpoint()[0].stage, reference.stage, rtol=0., atol=1.e-9)
    direction = np.zeros_like(h)
    direction[st.conn_cell[0]] = 1.
    eps = 1.e-5
    plus = evaluate_lak(st, f, state, h + eps * direction, tangent_eps=0.)
    minus = evaluate_lak(st, f, state, h - eps * direction, tangent_eps=0.)
    fd = (plus.outflow_gw - minus.outflow_gw) / (2 * eps)
    assert min(abs(fd)) > 1.e-6
    action = wp.array(cells.numpy()[:, 1] * direction, dtype=wp.float64, device=lake_device)
    vector = wp.array(direction, dtype=wp.float64, device=lake_device)
    scale = wp.ones_like(vector)
    slots = wp.empty(0, dtype=wp.int32, device=lake_device)
    lake.action(vector, action, slots, scale, False, 1.)
    np.testing.assert_allclose(action.numpy()[st.conn_cell], fd, rtol=1.e-5, atol=1.e-7)


def test_warp_lake_stream_mover(lake_device, native_module, tmp_path, monkeypatch):
    """Change transfer direction on restart and check external outlets."""
    import flopy.mf6 as mf6
    from DARCY_WARP_PACKAGE.mf6_checkpoint import RunCheckpoint
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
    from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup

    source = _build_uzf_lak_sfr_ws(tmp_path / "source")
    sim = mf6.MFSimulation.load(sim_ws=source, verbosity_level=0)
    gwf = sim.get_model()
    gwf.remove_package("uzf")
    if lake_device.startswith("vulkan"):
        gwf.sfr.storage = False
        gwf.sfr.initialstages.set_data(None)
    gwf.lak.mover = True
    gwf.lak.perioddata.set_data({1: [(0, "INFLOW", 100.)]})
    gwf.sfr.mover = True
    rights = [("sfr", 1, "lak", 0, "factor", .01),
              ("sfr", 1, "lak", 0, "threshold", 2000.),
              ("sfr", 1, "lak", 0, "excess", 980.),
              ("sfr", 1, "lak", 0, "upto", 1.)]
    mf6.ModflowGwfmvr(gwf, maxmvr=4, maxpackages=2, packages=[("sfr",), ("lak",)],
                      perioddata={0: rights, 1: [("lak", 0, "sfr", 0, "factor", .5)]})
    sim.write_simulation(silent=True)
    setup = tmp_path / "mixed.dw"
    prepare_mf6_setup(model_directory=source, setup_file=setup)
    rust = run_mf6_model(source, tmp_path / "rust", backend="rust", threads=4, convergence_mode="strict",
                         acceptance_mode="independent", verbose=False, detailed_diagnostics=True)
    options = dict(backend="warp", convergence_mode="strict", device=lake_device, verbose=False, detailed_diagnostics=True,
                   checkpoint_interval=2 if lake_device.startswith(("cuda", "vulkan")) else None,
                   precision="float64", acceptance_mode="independent")
    original = RunCheckpoint.save_batch

    def interrupt(self, **kwargs):
        if kwargs["records"][-1]["kper"] > 1:
            raise InterruptedError("Uncommitted transfer")
        original(self, **kwargs)

    dest = tmp_path / "resume"
    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpoint, "save_batch", interrupt)
        with pytest.raises(InterruptedError):
            run_mf6_model(setup, dest, **options)
    resumed = run_mf6_model(setup, dest, resume=True, **options)
    assert len(resumed["steps"]) == 8
    if not lake_device.startswith("vulkan"):
        assert any(step["surface_endpoint_reused"] for step in resumed["steps"])
    for x, y in zip(resumed["steps"], rust["steps"], strict=True):
        for name in ("mvr_rates", "lak_next_stage", "lak_qsto", "lak_ext_outlet"):
            np.testing.assert_allclose(x[name], y[name], atol=1e-7, rtol=1e-7)
        stream, = x["sfr_reaches"].values()
        moved = sum(x["mvr_rates"])
        assert moved > 0.
        assert x["final_metrics"]["internal_mvr_rate"] == pytest.approx(moved)
        if x["kper"] == 1:
            assert stream["outlet"][1] + moved == pytest.approx(stream["outflow"][1])
        else:
            assert x["lak_ext_outlet"][0] - moved == pytest.approx(x["lak_simoutrate"][0])
    for x, y in zip(_head_map(resumed["head_file"]).values(), _head_map(rust["head_file"]).values(), strict=True):
        np.testing.assert_allclose(x, y, rtol=0., atol=1.e-7)


def test_warp_mvr_order_and_restart(lake_device, native_module, tmp_path, monkeypatch):
    source = _mover_workspace(tmp_path / "input")
    test_warp_lake_prepared_resume(lake_device, native_module, {"mvr": source}, tmp_path, monkeypatch, "mvr")


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a direct Vulkan worker")
def test_vulkan_stored_mover_restart(native_module, tmp_path, monkeypatch):
    test_warp_mvr_order_and_restart("vulkan:0", native_module, tmp_path, monkeypatch)


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a direct Vulkan worker")
@pytest.mark.parametrize("name", ["tab", "uzf_only", "ts6", "mvr"])
def test_vulkan_lake_resume(native_module, surface_workspaces, tmp_path, monkeypatch, name):
    if name == "mvr":
        surface_workspaces = {"mvr": _mover_workspace(tmp_path / "input", storage=False)}
    test_warp_lake_prepared_resume("vulkan:0", native_module, surface_workspaces, tmp_path, monkeypatch, name)


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a direct Vulkan worker")
def test_vulkan_lake_stream_resume(native_module, tmp_path, monkeypatch):
    test_warp_lake_stream_mover("vulkan:0", native_module, tmp_path, monkeypatch)


@pytest.mark.skipif(not os.getenv("FINITE_VOLUME_BIN"), reason="requires a direct Vulkan worker")
@pytest.mark.parametrize("receiver", ["lak", "uzf"])
def test_vulkan_boundary_mover_without_stream(native_module, tmp_path, monkeypatch, receiver):
    import flopy.mf6 as mf6

    source = tmp_path / "input"
    if receiver == "lak":
        _build_lak_table_ws(source)
    else:
        _build_uzf_only_ws(source)
    sim = mf6.MFSimulation.load(sim_ws=source, verbosity_level=0)
    gwf = sim.get_model()
    getattr(gwf, receiver).mover = True
    mf6.ModflowGwfwel(gwf, mover=True, pname="wel",
                      stress_period_data={0: [((1, 1, 2), -0.25)]})
    mf6.ModflowGwfmvr(gwf, maxmvr=2, maxpackages=2,
                      packages=[("wel",), (receiver,)],
                      perioddata={0: [("wel", 0, receiver, 0, "factor", 0.5),
                                      ("wel", 0, receiver, 0, "upto", 0.2)],
                                  1: [("wel", 0, receiver, 0, "excess", 0.1)]},
                      budget_filerecord="mvr.bud")
    sim.write_simulation(silent=True)
    test_warp_lake_prepared_resume("vulkan:0", native_module, {"mvr": source}, tmp_path, monkeypatch, "mvr")


@pytest.mark.parametrize("name", ["uzf_only", "tab", "ts6"])
def test_surface_source_action(native_module, surface_workspaces, name):
    """The two perturbed solves start from exactly the same incoming state."""
    imp, forcing, dt = _load_step_forcing(surface_workspaces[name], kper=1, kstp=0)
    rng = np.random.default_rng(3107)
    direction = rng.normal(size=imp.shape)
    weights = rng.normal(size=imp.shape)

    def solve(rate):
        engine = _build_native_solver(imp, forcing)
        engine.update_rhs(rate * direction)
        head, _ = engine.solve(
            transient=True, dt=dt, head_prev=imp.initial, ss=imp.ss, sy=imp.sy,
            unconfined=False, npf_cell_type=imp.cell_type, acceptance_mode="independent",
            return_info=True, surface_dt=dt, surface_first_step=True, npf_profile="strict",
        )
        return engine, head

    solver, _ = solve(0.)
    linear = solver.linearize()
    tangent = linear.jvp({"source": direction})
    gradient = linear.vjp(weights, fields=("source",))["source"]
    step = 1.e-4
    finite = (solve(step)[1] - solve(-step)[1]) / (2. * step)
    np.testing.assert_allclose(tangent, finite, atol=1.e-7, rtol=3.e-6)
    np.testing.assert_allclose(np.vdot(gradient, direction), np.vdot(weights, finite),
                               atol=1.e-7, rtol=3.e-6)
    np.testing.assert_allclose(np.vdot(gradient, direction), np.vdot(weights, tangent),
                               atol=1.e-9, rtol=1.e-9)
    loss, result = linear.objective_gradient(weights, np.ones_like(weights), fields=("source",))
    np.testing.assert_allclose(loss, 0.5 * np.vdot(weights, weights))
    np.testing.assert_allclose(result["source"], gradient, rtol=1.e-9, atol=1.e-9)
    with pytest.raises(RuntimeError, match="single-step"):
        linear.vjp(weights, fields=("conductivity",))


def test_high_elevation_seepage_residual_uses_signed_budget():
    from DARCY_WARP_PACKAGE.physics.uzf6 import Uzf6Forcing, Uzf6Static

    top = 997.
    static = Uzf6Static.create(cell=[0], landflag=[1], below=[-1],
                               area=250000., top=[top], bot=[top-10.],
                               vks=1., thtr=.05, thts=.35, thti=.22, eps=4., surfdep=.1)
    forcing = Uzf6Forcing.create(n=1, finf=.01, pet=1.e-6, extdp=2., extwc=.11,
                                 dt=1., ietflag=1, igwetflag=1, iseepflag=1)
    h = np.array([top+.00295066])
    result = evaluate_uzf(static, forcing, initial_uzf6_state(static, h), h)
    assert result.gwd[0] > 0.
    np.testing.assert_array_equal(result.outflow_gw, result.gwet + result.gwd - result.recharge)


def test_warp_mvr_drain_tangent(lake_device):
    """The DRN flow and mover supply use the rate, only the Jacobian uses its derivative."""
    import warp as wp
    from DARCY_WARP_PACKAGE.physics.mvr_device import _drain
    from DARCY_WARP_PACKAGE._rust.dispatch import launch

    if lake_device.startswith("vulkan"):
        pytest.skip("Warp kernel test")
    rises = np.array([-.1, .02, .11, .24, .26, .4])
    cells = np.repeat(np.arange(rises.size, dtype=np.int32), 3)
    depths = np.tile([-.25, .25, 0.], rises.size)
    values = np.column_stack((np.full(len(cells), 4.), np.zeros(len(cells)), depths))
    rows = wp.array(cells, dtype=int, device=lake_device)
    data = wp.array(values, dtype=wp.vec3d, device=lake_device)
    conductance = wp.empty(len(cells), dtype=wp.float64, device=lake_device)
    extra = wp.zeros(rises.size, dtype=wp.vec4d, device=lake_device)
    head = wp.array(rises, dtype=wp.float64, device=lake_device)
    launch(_drain, dim=len(cells), device=lake_device, inputs=[head, rows, data, conductance, extra])

    def rates(h):
        wet = np.maximum(h, 0.)
        x = np.minimum(wet / .25, 1.)
        return 4. * np.column_stack((wet * x, wet * x**2 * (2. - x), wet))

    actual = conductance.numpy().reshape(-1, 3)
    np.testing.assert_allclose(actual * np.maximum(rises[:, None], 0.), rates(rises))
    eps = 1.e-6
    fd = (rates(rises + eps) - rates(rises - eps)).sum(axis=1) / (2 * eps)
    correction = extra.numpy()
    np.testing.assert_equal(correction[:, [0, 2, 3]], 0.)
    np.testing.assert_allclose(actual.sum(axis=1) * (rises > 0.) + correction[:, 1], fd, atol=1.e-8)


@pytest.mark.parametrize("relative", [None, 1.e-9])
def test_default_profile_on_prepared_forward_run(lake_device, native_module, uzf_lak_ts6_ws, tmp_path, relative):
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
    from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup
    from DARCY_WARP_PACKAGE.solvers.flow_profiles import forward_controls

    setup = tmp_path / "forward.dw"
    prepare_mf6_setup(model_directory=uzf_lak_ts6_ws, setup_file=setup)
    overrides = {} if relative is None else {"npf_final_relative_tolerance": relative}
    expected = forward_controls(overrides=overrides)
    assert expected.name == "jrel"
    for backend, device in (("rust", "cpu"), ("warp", lake_device)):
        run = run_mf6_model(setup, tmp_path / backend, backend=backend, device=device, verbose=False,
                            acceptance_mode="independent", detailed_diagnostics=True, solver_options=overrides)
        assert run["convergence_mode"] == "jrel"
        assert run["resolved_solver_controls"]["forward_profile"] == vars(expected)
        assert len(run["steps"]) > 1
        for step in run["steps"]:
            assert step["converged"]
            assert step["npf_layout"] == "packed"
            assert step["multigrid_cycle"] == "v"
            settings = step["effective_solver_settings"]
            target = expected.forcing(step["transient"])
            if backend == "rust":
                assert settings["npf_final_relative_tolerance"] == expected.relative
                assert settings["npf_final_head_tolerance_m"] == expected.head
                assert settings["npf_final_physical_tolerance"] == expected.absolute
                assert settings["linear_tolerance"] == target
                assert settings["sensitivity_linear_tolerance"] == 1.e-10
            else:
                limits = settings["convergence"]
                assert limits["relative_cell_imbalance"] == expected.relative
                assert limits["head_equivalent_rms_m"] == expected.head
                assert limits["physical_rms_m3_day"] == expected.absolute
                if device.startswith("vulkan"):
                    assert settings["routed_flow"] == list(expected.worker_values())
                    assert settings["linear_tolerance"] == target
                else:
                    assert settings["nonlinear"]["inner_forcing"] == target


def test_device_wave_planes_and_snapshot(lake_device):
    if lake_device.startswith("vulkan"):
        pytest.skip("Warp wave planes require a Warp device")
    from types import SimpleNamespace

    import warp as wp

    from DARCY_WARP_PACKAGE.physics.uzf6 import (
        Uzf6Forcing,
        Uzf6Static,
        _initial_waves,
        _trial_waves,
    )
    from DARCY_WARP_PACKAGE.physics.uzf6_device import DeviceUzf

    static = Uzf6Static.create(
        cell=[1, 0, 2],
        landflag=[0, 1, 1],
        below=[-1, 0, -1],
        area=400.0,
        top=[8.0, 14.0, 14.0],
        bot=[2.0, 8.0, 8.0],
        vks=0.8,
        thtr=0.08,
        thts=0.35,
        thti=0.24,
        eps=5.0,
        surfdep=0.4,
        ntrailwaves=7,
        nwavesets=40,
    )
    case = SimpleNamespace(active=np.ones(3), fixed=np.zeros(3))
    state = _initial_waves(static, np.array([9.0, 4.0, 11.0]))
    previous = None
    head = wp.array(np.array([7.0, 6.0, 12.0]), dtype=wp.float64, device=lake_device)
    cells = wp.zeros(3, dtype=wp.vec4d, device=lake_device)
    for k in range(12):
        if k == 5:
            static.vks[1] *= 0.75
        st, start = _trial_waves(static, state)
        forcing = Uzf6Forcing.create(
            n=3,
            finf=[0.12, 0.001, 0.25][k % 3],
            pet=0.006,
            extdp=9.0,
            extwc=0.12,
            ietflag=1,
            igwetflag=1,
            iseepflag=1,
            dt=0.5 + 0.2 * k,
        )
        package = Uzf6Package(st, forcing, start)
        column = DeviceUzf(package, case, lake_device, previous)
        if previous is not None:
            assert (column.data.soil.ptr == previous.data.soil.ptr) == (k != 5)
            assert column.data.old.ptr == state.waves.ptr
            assert column.data.scratch.ptr != state.waves.ptr
            before = state.snapshot()
            column.evaluate(wp.zeros_like(head), cells, trial=True)
            after = state.snapshot()
            for key, values in vars(before).items():
                np.testing.assert_array_equal(values, getattr(after, key))
        ref = evaluate_uzf(st, forcing, start, head.numpy())
        state, fields = column.endpoint(head, cells, resident=True)
        snapshot = state.snapshot()
        np.testing.assert_array_equal(snapshot.th[:, 0], st.thtr)
        np.testing.assert_array_equal(snapshot.nwav, ref.next_state.nwav)
        for key in ("recharge", "storage_volume", "qsto", "uzet"):
            np.testing.assert_allclose(
                fields["uzf_" + key], getattr(ref, key), atol=1.0e-9
            )
        for key in ("dp", "th", "fl", "sp"):
            for i, count in enumerate(snapshot.nwav):
                np.testing.assert_allclose(
                    getattr(snapshot, key)[i, 1 : count + 1],
                    getattr(ref.next_state, key)[i, 1 : count + 1],
                    atol=1.0e-9,
                )
        previous = column


@pytest.mark.parametrize("with_mover", [False, True])
def test_device_resident_restart(
    lake_device, uzf_lak_ts6_ws, tmp_path, monkeypatch, with_mover
):
    """Lose an unpublished batch and recover the committed UZF and lake history."""
    if not lake_device.startswith(("cuda", "vulkan")):
        pytest.skip("Requires a resident groundwater device")
    _check_batched_restart("warp", lake_device, uzf_lak_ts6_ws, tmp_path, monkeypatch, with_mover)


@pytest.mark.parametrize("with_mover", [False, True])
def test_rust_batched_restart(native_module, uzf_lak_ts6_ws, tmp_path, monkeypatch, with_mover):
    _check_batched_restart("rust", "cpu", uzf_lak_ts6_ws, tmp_path, monkeypatch, with_mover)


def _check_batched_restart(backend, lake_device, uzf_lak_ts6_ws, tmp_path, monkeypatch, with_mover):
    from DARCY_WARP_PACKAGE.mf6_checkpoint import RunCheckpoint
    from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
    from DARCY_WARP_PACKAGE.mf6_setup import prepare_mf6_setup

    setup = tmp_path / "resident.dw"
    source = (
        _mover_workspace(tmp_path / "rights", storage=False)
        if with_mover
        else uzf_lak_ts6_ws
    )
    prepare_mf6_setup(model_directory=source, setup_file=setup)
    options = dict(
        backend=backend,
        resident_history=True,
        device=lake_device,
        verbose=False,
        detailed_diagnostics=True,
        checkpoint_interval=2,
        acceptance_mode="device",
        precision="float64",
    )
    full = tmp_path / "full"
    dest = tmp_path / "recover"
    uninterrupted = run_mf6_model(setup, full, **options)
    original = RunCheckpoint.save_batch

    def interrupt(self, **kwargs):
        if kwargs["records"][-1]["kper"] > 1:
            raise InterruptedError("Unpublished batch")
        original(self, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpoint, "save_batch", interrupt)
        with pytest.raises(InterruptedError):
            run_mf6_model(setup, dest, **options)
    resumed = run_mf6_model(setup, dest, resume=True, **options)
    assert len(resumed["steps"]) == (8 if with_mover else 7)
    for step, ref in zip(resumed["steps"], uninterrupted["steps"], strict=True):
        assert step["converged"]
        if with_mover:
            amounts = [2.5, 2.5, 0.0, 2.0, 1.0, 2.0] if step["kper"] == 1 else [1.0]
            np.testing.assert_array_equal(step["mvr_rates"], amounts)
            np.testing.assert_array_equal(ref["mvr_rates"], amounts)
        for key in (
            "uzf_next_wcold",
            "uzf_storage_volume",
            "uzf_qsto",
            "uzf_recharge",
            "uzf_uzet",
            "lak_volume",
            "lak_next_stage",
            "lak_outflow_gw",
            "lak_qsto",
        ):
            np.testing.assert_allclose(step[key], ref[key], rtol=1.0e-10, atol=1.0e-9)
    for x, y in zip(
        _head_map(resumed["head_file"]).values(),
        _head_map(uninterrupted["head_file"]).values(),
        strict=True,
    ):
        np.testing.assert_allclose(x, y, rtol=0.0, atol=1.0e-9)
    with (
        np.load(full / "darcywarp_checkpoint.npz") as ref,
        np.load(dest / "darcywarp_checkpoint.npz") as got,
    ):
        for key in ref.files:
            if key.startswith(("uzf_", "lak_")):
                a, b = got[key], ref[key]
                if key in ("uzf_0_dp", "uzf_0_th", "uzf_0_fl", "uzf_0_sp"):
                    live = np.arange(a.shape[1]) <= ref["uzf_0_nwav"][:, None]
                    a, b = a[live], b[live]
                np.testing.assert_allclose(a, b, rtol=1.0e-10, atol=1.0e-9)
