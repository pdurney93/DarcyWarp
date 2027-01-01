"""Generate a tiled transient aquifer with UZF on half the sites and one lake."""

import argparse
from pathlib import Path

from flopy import mf6


def generate(target, cells):
    """Generate identical stock and prepared inputs with every endpoint saved."""
    width = {1000: 50, 10000: 100, 100000: 400, 1000000: 1000}[cells]
    height = cells // width
    contacts = min(2000, cells // 100)
    count = cells // 2
    sim = mf6.MFSimulation(sim_name="regional", sim_ws=target)
    mf6.ModflowTdis(
        sim,
        nper=3,
        time_units="DAYS",
        perioddata=[(1.0, 1, 1.0), (2.0, 2, 1.5), (5.0, 2, 1.25)],
    )
    mf6.ModflowIms(
        sim,
        complexity="COMPLEX",
        outer_dvclose=1.0e-8,
        inner_dvclose=1.0e-10,
        rcloserecord=[1.0e-6, "strict"],
        outer_maximum=500,
        inner_maximum=500,
    )
    gwf = mf6.ModflowGwf(sim, modelname="regional", newtonoptions=True)
    mf6.ModflowGwfdis(
        gwf,
        nlay=1,
        nrow=height,
        ncol=width,
        delr=50.0,
        delc=50.0,
        top=12.0,
        botm=0.0,
        length_units="METERS",
    )
    mf6.ModflowGwfic(gwf, strt=9.0)
    mf6.ModflowGwfnpf(gwf, icelltype=1, k=3.0, k33=0.5)
    mf6.ModflowGwfsto(gwf, iconvert=1, ss=1.0e-5, sy=0.2, transient={0: True})
    mf6.ModflowGwfghb(
        gwf,
        stress_period_data={
            0: [
                ((0, i, j), 9.0 + 0.1 * (i % 5), 20.0)
                for i in range(height)
                for j in range(0, width, 10)
            ]
        },
    )
    mf6.ModflowGwflak(
        gwf,
        nlakes=1,
        noutlets=0,
        ntables=0,
        packagedata=[(0, 12.5, contacts)],
        surfdep=0.2,
        connectiondata=[
            (
                0,
                k,
                (0, 2 * (k // width), k % width),
                "VERTICAL",
                0.002,
                0.0,
                0.0,
                0.0,
                0.0,
            )
            for k in range(contacts)
        ],
        perioddata={
            0: [(0, "RAINFALL", 0.001)],
            1: [(0, "RAINFALL", 0.01)],
            2: [(0, "RAINFALL", 0.0)],
        },
        save_flows=True,
        budget_filerecord="regional.lak.bud",
        stage_filerecord="regional.lak.stage",
    )
    mf6.ModflowGwfoc(
        gwf,
        head_filerecord="stock.hds",
        budget_filerecord="stock.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    sim.write_simulation(silent=True)
    # Stream large text blocks to disk so the generator itself never needs
    # to retain a million Python objects for the soil input.
    path = target / "regional.nam"
    text = path.read_text()
    end = text.lower().index("end packages")
    path.write_text(text[:end] + "  UZF6 regional.uzf uzf\n" + text[end:])
    with (target / "regional.uzf").open("w") as f:
        f.write(f"""BEGIN options
 SAVE_FLOWS
 WATER_CONTENT FILEOUT regional.uzf.wc
 BUDGET FILEOUT regional.uzf.bud
END options
BEGIN dimensions
 NUZFCELLS {count}
 NTRAILWAVES 4
 NWAVESETS 12
END dimensions
BEGIN packagedata
""")
        for k in range(count):
            f.write(
                f"{k + 1} 1 {2 * (k // width) + 2} {k % width + 1} 1 0 .25 .4 .08 .35 .16 4\n"
            )
        f.write("END packagedata\n")
        for period, rate in enumerate((0.002, 0.015, 0.0001), start=1):
            f.write(f"BEGIN period {period}\n")
            for k in range(count):
                f.write(f"{k + 1} {rate} 0 0 0 0 0 0\n")
            f.write("END period\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("cells", type=int, choices=(1000, 10000, 100000, 1000000))
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=False)
    generate(args.target, args.cells)


if __name__ == "__main__":
    main()
