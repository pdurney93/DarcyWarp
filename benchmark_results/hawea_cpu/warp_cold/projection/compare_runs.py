# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recheck both orders on each host and draw the measured times and CPU traces."""
import csv
import itertools
import math
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from audit import audit, read, require

HERE = Path(__file__).resolve().parent
VERSIONS = ("baseline", "after")
COLORS = {"baseline": "#516984", "after": "#047763"}
DISPLAY = {"baseline": "Baseline", "after": "Updated"}


def trace(path):
    """Plot intervals of at least 0.95 s. The summary includes the final fraction too."""
    ticks = read(path / "process.json")["ticks_per_s"]
    with (path / "vcpu.csv").open() as f:
        rows = list(csv.DictReader(f))
    times, percent = [], []
    for first, last in itertools.pairwise(rows):
        t = float(last["elapsed_s"])
        dt = t - float(first["elapsed_s"])
        if dt >= .95:
            times.append(t)
            percent.append(100 * (int(last["steal"]) - int(first["steal"])) / (ticks*dt))
    return times, percent


def host(path, order):
    model = read(path / "pre.json")["model"]
    runs = []
    for folder, sequence in ((path, order), (path / "repeat", order[::-1])):
        report = audit(folder)
        require(report == read(folder / "summary.json"), (folder, "summary mismatch"))
        require(read(folder / "pre.json")["model"] == model, "Mismatched comparison host")
        for name in sequence:
            runs.append((name, report[name], trace(folder / name)))
    avg = {}
    print(model)
    for field in ("wall_s", "graph_cpu_s", "steal_s"):
        before, after = avg[field] = [
            mean(data[field] for version, data, _ in runs if version == name)
            for name in VERSIONS
        ]
        print(field, before, after, "reduction (%)", 100*(1-after/before) if before else "n/a")
    if (path / "rust").exists():
        seconds = read(path / "summary.json")["rust"]["driver_s"]
        print("Rust (s)", seconds, "Updated Warp / Rust", avg["wall_s"][1]/seconds)
    return model.removesuffix(" 80-Core Processor").replace("(R)", ""), runs


def plot():
    hosts = [host(HERE / "results", VERSIONS), host(HERE / "control", VERSIONS[::-1])]
    maximum = max(d["wall_s"] for _, runs in hosts for _, d, _ in runs)
    steal = max(max(p) for _, runs in hosts for _, _, (_, p) in runs)
    limit = max(10, 10*math.ceil(steal/10))
    xmax = 50*math.ceil((maximum+5)/50)
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "hawea", "font.size": 10,
                         "text.color": "#20354e", "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(11, 6.5), facecolor="white")
    fig.text(.025, .94, "Hāwea  /  Complete Warp CPU simulations", weight="bold", size=18)
    fig.text(.025, .892, "Single worker   ·   1,807 steps   ·   419 reaches   ·   Runs shown in execution order on each host", size=11)
    for x, text in ((.16, "Simulation wall time"), (.57, "vCPU steal during the process")):
        fig.text(x, .822, text, size=11, weight="bold")
    fig.text(.974, .822, "Steal time", ha="right", size=11, weight="bold")
    for j, (model, runs) in enumerate(hosts):
        top = .75 - .36*j
        fig.text(.025, top+.01, model, weight="bold", size=11)
        for i, (name, d, (xx, yy)) in enumerate(runs):
            y = top - .061*(i+1)
            color = COLORS[name]
            fig.text(.025, y+.021, f"{i+1}   {DISPLAY[name]}", va="center", color=color, weight="bold")
            wall = fig.add_axes([.16, y, .306, .042])
            wall.set_xlim(0, xmax)
            wall.set_ylim(0, 1)
            wall.barh(.5, xmax, height=.62, color="#eaf0f3")
            wall.barh(.5, d["wall_s"], height=.62, color=color)
            fig.text(.55, y+.021, f"{d['wall_s']:.2f} s", va="center", ha="right", color=color)
            cpu = fig.add_axes([.57, y, .316, .042])
            cpu.set_xlim(0, xmax)
            cpu.set_ylim(-.05*limit, limit)
            cpu.set_facecolor("#f3f6f8")
            cpu.fill_between(xx, yy, 0, color="#eca868", alpha=.65)
            cpu.plot(xx, yy, color="#a1440b", lw=.8)
            fig.text(.974, y+.021, f"{d['steal_s']:.2f} s", ha="right", va="center")
            for ax in (wall, cpu):
                ax.spines[:].set_visible(False)
                ax.set_yticks([])
                ax.set_xticks([0, xmax/2, xmax], ["0", f"{xmax//2}", f"{xmax} s"])
                ax.tick_params(axis="x", length=0, pad=2, labelbottom=i==3, labelsize=8, colors="#4f6479")
    fig.text(.025, .026, f"Steal traces share a 0–{limit}% scale. Process timing includes startup. No steal time was subtracted from the simulation timings.", size=9)
    svg = HERE / "contention.svg"
    fig.savefig(svg, metadata={"Date": None}, facecolor="white")
    # Matplotlib puts a space and a newline after every path coordinate.
    svg.write_text(svg.read_text().replace(" \n", " "))


if __name__ == "__main__":
    plot()
