# SPDX-License-Identifier: AGPL-3.0-only
"""Replay all 32 fixed-budget fits in isolated MF6 workspaces.

Optionally compare a second backend and isolate MAXIMUM_DEPTH_CHANGE on
the same fitted models. No forecasts from other configurations are reused.
"""

import argparse
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from freyberg.design import HDS, Design, heads
from freyberg.sketch import ROOT
from freyberg.validation import scores

LIMIT_M = 1.0e-4


def compare(sims, mean, bounds):
    diff = abs(np.quantile(sims, [0.1, 0.9], axis=0) - bounds)
    mean_diff = abs(sims.mean(0) - mean)
    return {
        "max_mean_difference_m": float(mean_diff.max()),
        "max_interval_difference_m": float(diff.max()),
        "max_initial_interval_difference_m": float(diff[:, 0].max()),
        "max_held_out_interval_difference_m": float(diff[:, 7:].max()),
        "all_periods_pass": bool(max(diff.max(), mean_diff.max()) < LIMIT_M),
        "held_out_pass": bool(max(diff[:, 7:].max(), mean_diff[7:].max()) < LIMIT_M),
    }


def draws(folder):
    rows = []
    for i in range(12, 44):
        with np.load(folder / f"fit_10_{i}.npz") as f:
            rows.append((f["z"][0], f["z"][8], f["cost"][8], f["evals"][8]))
    return [np.stack(x) for x in zip(*rows, strict=True)]


def simulate(d, z, directory, depth=None, tight=False):
    d.folder = Path(directory)
    shutil.copytree("model", d.folder, dirs_exist_ok=True)
    if depth is not None:
        path = d.folder / "freyberg6.sfr"
        text, n = re.subn(
            r"(MAXIMUM_DEPTH_CHANGE\s+)\S+",
            lambda m: m[1] + str(depth),
            path.read_text(),
            flags=re.IGNORECASE,
        )
        assert n == 1
        path.write_text(text)
    if tight:
        path = d.folder / "freyberg6.ims"
        text = path.read_text()
        for key, value in {
            "OUTER_DVCLOSE": "1e-10",
            "INNER_DVCLOSE": "1e-11",
            "INNER_RCLOSE": "1e-8",
            "OUTER_MAXIMUM": "300",
            "INNER_MAXIMUM": "300",
        }.items():
            text, n = re.subn(
                r"(" + key + r"\s+)\S+",
                lambda m, value=value: m[1] + value,
                text,
                flags=re.IGNORECASE,
            )
            assert n == 1
        path.write_text(text)
    return np.stack([d.forward(v) for v in z])


def forecast(paired=None, output=None, gate="all"):
    if gate == "paired" and not paired:
        raise ValueError("Paired qualification needs a second fit directory")
    d = Design("model")
    truth = heads(Path("model") / HDS)[:, d.active]
    start, z, cost, evals = draws(Path("."))
    if paired:
        initial, second, values, calls = draws(Path(paired))
        np.testing.assert_array_equal(initial, start)
    with TemporaryDirectory(dir=".") as work:
        sims = simulate(d, z, work)
        metrics = scores(d, truth, np.stack([d.properties(x) for x in z]), sims, 10)
        with np.load(ROOT / "workflow" / "fits.npz") as reference:
            metrics["archive"] = compare(
                sims, reference["RML_10_mean"], reference["RML_10_bounds"]
            )
        if paired:
            metrics.update(
                max_fit_relative_norm=float(
                    (
                        np.linalg.norm(z - second, axis=1)
                        / np.linalg.norm(second, axis=1)
                    ).max()
                ),
                max_relative_cost=float(np.max(abs(cost - values) / values)),
                same_evaluations=bool(np.array_equal(evals, calls)),
            )
            ref = simulate(d, second, work)
            metrics["paired_default"] = compare(
                sims, ref.mean(0), np.quantile(ref, [0.1, 0.9], axis=0)
            )
            left = simulate(d, z, work, 1.0e-10)
            right = simulate(d, second, work, 1.0e-10)
            metrics["paired_depth_1e-10"] = compare(
                left, right.mean(0), np.quantile(right, [0.1, 0.9], axis=0)
            )
            metrics["paired_depth_1e-10"]["max_draw_difference_m"] = float(
                abs(left - right).max()
            )
            left = simulate(d, z, work, 1.0e-10, True)
            right = simulate(d, second, work, 1.0e-10, True)
            metrics["paired_tight"] = compare(
                left, right.mean(0), np.quantile(right, [0.1, 0.9], axis=0)
            )
            metrics["paired_tight"]["max_draw_difference_m"] = float(
                abs(left - right).max()
            )
    text = json.dumps(metrics, indent=2, default=float)
    if output:
        Path(output).write_text(text + "\n")
    print(text, flush=True)
    # Keep all failures visible, including the original archive and the
    # control with just the depth tolerance changed.
    misses = [
        name
        for name in ("archive", "paired_default", "paired_depth_1e-10", "paired_tight")
        if name in metrics and not metrics[name]["all_periods_pass"]
    ]
    if misses:
        print("0.1 mm all-period failures in", ", ".join(misses), flush=True)
    if gate == "all" and misses:
        raise AssertionError("An all-period interval or mean exceeds 0.1 mm")
    if paired:
        assert metrics["max_fit_relative_norm"] < 1.0e-5
        assert metrics["max_relative_cost"] < 1.0e-5
        assert metrics["paired_tight"]["all_periods_pass"]
        assert metrics["paired_tight"]["max_draw_difference_m"] < 1.0e-6
        assert metrics["paired_default"]["held_out_pass"]
        assert metrics["archive"]["held_out_pass"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--paired")
    p.add_argument("--output")
    p.add_argument("--gate", choices=("all", "paired"), default="all")
    forecast(**vars(p.parse_args()))
