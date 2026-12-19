# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare the 20-period inner forcing experiment with the saved cold run."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from verify import HERE, archive, read, require, steps

COUNT = 141


def measure(inputs, out):
    from benchmark_results.hawea_cpu.run_warp_v import WarpDarcySolver3D, run
    from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls

    original = WarpDarcySolver3D.solve

    def trial(solver, **kwargs):
        if kwargs.get("transient"):
            kwargs["npf_newton_controls"] = NPF662NewtonControls(
                inner_forcing=1e-5, reuse_trial_state=True
            )
        head, info = original(solver, **kwargs)
        require(
            all(
                v["converged"] and v["true_residual"] <= v["target"]
                for v in info["linear_history"]
            ),
            "Linear solve",
        )
        return head, info

    with patch.object(WarpDarcySolver3D, "solve", trial):
        run(inputs, out, "auto", 20, True, all_steps=True)


def load(results, source=None):
    """Return baseline and trial FP64 arrays, with reach columns following heads."""
    root = archive.RESULTS
    chunks = read(root / "states/index.json")["chunks"]
    base = np.concatenate(
        [
            next(archive._decode(root, c, ["after"]))[1]
            for c in chunks
            if c["start"] < COUNT
        ]
    )[:COUNT]
    if source:
        results.mkdir(exist_ok=False)
        raw = archive._raw(source, archive._steps(root)[:COUNT])
        # Store the bit differences by byte plane. Integer subtraction and
        # addition modulo 2^64 preserve the exact FP64 data, including zeros.
        bits = (raw - base.view("<u8")).ravel().view(np.uint8).reshape(-1, 8)
        np.savez_compressed(results / "delta.npz", planes=bits.T.copy())
        (results / "steps.csv.gz").write_bytes(
            gzip.compress((source / "steps.csv").read_bytes(), mtime=0)
        )
    with np.load(results / "delta.npz") as f:
        delta = f["planes"].T.copy().view("<u8").reshape(base.shape)
    state = (base.view("<u8") + delta).view("<f8")
    if source:
        require(np.array_equal(state.view("<u8"), raw), "Lossy round trip")
    return base, state


def compare(results, source):
    base, state = load(results, source)
    trial = steps(results / "steps.csv.gz")
    ref = steps(archive.RESULTS / "after.csv.gz")[:COUNT]
    require(len(trial) == COUNT and np.isfinite(state).all(), "Trial length or data")
    for row, old in zip(trial, ref, strict=True):
        require(
            (row["period"], row["step"]) == (old["period"], old["step"]), "Schedule"
        )
        require(
            float(row["inner_forcing"]) == 1e-5
            and row["independent_accepted"] == "True",
            "Trial control",
        )
        require(row["sparse_solves"] == row["linear_misses"] == "0", "Linear solve")
        require(
            float(row["head_residual_m"]) <= 1e-6
            and float(row["audit_imbalance"]) <= 2e-6,
            "Physical checks",
        )
    diff = state - base
    dh = diff[:, : archive.NHEAD]
    stats = {
        "steps_including_steady": COUNT,
        "sha256": hashlib.sha256(state.tobytes()).hexdigest(),
        "max_abs_head_change_mm": 1000 * abs(dh).max(),
        "rms_head_change_mm": 1000 * np.sqrt(np.mean(dh * dh)),
        "max_abs_reach_change_m3_day": abs(diff[:, archive.NHEAD :]).max(),
    }
    for name, rows in [("baseline", ref), ("trial", trial)]:
        stats[name] = {
            k: sum(int(r[k]) for r in rows) for k in ("newton", "fgmres", "backtracks")
        }
    if source:
        (results / "result.json").write_text(json.dumps(stats, indent=2) + "\n")
    else:
        expected = read(results / "result.json")
        np.testing.assert_allclose(
            stats["rms_head_change_mm"], expected["rms_head_change_mm"], rtol=1e-12
        )
        for k in stats.keys() - {"rms_head_change_mm"}:
            require(stats[k] == expected[k], k)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "forcing_trial")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--measure", type=Path, help="Directory containing model.dw")
    args = parser.parse_args()
    if args.measure:
        if not args.source or not __debug__:
            parser.error("Supply --source NEW_DIRECTORY with assertions enabled")
        measure(args.measure, args.source)
    compare(args.results, args.source)
