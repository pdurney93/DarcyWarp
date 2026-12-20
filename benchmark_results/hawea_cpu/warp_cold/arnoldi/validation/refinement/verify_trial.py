# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify the rejected trial and local differences between the complete archived runs."""

import sys
from pathlib import Path

import numpy as np

TRIAL = Path(__file__).resolve().parent
sys.path.insert(0, str(TRIAL.parents[1]))
from check import diagnostics
from trajectory import (
    HERE,
    INDEX,
    KEYS,
    ROOT,
    N,
    archive,
    blocks,
    read,
    require,
    verify_trajectory,
)


def compare():
    reference = {key: h for key, h, *_ in archive._reference(ROOT, INDEX)}
    _, _, _, bottom, convertible = next(archive._reference(ROOT, INDEX))
    cells = np.argwhere(archive._mask(ROOT, INDEX))
    previous = read(HERE / "results/before/trajectory.json")
    require(previous["all_vs_archive"]["head_max_m"] == 0.0, "Wrong baseline")
    trial = verify_trajectory(TRIAL, "after")
    require(trial["vs_mf6"]["wet_dry_disagreements"] > 0, "Unexpected trial outcome")
    large = []
    flips = []
    peaks = []
    optimized = blocks(HERE / "results", "after")
    alternative = blocks(TRIAL, "after")
    for (start, accepted, baseline), (other, test, _) in zip(
        optimized, alternative, strict=True
    ):
        require(start == other, "Chunk alignment")
        for j, (a, b, c) in enumerate(zip(baseline, accepted, test, strict=True)):
            key = KEYS[start + j]
            a, b, c = a[:N], b[:N], c[:N]
            delta = np.abs(a - b)
            outside = delta > 0.001
            if np.any(outside):
                wet = ~convertible | (b > bottom)
                large.append(
                    {
                        "key": key,
                        "count": int(outside.sum()),
                        "wet": int((wet & outside).sum()),
                        "max_mm": float(delta.max() * 1000),
                        "next_steps_max_mm": [],
                    }
                )
            if large and key[0] == large[-1]["key"][0] and key != large[-1]["key"]:
                large[-1]["next_steps_max_mm"].append(float(delta.max() * 1000))
            if key in reference:
                mf6 = reference[key]
                for i in np.flatnonzero(
                    convertible & ((mf6 <= bottom) != (c <= bottom))
                ):
                    flips.append(
                        {
                            "key": key,
                            "cell": cells[i].tolist(),
                            "bottom_m": float(bottom[i]),
                            "mf6_m": float(mf6[i]),
                            "previous_m": float(a[i]),
                            "optimized_m": float(b[i]),
                            "trial_m": float(c[i]),
                        }
                    )
                errors = [float(1000 * np.max(np.abs(v - mf6))) for v in (a, b, c)]
                if max(errors) > 5:
                    peaks.append(
                        {
                            "key": key,
                            "previous_mm": errors[0],
                            "optimized_mm": errors[1],
                            "trial_mm": errors[2],
                        }
                    )
    return {
        "optimized_differences_above_1mm": large,
        "rejected_wet_dry": flips,
        "peaks_over_5mm": peaks,
        "trial_diagnostics": diagnostics(TRIAL, "after"),
    }


if __name__ == "__main__":
    import json

    result = compare()
    print(json.dumps(result, indent=2))
