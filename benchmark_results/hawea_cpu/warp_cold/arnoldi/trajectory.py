# SPDX-License-Identifier: AGPL-3.0-or-later
"""Save and verify complete Hāwea trajectories relative to the existing FP64 archive."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "packed_cpu"))
from verify import archive, read, require, steps

ROOT = archive.RESULTS
N, R = archive.NHEAD, archive.NRATE
INDEX = read(ROOT / "states/index.json")
KEYS = archive._steps(ROOT)


def decode(base, path, checksum):
    if checksum is None:
        return base
    require(archive._hash(path) == checksum, ("State delta", path))
    with np.load(path) as file:
        shuffled = np.ascontiguousarray(file["delta"].transpose(1, 2, 0))
        diff = shuffled.view("<u8").reshape(base.shape)
    return base + diff


def blocks(results, name, raw=None):
    """Pack an optional fresh run or reconstruct it, including inactive holes via the mask."""
    # Independent acceptance must reproduce the exact same state at every step.
    source = results / ("after" if name == "checked" else name)
    packing = raw is not None and name != "checked"
    if packing:
        (source / "states").mkdir()
        checksums = {}
    else:
        checksums = read(source / "states/index.json")
    for chunk in INDEX["chunks"]:
        filename = chunk["file"]
        path = source / "states" / filename
        start = chunk["start"]
        _, archived = next(archive._decode(ROOT, chunk, ["after"]))
        base = archived.view("<u8")
        if raw is not None:
            actual = archive._raw(raw, KEYS[start : start + len(base)])
            if packing:
                # Unsigned subtraction, byte shuffling and DEFLATE are reversible.
                # No rounding of head or flux values. Exact copies cost no space.
                checksums[filename] = None
                if not np.array_equal(base, actual):
                    diff = (actual - base).view("u1").reshape(*base.shape, 8)
                    np.savez_compressed(path, delta=diff.transpose(2, 0, 1).copy())
                    checksums[filename] = archive._hash(path)
        restored = decode(base, path, checksums[filename])
        if raw is not None:
            require(
                np.array_equal(actual, restored), ("Nonidentical state", name, filename)
            )
        yield start, restored.view("<f8"), archived
    if packing:
        archive._write(source / "states/index.json", checksums)


def error_stats(errors):
    hh, peak, flips, qq, qpeak, net = np.array(errors).T
    return {
        "vectors": len(hh),
        "head_values": len(hh) * N,
        "reach_values": len(hh) * R,
        "head_rms_m": float(np.sqrt(hh.sum() / (N * len(hh)))),
        "head_max_m": float(peak.max()),
        "wet_dry_disagreements": int(flips.sum()),
        "reach_rms_m3_d": float(np.sqrt(qq.sum() / (R * len(hh)))),
        "reach_max_m3_d": float(qpeak.max()),
        "max_abs_net_difference_m3_d": float(net.max()),
    }


def difference(head, rate, ref_head, ref_rate, bottom, convertible):
    dh, dq = head - ref_head, rate - ref_rate
    flips = convertible & ((head <= bottom) != (ref_head <= bottom))
    return (
        np.sum(dh * dh),
        abs(dh).max(),
        flips.sum(),
        np.sum(dq * dq),
        abs(dq).max(),
        abs(dq.sum()),
    )


def verify_trajectory(results, name, raw=None):
    folder = results / name
    reference = {key: vals for key, *vals in archive._reference(ROOT, INDEX)}
    mask = archive._mask(ROOT, INDEX)
    if raw is not None:
        np.testing.assert_array_equal(np.load(raw / "active.npy"), mask)
    rows = steps(folder / "steps.csv.gz")
    require(len(rows) == len(KEYS), "Missing steps")
    digests = [hashlib.sha256(), hashlib.sha256()]
    prefix = [hashlib.sha256(), hashlib.sha256()]
    observed, snapshots, all_steps = [], [], []
    for start, block, baseline in blocks(results, name, raw):
        require(np.isfinite(block).all(), ("Nonfinite state", name, start))
        for j, (values, saved) in enumerate(zip(block, baseline, strict=True)):
            i = start + j
            p, s = KEYS[i]
            head, rate = values[:N], values[N:]
            for h, h20, vector in zip(digests, prefix, (head, rate), strict=True):
                h.update(vector.tobytes())
                if p <= 20:
                    h20.update(vector.tobytes())
            require(
                rate.sum() == float(rows[i]["net_exchange"]), (p, s, "stream exchange")
            )
            if (p, s) in reference:
                observed.append(difference(head, rate, *reference[p, s]))
            # MF6 bottoms and convertible cell flags are time independent.
            bottom, convertible = reference[0, 0][2:]
            delta = difference(head, rate, saved[:N], saved[N:], bottom, convertible)
            all_steps.append(delta)
            for label, step in (("p", 4 if p else 0), ("end", 6 if p else 0)):
                if s == step:
                    snapshots.append(delta)
                    if raw is not None:
                        require(
                            np.load(raw / f"{label}{p:03}.npy").tobytes()
                            == head.tobytes(),
                            ("Head output", name, p, s, label),
                        )
    require(
        (len(all_steps), len(snapshots), len(observed)) == (1807, 518, 259),
        "Missing states",
    )
    data = {
        "sha256": {
            "active_heads": digests[0].hexdigest(),
            "signed_reach_exchange": digests[1].hexdigest(),
        },
        "first_20_periods_sha256": [h.hexdigest() for h in prefix],
        "vs_mf6": error_stats(observed),
        "snapshots_vs_archive": error_stats(snapshots),
        "all_vs_archive": error_stats(all_steps),
    }
    if raw is not None:
        archive._write(folder / "trajectory.json", data)
    else:
        saved = read(folder / "trajectory.json")
        for field in ("sha256", "first_20_periods_sha256"):
            require(data[field] == saved[field], ("Digest mismatch", name, field))
        for field in ("vs_mf6", "snapshots_vs_archive", "all_vs_archive"):
            for key, value in data[field].items():
                np.testing.assert_allclose(
                    value, saved[field][key], rtol=1.0e-12, atol=0.0
                )
    return data


def load_step(period, step, results=HERE / "results", name="after"):
    """Return active mask, active heads and 419 signed reach exchanges."""
    i = KEYS.index((period, step))
    source = results / ("after" if name == "checked" else name) / "states"
    chunk = next(
        c for c in INDEX["chunks"] if c["start"] <= i < c["start"] + c["count"]
    )
    _, base = next(archive._decode(ROOT, chunk, ["after"]))
    path = source / chunk["file"]
    block = decode(base.view("<u8"), path, read(source / "index.json")[path.name])
    row = block.view("<f8")[i - chunk["start"]]
    return archive._mask(ROOT, INDEX), row[:N].copy(), row[N:].copy()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=["before", "after", "checked"])
    cli.add_argument("--results", type=Path, default=HERE / "results")
    cli.add_argument(
        "--raw", type=Path, help="Pack this fresh driver output, then check its bits"
    )
    args = cli.parse_args()
    print(verify_trajectory(args.results, args.name, args.raw))
