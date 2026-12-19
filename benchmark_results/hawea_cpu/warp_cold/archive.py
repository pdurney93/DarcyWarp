# SPDX-License-Identifier: AGPL-3.0-or-later
"""Save, read or restore the complete cold Hāwea trajectories without running a solver."""

import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
NHEAD = 32436
NRATE = 419
BASE = "after"


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path):
    return json.loads(path.read_text())


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def _steps(results):
    with gzip.open(results / "after.csv.gz", "rt") as f:
        steps = [(int(row["period"]), int(row["step"])) for row in csv.DictReader(f)]
    if len(steps) != 1807 or steps != sorted(set(steps)):
        raise ValueError("Incomplete or repeated step keys")
    return steps


def _raw(src, steps):
    data = np.empty((len(steps), NHEAD + NRATE), dtype="<f8")
    for row, (p, s) in zip(data, steps, strict=True):
        row[:NHEAD] = np.load(src / f"t{p:03}_{s}.npy")
        row[NHEAD:] = np.load(src / f"q{p:03}_{s}.npy")
    return data.view("<u8")


def pack(root, results=RESULTS):
    """Store consecutive FP64 bit patterns once, plus sparse corrections per run."""
    states = results / "states"
    states.mkdir(exist_ok=False)
    steps = _steps(results)
    runs = _read(results / "result.json")["runs"]
    representatives = {}
    aliases = {}
    for name in [BASE, *(r for r in runs if r != BASE)]:
        digest = runs[name]["sha256"]
        aliases[name] = representatives.setdefault(
            (digest["active_heads"], digest["signed_reach_exchange"]), name
        )
    np.save(states / "active.npy", np.load(root / BASE / "active.npy"))
    chunks = []
    for start in range(0, len(steps), 96):
        keys = steps[start : start + 96]
        raw = _raw(root / BASE, keys)
        # Reversible unsigned differences and byte shuffling improve DEFLATE
        # compression. No floating-point arithmetic or precision conversion.
        diff = raw.copy()
        diff[1:] -= raw[:-1]
        payload = {
            "bytes": diff.view("u1").reshape(*diff.shape, 8).transpose(2, 0, 1).copy()
        }
        for name in representatives.values():
            if name != BASE:
                other = _raw(root / name, keys)
                idx = np.flatnonzero(other != raw)
                payload[name + "_index"] = idx.astype("<u4")
                payload[name + "_bits"] = other.ravel()[idx]
        file = states / f"steps_{start:04}_{start + len(keys) - 1:04}.npz"
        np.savez_compressed(file, **payload)
        chunks.append(
            {
                "start": start,
                "count": len(keys),
                "file": file.name,
                "sha256": _hash(file),
            }
        )
        print(file.name, file.stat().st_size, flush=True)
    _write(
        states / "index.json",
        {
            "version": 1,
            "active_sha256": _hash(states / "active.npy"),
            "reference": {f.name: _hash(f) for f in sorted(results.glob("mf6_*.npz"))},
            "representatives": aliases,
            "chunks": chunks,
        },
    )


def _decode(results, chunk, names):
    path = results / "states" / chunk["file"]
    if _hash(path) != chunk["sha256"]:
        raise ValueError(f"Damaged archive {path}")
    with np.load(path, allow_pickle=False) as archive:
        encoded = np.ascontiguousarray(archive["bytes"].transpose(1, 2, 0))
        bits = encoded.view("<u8").reshape(chunk["count"], NHEAD + NRATE)
        np.cumsum(bits, axis=0, out=bits)
        for name in names:
            array = bits
            if name != BASE:
                array = bits.copy()
                array.ravel()[archive[name + "_index"]] = archive[name + "_bits"]
            yield name, array.view("<f8")


def _reference(results, index, only=None):
    count = 0
    for file, checksum in index["reference"].items():
        if only is not None and file != f"mf6_{only // 65 * 65:03}.npz":
            continue
        if _hash(results / file) != checksum:
            raise ValueError(f"Damaged MODFLOW reference {file}")
        with np.load(results / file) as ref:
            bottom, convertible = ref["bottom"], ref["convertible"]
            for key, h, q in zip(ref["keys"], ref["heads"], ref["rates"], strict=True):
                count += 1
                yield tuple(key), h, q, bottom, convertible
    if only is None and count != 259:
        raise ValueError("Incomplete MODFLOW observations")


def load_step(period, step, run=BASE, results=RESULTS):
    """Return the active mask, active head vector and 419 signed reach exchanges."""
    index = _read(results / "states" / "index.json")
    if run == "mf6":
        for key, heads, rates, _, _ in _reference(results, index, only=period):
            if key == (period, step):
                return _mask(results, index), heads.copy(), rates.copy()
        raise ValueError("No MF6 observation at this step")
    name = index["representatives"][run]
    i = _steps(results).index((period, step))
    chunk = next(
        item
        for item in index["chunks"]
        if item["start"] <= i < item["start"] + item["count"]
    )
    _, data = next(_decode(results, chunk, [name]))
    row = data[i - chunk["start"]]
    return _mask(results, index), row[:NHEAD].copy(), row[NHEAD:].copy()


def _mask(results, index):
    path = results / "states" / "active.npy"
    if _hash(path) != index["active_sha256"]:
        raise ValueError("Active mask checksum mismatch")
    return np.load(path)


def _link(src, dst):
    # Repeated states are byte-identical. Keep extracted archives on a
    # single filesystem and treat shared arrays as read-only.
    os.link(src, dst)


def verify(results=RESULTS, restore=None):
    """Recompute all trajectory hashes and optionally recreate the comparison inputs."""
    index = _read(results / "states" / "index.json")
    aliases = index["representatives"]
    mask = _mask(results, index)
    report = _read(results / "result.json")
    runs = report["runs"]
    keys = _steps(results)
    reference = {key: (h, q, b, c) for key, h, q, b, c in _reference(results, index)}
    errors = {name: [] for name in set(aliases.values())}
    hasher = {
        name: (hashlib.sha256(), hashlib.sha256()) for name in set(aliases.values())
    }
    if restore is not None:
        restore.mkdir(parents=True, exist_ok=True)
        for name, run in runs.items():
            folder = restore / name
            folder.mkdir(exist_ok=False)
            np.save(folder / "active.npy", mask)
            _write(folder / "warp.json", run["solver"])
            _write(restore / (name + ".time.json"), run["process"])
            for suffix, path in (
                ("log", restore / (name + ".log")),
                ("csv", folder / "steps.csv"),
            ):
                path.write_bytes(
                    gzip.decompress((results / f"{name}.{suffix}.gz").read_bytes())
                )
    for chunk in index["chunks"]:
        start = chunk["start"]
        for name, data in _decode(results, chunk, hasher):
            heads, rates = data[:, :NHEAD], data[:, NHEAD:]
            for digest, block in zip(hasher[name], (heads, rates), strict=True):
                digest.update(block.tobytes())
            for i, (head, rate) in enumerate(
                zip(heads, rates, strict=True), start=start
            ):
                p, s = keys[i]
                if (p, s) in reference:
                    ref_head, ref_rate, bottom, convertible = reference[p, s]
                    dh, dq = head - ref_head, rate - ref_rate
                    flipped = convertible & ((head <= bottom) != (ref_head <= bottom))
                    errors[name].append(
                        (
                            np.sum(dh * dh),
                            abs(dh).max(),
                            flipped.sum(),
                            np.sum(dq * dq),
                            abs(dq).max(),
                        )
                    )
                if restore is None:
                    continue
                head_file = restore / name / f"t{p:03}_{s}.npy"
                np.save(head_file, head)
                np.save(restore / name / f"q{p:03}_{s}.npy", rate)
                if s == (4 if p else 0):
                    _link(head_file, restore / name / f"p{p:03}.npy")
                if s == (6 if p else 0):
                    _link(head_file, restore / name / f"end{p:03}.npy")
    for name, run in runs.items():
        source = aliases[name]
        h, q = hasher[source]
        if run["sha256"] != {
            "active_heads": h.hexdigest(),
            "signed_reach_exchange": q.hexdigest(),
        }:
            raise ValueError(f"Trajectory checksum mismatch for {name}")
        expected = report["comparisons"][name + "_vs_mf6"]
        hh, peak, flips, qq, qpeak = np.array(errors[source]).T
        if len(hh) != 259 or flips.sum() != expected["wet_dry_disagreements"]:
            raise ValueError(f"MODFLOW classification mismatch for {name}")
        np.testing.assert_allclose(
            [
                np.sqrt(hh.sum() / (NHEAD * 259)),
                peak.max(),
                np.sqrt(qq.sum() / (NRATE * 259)),
                qpeak.max(),
            ],
            [
                expected["head_rms_m"],
                expected["head_max_m"],
                expected["reach_rms_m3_d"],
                expected["reach_max_m3_d"],
            ],
            rtol=1.0e-12,
            atol=0.0,
        )
        if restore is not None and source != name:
            for f in (restore / source).glob("*.npy"):
                if f.name != "active.npy":
                    _link(f, restore / name / f.name)
        print(
            f"{name}  {len(keys)} verified steps  {run['solver']['elapsed_s']:.2f} s  "
            f"MF6 RMS {1000 * expected['head_rms_m']:.6f} mm  "
            f"{expected['wet_dry_disagreements']} wet/dry disagreements"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=RESULTS)
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--pack", type=Path, help="Directory with four measured runs")
    action.add_argument(
        "--restore", type=Path, help="Empty directory for extracted states and logs"
    )
    args = cli.parse_args()
    if args.pack:
        pack(args.pack, args.results)
    verify(args.results, args.restore)
