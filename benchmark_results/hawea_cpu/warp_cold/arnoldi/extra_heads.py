# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check period ends and every changed Newton count against additional MODFLOW output."""

import argparse
import contextlib
import csv
import gzip
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from trajectory import HERE, INDEX, KEYS, ROOT, archive, blocks, read, require, steps

sys.path.insert(0, str(HERE.parent / "column_sweeps"))
from pinned import measure

INPUTS = ["mfsim.nam"] + [
    "hawea." + ext
    for ext in [
        "dis",
        "ghb",
        "ic",
        "ims",
        "nam",
        "npf",
        "oc",
        "rch",
        "sfr",
        "sto",
        "tdis",
        "wel",
    ]
]


def schedules(production, trial):
    runs = {
        "before": production / "before",
        "unrefined": production / "after",
        "refined": trial / "after",
    }
    histories = [steps(path / "steps.csv.gz") for path in runs.values()]
    changed = set()
    for key, *comparisons in zip(KEYS, *histories, strict=True):
        if len({r["newton"] for r in comparisons}) > 1:
            changed.add(key)
    ends = {(p, 6 if p else 0) for p in range(259)}
    original = {(p, 4 if p else 0) for p in range(259)}
    return original, ends, changed


def simulate(model, out, cpu, scratch, selected):
    binary = Path(shutil.which("mf6")).resolve()
    out.mkdir(parents=True, exist_ok=False)
    hashes = {name: archive._hash(model / name) for name in INPUTS}
    with tempfile.TemporaryDirectory(dir=scratch) as d:
        work = Path(d)
        for name in INPUTS:
            shutil.copyfile(model / name, work / name)
        lines = []
        for line in (work / "hawea.oc").read_text().splitlines():
            match = re.match(r"BEGIN PERIOD (\d+)", line)
            if match:
                period = int(match.group(1)) - 1
            if line.strip().startswith("SAVE HEAD STEPS"):
                times = sorted(s + 1 for p, s in selected if p == period)
                line = " SAVE HEAD STEPS " + " ".join(map(str, times))
            lines.append(line)
        (work / "hawea.oc").write_text("\n".join(lines) + "\n")
        shutil.copyfile(work / "hawea.oc", out / "hawea.oc")
        with contextlib.chdir(work):
            proc = measure([binary], out, cpu, dict(os.environ, OMP_NUM_THREADS="1"))
        require(
            "Normal termination of simulation" in (out / "output.log").read_text(),
            "MF6 failed",
        )
        previous = read(ROOT / "result.json")["mf6_sha256"]
        budget = {
            k: archive._hash(work / k) for k in ("hawea.bud.csv", "hawea.sfr.bud")
        }
        require(all(previous[k] == v for k, v in budget.items()), "MF6 budgets changed")
        proc.update(
            input_hashes=hashes,
            mf6_sha256=archive._hash(binary),
            budgets=budget,
            output_sha256=archive._hash(work / "hawea.hds"),
        )
        archive._write(out / "process.json", proc)
        extract(work / "hawea.hds", out, selected)


def extract(path, out, selected):
    mask = archive._mask(ROOT, INDEX)
    nz, ny, nx = mask.shape
    dtype = np.dtype(
        [
            ("s", "<i4"),
            ("p", "<i4"),
            ("pertim", "<f8"),
            ("totim", "<f8"),
            ("text", "S16"),
            ("x", "<i4"),
            ("y", "<i4"),
            ("z", "<i4"),
            ("heads", "<f8", (ny, nx)),
        ]
    )
    data = np.memmap(path, dtype=dtype, mode="r").reshape(len(selected), nz)
    reference = {k: h for k, h, *_ in archive._reference(ROOT, INDEX)}
    extra = []
    for (p, s), row in zip(sorted(selected), data, strict=True):
        require(
            np.all(row["p"] == p + 1)
            and np.all(row["s"] == s + 1)
            and np.all(row["x"] == nx)
            and np.all(row["y"] == ny)
            and np.all(row["z"] == np.arange(1, nz + 1)),
            (p, s, "HDS header"),
        )
        heads = row["heads"][mask]
        require(np.isfinite(heads).all() and abs(heads).max() < 1.0e5, (p, s, "heads"))
        if (p, s) in reference:
            require(
                heads.tobytes() == reference[p, s].tobytes(), (p, s, "original heads")
            )
        else:
            extra.append(((p, s), heads))
    files = {}
    for start in range(0, len(extra), 60):
        keys, values = zip(*extra[start : start + 60], strict=True)
        path = out / f"additional_{start:03}.npz"
        np.savez_compressed(path, keys=np.array(keys), heads=np.array(values))
        files[path.name] = archive._hash(path)
    archive._write(out / "index.json", files)


def compare(production, trial, out, schedules):
    observed, ends, changed = schedules
    ref = {}
    for k, h, _, bottom, convertible in archive._reference(ROOT, INDEX):
        ref[k] = h
    for filename, digest in read(out / "index.json").items():
        require(archive._hash(out / filename) == digest, filename)
        with np.load(out / filename) as extra:
            for key, head in zip(extra["keys"], extra["heads"], strict=True):
                ref[tuple(key)] = head
    require(set(ref) == observed | ends | changed, "Wrong HDS schedule")
    summary = {}
    records = []
    for name, folder, source in [
        ("before", production, "before"),
        ("unrefined", production, "after"),
        ("refined", trial, "after"),
    ]:
        errors = {}
        for start, block, _ in blocks(folder, source):
            for key, row in zip(KEYS[start : start + len(block)], block, strict=True):
                if key not in ref:
                    continue
                head = row[: archive.NHEAD]
                delta = head - ref[key]
                flipped = convertible & ((head <= bottom) != (ref[key] <= bottom))
                errors[key] = (
                    np.sum(delta * delta),
                    abs(delta).max(),
                    int(flipped.sum()),
                )
                records.append((name, *key, int(key in changed), *errors[key]))
        summary[name] = {}
        for label, keys in [
            ("original", observed),
            ("ends", ends),
            ("all_518", sorted(observed) + sorted(ends)),
            ("changed_newton", changed),
            ("unique", set(ref)),
        ]:
            values = np.array([errors[k] for k in sorted(keys)])
            summary[name][label] = {
                "vectors": len(values),
                "head_values": len(values) * archive.NHEAD,
                "rms_mm": float(1000 * np.sqrt(values[:, 0].mean() / archive.NHEAD)),
                "max_mm": float(1000 * values[:, 1].max()),
                "wet_dry_disagreements": int(values[:, 2].sum()),
            }
    return summary, records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--model", type=Path, help="Run MF6 with the original input directory"
    )
    cli.add_argument("--scratch", type=Path, help="Temporary MF6 output filesystem")
    cli.add_argument("--cpu", type=int, default=3)
    cli.add_argument("--results", type=Path, default=HERE / "results")
    cli.add_argument("--trial", type=Path, default=HERE / "validation/refinement")
    cli.add_argument("--out", type=Path, default=HERE / "extra")
    args = cli.parse_args()
    groups = schedules(args.results, args.trial)
    if args.model:
        simulate(
            args.model.resolve(),
            args.out.resolve(),
            args.cpu,
            args.scratch,
            set.union(*groups),
        )
    metrics, rows = compare(args.results, args.trial, args.out, groups)
    if args.model:
        archive._write(args.out / "summary.json", metrics)
        with gzip.open(args.out / "comparisons.csv.gz", "wt") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                (
                    "version",
                    "period",
                    "step",
                    "newton_changed",
                    "sum_squared_m2",
                    "max_m",
                    "wet_dry",
                )
            )
            writer.writerows(rows)
    else:
        require(read(args.out / "summary.json") == metrics, "Summary mismatch")
        process = read(args.out / "process.json")
        original = read(ROOT / "result.json")["mf6_sha256"]
        for filename in ("hawea.sfr.bud", "hawea.bud.csv"):
            require(process["budgets"][filename] == original[filename], filename)
        with gzip.open(args.out / "comparisons.csv.gz", "rt") as f:
            stored = csv.reader(f)
            next(stored)
            for saved, row in zip(stored, rows, strict=True):
                require(saved[:4] == [str(x) for x in row[:4]], "Output keys")
                np.testing.assert_allclose(
                    np.array(saved[4:], float), row[4:], rtol=1.0e-12, atol=0.0
                )
    print(metrics)
