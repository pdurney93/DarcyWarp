# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare the steady CPU benchmark with native and strict MODFLOW 6 outputs."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import flopy
import numpy as np

from rust.bench_cpu import load
from rust.bench_mf6 import SETTINGS
from working_tests.run_2d_unconfined_warp_vs_mf6 import (
    Unconfined2DCase,
    _build_and_run_mf6,
)


def reference(data, path, closure, saved, scratch):
    tag = f"{path.stem}-{closure}"
    if saved is not None and (saved / tag).is_dir():
        source = load(saved / path.name)
        if not all(np.array_equal(data[k], source[k]) for k in data):
            raise ValueError(f"{tag} has different inputs")
        archive = saved / tag
        expected = np.load(saved / f"{tag}.npy", allow_pickle=False)
        timings = json.loads((saved / f"{tag}.json").read_text())
    else:
        archive = Path(scratch)
        case = Unconfined2DCase(
            nx=data["nx"],
            ny=data["ny"],
            dx=data["dx"],
            workspace=archive,
            active=data["active"],
            bc_mask=data["bc_mask"],
            bc_values=data["bc_values"],
            top=data["top"],
            bottom=data["bottom"],
            hydraulic_conductivity=data["k_field"],
            recharge=data["rhs_recharge"],
            initial_head=data["initial_head"],
            t_field_kind="ugly_t",
            t_field_seed=42,
        )
        timings = _build_and_run_mf6(
            case, ims_settings=SETTINGS[closure + "-extended"], full_precision=True
        )
        expected = timings["heads"]
    base = archive / "mf6" / "unconf2d_truth"
    with flopy.utils.HeadFile(str(base) + ".hds") as f:
        heads = f.get_data()[0]
    fixed = data["bc_mask"] != 0
    if (
        heads.shape != fixed.shape
        or not np.array_equal(expected, heads)
        or not np.isfinite(heads).all()
        or not np.array_equal(heads[fixed], data["bc_values"][fixed])
    ):
        raise ValueError(f"Invalid reference heads for {tag}")
    grid = flopy.mf6.utils.MfGrdFile(str(base) + ".dis.grb")
    src = np.repeat(np.arange(heads.size), np.diff(grid.ia))
    dst = grid.ja
    free = ~fixed
    keep = (src < dst) & (free.ravel()[src] | free.ravel()[dst])
    i, j = src[keep], dst[keep]
    count = (free[:, 1:] | free[:, :-1]).sum() + (free[1:] | free[:-1]).sum()
    if len(i) != count or set(np.unique(j - i)) != {1, heads.shape[1]}:
        raise ValueError("Unexpected MF6 grid connectivity")
    with flopy.utils.CellBudgetFile(str(base) + ".cbb", precision="double") as cbb:
        # FLOW-JA-FACE is positive into the row cell. Compare i -> j.
        flow = -cbb.get_data(text="FLOW-JA-FACE")[0].ravel()[keep]
    if not np.isfinite(flow).all() or not np.any(flow):
        raise ValueError(f"Invalid reference flows for {tag}")
    return heads, i, j, flow, float(timings["engine_time"])


def compare(directory, size, closure, saved):
    path = directory / f"{size}-42.npz"
    data = load(path)
    with TemporaryDirectory() as tmp:
        heads, i, j, flow, seconds = reference(data, path, closure, saved, tmp)
    by_digest = {}
    profiles = {}
    for line in (directory / f"{size}.jsonl").read_text().splitlines():
        row = json.loads(line)
        name, digest = row["profile"], row["head_sha256"]
        h = np.load(directory / f"{size}-{name}.npy", allow_pickle=False)
        if hashlib.sha256(h.tobytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected heads for {name}")
        if digest not in by_digest:
            t = (
                data["k_field"]
                * np.clip(h - data["bottom"], 0.1, data["top"] - data["bottom"])
            ).ravel()
            q = 2 * t[i] * t[j] / (t[i] + t[j]) * (h.ravel()[i] - h.ravel()[j])
            delta = q - flow
            error = h - heads
            rel = float(np.linalg.norm(delta) / np.linalg.norm(flow))
            maximum = float(np.abs(error).max())
            if closure == "strict" and not (rel < 1.0e-4 and maximum < 5.0e-4):
                raise ValueError(f"{size} {name} disagrees with strict MF6")
            by_digest[digest] = {
                "max_head_m": maximum,
                "rms_head_m": float(np.mean(error**2) ** 0.5),
                "flow_relative_l2": rel,
                "max_flow_m3_day": float(np.abs(delta).max()),
            }
        profiles[name] = by_digest[digest]
    if not profiles:
        raise ValueError(f"No benchmark records for {size}")
    return {
        "size": size,
        "closure": closure,
        "faces": len(i),
        "engine_s": seconds,
        "comparisons": profiles,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument(
        "--saved", type=Path, help="Previously saved MF6 input and output directory"
    )
    parser.add_argument("--sizes", nargs="+", type=int, default=[250, 500, 1000])
    args = parser.parse_args()
    results = []
    for n in args.sizes:
        for mode in ("native", "strict"):
            report = compare(args.directory, n, mode, args.saved)
            print(
                n,
                mode,
                report["faces"],
                "faces",
                report["comparisons"]["warp-fast"],
                flush=True,
            )
            results.append(report)
    (args.directory / "faces.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
