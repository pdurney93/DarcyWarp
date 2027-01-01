"""Compare two complete DarcyWarp surface runs, including live checkpoint waves."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import flopy
import numpy as np
from mf6_surface_compare import Errors


def compare(before, after):
    errors = Errors()
    steps = 0
    with ExitStack() as files:
        heads = []
        records = []
        for path in (before, after):
            field = flopy.utils.HeadFile(path / "darcywarp.hds", precision="double")
            files.callback(field.close)
            heads.append(field)
            records.append(files.enter_context((path / "darcywarp_steps.jsonl").open()))
        if heads[0].get_kstpkper() != heads[1].get_kstpkper():
            raise ValueError("Head output schedules differ")
        for key, old, new in zip(heads[0].get_kstpkper(), *records, strict=True):
            a, b = json.loads(old), json.loads(new)
            for record in (a, b):
                if (
                    not record["converged"]
                    or (record["kstp"] - 1, record["kper"] - 1) != key
                ):
                    raise ValueError("Unaccepted or mismatched endpoint")
            if (a["dt"], a["totim"]) != (b["dt"], b["totim"]):
                raise ValueError("Time axes differ")
            x, y = (field.get_data(kstpkper=key) for field in heads)
            valid = abs(x) < 1.0e20
            if not np.array_equal(valid, abs(y) < 1.0e20):
                raise ValueError("Active masks differ")
            errors.add("head", y[valid], x[valid])
            for name in sorted(a.keys() | b.keys()):
                if name.startswith(("uzf_", "lak_", "mvr_")) and isinstance(
                    a.get(name, b.get(name)), list
                ):
                    errors.add(name, b[name], a[name])
            if a.get("sfr_reaches") or b.get("sfr_reaches"):
                for package in a["sfr_reaches"].keys() | b["sfr_reaches"].keys():
                    left, right = a["sfr_reaches"][package], b["sfr_reaches"][package]
                    for name in left.keys() | right.keys():
                        errors.add("sfr_" + name, right[name], left[name])
            steps += 1
        checkpoints = [
            files.enter_context(np.load(path / "darcywarp_checkpoint.npz"))
            for path in (before, after)
        ]
        left, right = checkpoints
        for name in sorted(set(left.files) | set(right.files)):
            if not name.startswith(("uzf_", "lak_")):
                continue
            a, b = left[name], right[name]
            if name.startswith("uzf_") and name.endswith(("_dp", "_th", "_fl", "_sp")):
                counts = name.rsplit("_", 1)[0] + "_nwav"
                if not np.array_equal(left[counts], right[counts]):
                    raise ValueError("Different live wave counts")
                active = left[counts][:, None]
                i = np.arange(1, a.shape[1])
                j = np.arange(1, b.shape[1])
                a, b = a[:, 1:][i <= active], b[:, 1:][j <= active]
            errors.add("checkpoint_" + name, b, a)
    return {"steps": steps, "changes": errors.summary()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.before, args.after), indent=2, allow_nan=False))
