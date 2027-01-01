"""Compare all saved steps in one official surface case with instrumented stock MF6."""

import argparse
import json
from collections import defaultdict
from io import StringIO
from pathlib import Path

import flopy
import numpy as np


class Errors:
    def __init__(self):
        self.values = defaultdict(list)

    def add(self, name, actual, expected, dt=None):
        x, y = np.asarray(actual), np.asarray(expected)
        if x.shape != y.shape or not np.all(np.isfinite(x - y)):
            raise ValueError(f"Invalid {name} arrays {x.shape}, {y.shape}")
        if x.size:
            diff = (x - y).ravel()
            self.values[name].append(
                (
                    len(diff),
                    float(diff @ diff),
                    float(np.max(abs(diff))),
                    float(x.sum() * dt) if dt else None,
                    float(y.sum() * dt) if dt else None,
                )
            )

    def summary(self):
        values = {}
        for name, rows in self.values.items():
            n, squares, maximum, actual, expected = zip(*rows)
            result = {
                "count": sum(n),
                "rms": float(np.sqrt(sum(squares) / sum(n))),
                "maximum": max(maximum),
            }
            if actual[0] is not None:
                result.update(integrated_dw=sum(actual), integrated_stock=sum(expected))
            values[name] = result
        return values


def mover_order(path):
    periods = {}
    for line in path.read_text().splitlines():
        tokens = line.split("#")[0].upper().split()
        if tokens[:2] == ["BEGIN", "PERIOD"]:
            block = []
            periods[int(tokens[2])] = block
        elif len(tokens) == 6 and tokens[4] in (
            "FACTOR",
            "EXCESS",
            "THRESHOLD",
            "UPTO",
        ):
            block.append((tokens[0], int(tokens[1]), tokens[2], int(tokens[3])))
    return periods


def budget_series(path, prefix=None):
    """Read package budgets by record index, avoiding repeated full-file searches."""
    budget = flopy.utils.CellBudgetFile(path, precision="double")
    current = None
    records = {}
    for i, header in enumerate(budget.recordarray):
        key = int(header["kper"]), int(header["kstp"])
        if current is not None and key != current:
            yield current, records
            records = {}
        current = key
        name = header["text"].decode().strip()
        if prefix and not name.startswith(prefix):
            continue
        rows = budget.get_data(idx=i)[0]
        if not len(rows):
            continue
        if name == "MOVER-FLOW":
            a = header["paknam"].decode().strip().upper()
            b = header["paknam2"].decode().strip().upper()
            for src, dst, q in rows:
                records.setdefault((a, int(src), b, int(dst)), []).append(-float(q))
        else:
            records[name] = rows
    if current is not None:
        yield current, records


def soil_budget(errors, s, b, groundwater, dt):
    """Compare water crossing each soil boundary with the MF6 output records."""
    applied = b["INFILTRATION"]["q"].copy()
    if "FROM-MVR" in b:
        applied += b["FROM-MVR"]["q"]
    rejected = -b["REJ-INF"]["q"]
    if "REJ-INF-TO-MVR" in b:
        rejected -= b["REJ-INF-TO-MVR"]["q"]
    incoming = np.zeros_like(applied)
    outgoing = np.zeros_like(applied)
    if "FLOW-JA-FACE" in b:
        edges = b["FLOW-JA-FACE"]
        np.add.at(incoming, edges["node"] - 1, np.maximum(edges["q"], 0))
        np.add.at(outgoing, edges["node"] - 1, np.maximum(-edges["q"], 0))
    errors.add("uzf_applied", s["uzf_applied"], applied, dt)
    errors.add("uzf_rejected", s["uzf_rejected"], rejected, dt)
    errors.add(
        "uzf_infiltration", s["uzf_infiltration"], applied + incoming - rejected, dt
    )
    errors.add("uzf_percolation", s["uzf_percolation"], outgoing, dt)
    if "UZET" in b:
        errors.add("uzf_uzet", s["uzf_uzet"], -b["UZET"]["q"], dt)
    # Internal percolation is a sink at the upper soil and a source below.
    # Compare closure to zero independently of head and wave agreement.
    dw_net = (
        np.asarray(s["uzf_infiltration"])
        - s["uzf_percolation"]
        - s["uzf_recharge"]
        - s["uzf_uzet"]
        - s["uzf_qsto"]
    )
    mf_net = (
        applied - rejected + incoming - outgoing + b["GWF"]["q"] + b["STORAGE"]["q"]
    )
    if "UZET" in b:
        mf_net += b["UZET"]["q"]
    # The saved 6.8.2 sfr-p01b GWD record includes routed seepage.
    # Compare the model record directly and audit MVR independently.
    for term, field in (("UZF-GWET", "uzf_gwet"), ("UZF-GWD", "uzf_gwd")):
        if term in groundwater:
            values = np.zeros_like(applied)
            rows = groundwater[term]
            np.add.at(values, rows["node2"] - 1, -rows["q"])
            errors.add(field, s[field], values, dt)
    return dw_net, mf_net


def compare(control, run, *, initial_steady_only=False):
    stock = flopy.utils.HeadFile(control / "stock.hds")
    dw = flopy.utils.HeadFile(run / "darcywarp.hds")
    expected = stock.get_kstpkper()
    if initial_steady_only:
        if dw.get_kstpkper() != [(0, 0)] or stock.get_times()[0] != dw.get_times()[0]:
            raise ValueError("Expected the original first timestep")
        expected = expected[:1]
    if expected != dw.get_kstpkper():
        raise ValueError("Inconsistent head schedules")
    grid = flopy.mf6.utils.MfGrdFile(next(control.glob("*.dis.grb")))
    bottom = grid.bot.reshape(stock.nlay, stock.nrow, stock.ncol)
    budgets = {}
    fields = {}
    for name in ("uzf", "lak", "sfr", "mvr"):
        paths = list(control.glob(f"*.{name}.bud"))
        if paths:
            budgets[name] = budget_series(paths[0])
            if name == "mvr":
                schedule = mover_order(next(control.glob("*.mvr")))
            else:
                suffix, text = (
                    ("wc", "WATER-CONTENT") if name == "uzf" else ("stage", "STAGE")
                )
                fields[name] = flopy.utils.HeadFile(
                    next(control.glob(f"*.{name}.{suffix}")), text=text
                )
    cbc = control / "stock.cbc"
    model = None
    if "uzf" in budgets and cbc.exists() and cbc.stat().st_size:
        model = budget_series(cbc, "UZF-")
    totals = defaultdict(float)
    errors = Errors()
    local, signed = [], []
    soil = defaultdict(list)
    previous = None
    order = []
    journal = run / "darcywarp_steps.jsonl"
    if initial_steady_only and journal.stat().st_size == 0:
        # A resident single step need not write a checkpoint journal.
        report = json.loads((run / "darcywarp_report.json").read_text())
        if not report.get("initial_steady_only") or len(report["steps"]) != 1:
            raise ValueError("Missing single steady endpoint")
        records_file = StringIO(json.dumps(report["steps"][0]))
    else:
        records_file = journal.open()
    with records_file as records:
        for key, line in zip(dw.get_kstpkper(), records, strict=True):
            s = json.loads(line)
            if initial_steady_only and (
                s["transient"] or s["kper"] != 1 or s["kstp"] != 1
            ):
                raise ValueError("Expected the initial steady step")
            dt = s["dt"]
            x, y = dw.get_data(kstpkper=key), stock.get_data(kstpkper=key)
            live = (abs(x) < 1e20) & (abs(y) < 1e20)
            totals["sentinel_disagreements"] += np.count_nonzero(
                (abs(x) < 1e20) != (abs(y) < 1e20)
            )
            wet = np.stack((x > bottom, y > bottom)) & live
            errors.add("heads", x[live], y[live])
            joint = wet.all(axis=0)
            errors.add("jointly_wet", x[joint], y[joint])
            totals["wet_disagreements"] += np.count_nonzero(wet[0] != wet[1])
            if previous is not None:
                for i, engine in enumerate(("dw", "stock")):
                    totals[engine + "_rewet"] += np.count_nonzero(wet[i] & ~previous[i])
                    totals[engine + "_dry"] += np.count_nonzero(~wet[i] & previous[i])
            previous = wet
            for name in (
                "outer_iterations",
                "krylov_iterations",
                "numerical_solution_seconds",
            ):
                totals[name] += s[name]
            metrics = s["final_metrics"]
            if "max_cell_residual" in metrics:
                local.append(metrics["max_cell_residual"])
                signed.append(metrics["signed_imbalance"])
            else:
                acceptance = s["physical_acceptance"]
                if "physical_max" in acceptance:
                    local.append(acceptance["physical_max"])
                signed.append(acceptance["signed_imbalance"])
            for name, series in budgets.items():
                period, b = next(series)
                if period != (s["kper"], s["kstp"]):
                    raise ValueError("Inconsistent package schedule")
                if name == "mvr":
                    order = schedule.get(s["kper"], order)
                    expected = [b[row].pop(0) for row in order]
                    if any(b.values()):
                        raise ValueError("Unmatched stock MVR records")
                    errors.add("mvr", s.get("mvr_rates", []), expected, dt)
                    continue
                reference = fields[name].get_data(kstpkper=key).ravel()
                if name == "lak":
                    errors.add("lake_stage", s["lak_next_stage"], reference)
                    errors.add("lake_volume", s["lak_volume"], b["STORAGE"]["VOLUME"])
                    errors.add("lake_exchange", s["lak_outflow_gw"], b["GWF"]["q"], dt)
                    errors.add(
                        "lake_storage_rate", s["lak_qsto"], b["STORAGE"]["q"], dt
                    )
                elif name == "uzf":
                    groundwater = {}
                    if model is not None:
                        stamp, groundwater = next(model)
                        if stamp != period:
                            raise ValueError("Inconsistent groundwater budget schedule")
                    nets = soil_budget(errors, s, b, groundwater, dt)
                    for engine, net in zip(("dw", "stock"), nets, strict=True):
                        soil[engine].append(
                            (float(np.max(abs(net))), float(net.sum()), dt)
                        )
                    errors.add("water_content", s["uzf_next_wcold"], reference)
                    errors.add("uzf_recharge", s["uzf_recharge"], -b["GWF"]["q"], dt)
                    errors.add(
                        "uzf_storage_rate", s["uzf_qsto"], -b["STORAGE"]["q"], dt
                    )
                    errors.add(
                        "uzf_volume" if s["transient"] else "steady_uzf_volume",
                        s["uzf_storage_volume"],
                        b["STORAGE"]["VOLUME"],
                    )
                elif name == "sfr":
                    (stream,) = s["sfr_reaches"].values()
                    dry = np.asarray(stream["depth"]) == 0.0
                    totals["dry_stream_disagreements"] += np.count_nonzero(
                        dry != (reference < -1e20)
                    )
                    valid = (~dry) & (abs(reference) < 1e20)
                    errors.add(
                        "stream_stage",
                        np.asarray(stream["stage"])[valid],
                        reference[valid],
                    )
                    errors.add("stream_exchange", stream["exchange"], b["GWF"]["q"], dt)
                    edges = b["FLOW-JA-FACE"]
                    out = np.bincount(
                        edges["node"] - 1,
                        weights=np.maximum(-edges["q"], 0.0),
                        minlength=len(reference),
                    )
                    for term in ("TO-MVR", "EXT-OUTFLOW"):
                        if term in b:
                            np.add.at(out, b[term]["node"] - 1, -b[term]["q"])
                    errors.add("stream_outflow", stream["outflow"], out, dt)
    return {
        "steps": len(signed),
        "errors": errors.summary(),
        "uzf_closure": {
            engine: {
                "max_local": max(abs(local_max) for local_max, _, _ in rows),
                "p95_step_max_local": float(np.percentile([r[0] for r in rows], 95)),
                "max_abs_global": max(abs(total) for _, total, _ in rows),
                "integrated_signed": sum(dt * total for _, total, dt in rows),
            }
            for engine, rows in soil.items()
        },
        "totals": dict(totals),
        "max_abs_global_imbalance": max(map(abs, signed)),
        "max_cell_residual": max(local) if len(local) == len(signed) else None,
        "p95_step_max_cell_residual": float(np.percentile(local, 95))
        if len(local) == len(signed)
        else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--initial-steady-only", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                args.control, args.run, initial_steady_only=args.initial_steady_only
            ),
            indent=2,
            allow_nan=False,
        )
    )
