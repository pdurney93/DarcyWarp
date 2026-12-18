# SPDX-License-Identifier: AGPL-3.0-only
"""Cross-check steady NPF and three successive NPF/STO steps with native MF6 budgets."""

import argparse
import json
import shutil
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from DARCY_WARP_PACKAGE._rust import dispatch
from DARCY_WARP_PACKAGE.solvers.npf662_3d import case_from_model
from DARCY_WARP_PACKAGE.solvers.npf662_newton import NPF662NewtonControls
from DARCY_WARP_PACKAGE.solvers.rust_cpu import RustDarcySolver3D
from DARCY_WARP_PACKAGE.validation.npf662_mf6 import run_reference_mf6
from DARCY_WARP_PACKAGE.validation.npf662_reference import NPF662Reference
from DARCY_WARP_PACKAGE.validation.npf662_transient_mf6 import run_transient_mf6
from DARCY_WARP_PACKAGE.validation.npf662_transient_reference import (
    NPF662TransientReference,
)
from rust.bench_mf6 import SETTINGS
from working_tests.benchmark_npf_packed import build


def settings(closure, mixed):
    ims = (
        SETTINGS["native-extended"].copy()
        if closure == "native"
        else {
            "complexity": "SIMPLE",
            "outer_maximum": 200,
            "inner_maximum": 2000,
            "outer_dvclose": 1e-10,
            "inner_dvclose": 1e-11,
            "rcloserecord": [1e-10, "STRICT"],
        }
    )
    if mixed:
        ims["linear_acceleration"] = "BICGSTAB"
    return ims


def check_steady(case, heads, active, free, directory):
    ref = NPF662Reference(case=case)
    flows = {}
    for name, h in heads.items():
        status, fields = ref.evaluate(head=h)
        if not status["independent_accepted"]:
            raise ArithmeticError("Invalid physical balance")
        flows[name] = fields["flux"]
    result = {
        "shape": active.shape,
        "free": int(free.sum()),
        "max_backend_difference_m": float(
            abs(heads["warp"][active] - heads["rust"][active]).max()
        ),
    }
    for closure in ("native", "strict"):
        ims = settings(closure, False)
        raw, report, arrays = run_reference_mf6(
            case=case,
            directory=directory / closure,
            executable=Path(shutil.which("mf6")),
            native_solver_options=ims,
            replace_native_solver_options=True,
        )
        if raw is None or not all(
            report[key]
            for key in (
                "native_success",
                "source_allocation_valid",
                "ghb_law_valid",
                "chd_budget_valid",
            )
        ):
            raise ArithmeticError("Invalid steady MF6 reference")
        accepted = (
            report["independent_conservation"]
            and report["independent"]["independent_accepted"]
        )
        if closure == "strict" and not accepted:
            raise ArithmeticError(
                f"Strict MF6 missed water check {report['native_flux_residual_relative']}"
            )
        entry = {
            "settings": ims,
            "mf6_version": report["mf6_version"],
            "mf6_independent_acceptance": bool(accepted),
            "engine_s": report["seconds"],
            "relative_cell_imbalance": report["native_flux_residual_relative"],
        }
        native = arrays["flux_native"]
        for name, h in heads.items():
            dh = float(abs(h[active] - raw[active]).max())
            dq = float(np.linalg.norm(flows[name] - native) / np.linalg.norm(native))
            if closure == "strict" and not (dh < 1e-7 and dq < 1e-5):
                raise ArithmeticError((name, dh, dq))
            entry[name] = {"max_head_m": dh, "flow_relative_l2": dq}
        result[closure] = entry
    return result


def check(mixed, shape, directory, *, steady=False):
    if dispatch._default != "warp" or dispatch._scope.get() is not None:
        raise RuntimeError(
            "Run the Warp comparison outside rust_cpu with DARCYWARP_CPU_BACKEND=warp"
        )
    model, active, free, initial, _, _, z = build(shape, 0.65, "cpu")
    rust, *_ = build(
        shape, 0.65, "cpu", solver_class=partial(RustDarcySolver3D, threads=4)
    )
    dt, ss, sy = 7.0, 1.0e-5, 0.15 if mixed else 0.0
    factors = [1.0, -5.0, 3.0]
    types = (z == 0) * int(mixed)
    options = {
        "dt": dt,
        "source_factors": factors,
        "head_prev": initial,
        "ss": ss,
        "sy": sy,
        "unconfined": mixed,
        "npf_cell_type": types,
        "acceptance_mode": "independent",
        "npf_final_relative_tolerance": 1e-10,
    }
    with model, rust:
        case = replace(
            case_from_model(model=model, top=0.0, cell_type=types), initial=initial
        )
        heads = {}
        for name, m in [("warp", model), ("rust", rust)]:
            controls = (
                {
                    "npf_newton_controls": NPF662NewtonControls(
                        inner_forcing=0.01 if mixed else 1.0e-7
                    )
                }
                if m is model
                else {}
            )
            if steady:
                m.update_initial_head(initial_head=initial)
                h, info = m.solve(
                    unconfined=False,
                    npf_cell_type=types,
                    acceptance_mode="independent",
                    npf_final_relative_tolerance=1e-10,
                    **controls,
                )
                if not (
                    info["converged"]
                    and info["npf_layout"] == "packed"
                    and info["independent_acceptance"]["independent_accepted"]
                ):
                    raise ArithmeticError("Expected accepted packed steady solution")
                heads[name] = h.copy()
                continue
            h, info = m.solve_transient_npf(**options, **controls)
            if (
                not info["converged"]
                or len(h) != len(factors)
                or not all(
                    r["npf_layout"] == "packed"
                    and r["independent_acceptance"]["independent_accepted"]
                    for r in info["periods"]
                )
            ):
                raise ArithmeticError("Expected accepted packed history")
            heads[name] = h.copy()
    if steady:
        return check_steady(case, heads, active, free, directory)
    # Reconstruct signed flows and storage on each path's own accepted history.
    audit = {}
    for name, h in heads.items():
        previous = initial
        rows = []
        for head, factor in zip(h, factors):
            ref = NPF662TransientReference(
                case=replace(case, source=case.source * factor),
                previous=previous,
                dt=dt,
                ss=ss,
                sy=sy,
            )
            status, fields = ref.evaluate(head=head)
            if not status["independent_accepted"]:
                raise ArithmeticError("Invalid physical balance")
            rows.append((fields["flux"], fields["storage_rate"]))
            previous = head
        audit[name] = rows
    result = {
        "shape": shape,
        "free": int(free.sum()),
        "dt": dt,
        "multipliers": factors,
        "max_backend_difference_m": float(
            abs(heads["warp"][:, active] - heads["rust"][:, active]).max()
        ),
    }
    for closure in ("native", "strict"):
        ims = settings(closure, mixed)
        arrays, report = run_transient_mf6(
            case=case,
            directory=directory / closure,
            executable=Path(shutil.which("mf6")),
            executable_sha256=None,
            source_factors=factors,
            dt=dt,
            ss=ss,
            sy=sy,
            native_solver_options=ims,
        )
        if closure == "strict" and not report["passed"]:
            raise ArithmeticError(f"MF6 failed independent audit: {report['periods']}")
        summary = {
            "settings": ims,
            "mf6_version": report["mf6_version"],
            "mf6_independent_acceptance": report["passed"],
            "engine_s": report["engine_seconds"],
            "mf6_balance": [
                {
                    "relative_cell_imbalance": r["native_relative_cell_imbalance"],
                    "gross_throughput_m3_day": r["physical"]["gross_throughput"],
                    "source_allocation_valid": r["source_allocation_valid"],
                    "ghb_law_valid": r["ghb_law_valid"],
                    "chd_budget_valid": r["chd_budget_valid"],
                    "storage_law_error_over_throughput": r[
                        "storage_difference_relative_throughput"
                    ],
                }
                for r in report["periods"]
            ],
        }
        for name, h in heads.items():
            errors = []
            for i, (q, sto) in enumerate(audit[name]):

                def relative(ours, theirs):
                    return float(np.linalg.norm(ours - theirs) / np.linalg.norm(theirs))

                dh = float(abs(h[i][active] - arrays["heads"][i][active]).max())
                dq = relative(q, arrays["fluxes"][i])
                native_sto = arrays["storage_rates"][i][free]
                ds = relative(sto[free], native_sto)
                difference = sto[free] - native_sto
                gross = report["periods"][i]["physical"]["gross_throughput"]
                if closure == "strict" and not (dh < 1e-7 and dq < 1e-5 and ds < 1e-5):
                    raise ArithmeticError((name, i, dh, dq, ds))
                errors.append(
                    {
                        "max_head_m": dh,
                        "flow_relative_l2": dq,
                        "storage_relative_l2": ds,
                        "storage_l2_m3_day": float(np.linalg.norm(native_sto)),
                        "storage_error_l2_m3_day": float(np.linalg.norm(difference)),
                        "storage_abs_error_m3_day": float(np.abs(difference).sum()),
                        "storage_net_error_m3_day": float(difference.sum()),
                        "storage_abs_error_over_throughput": float(
                            np.abs(difference).sum() / gross
                        ),
                    }
                )
            summary[name] = errors
        result[closure] = summary
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        data = {
            name: check(mixed, (4, 48, 64), Path(tmp) / name)
            for name, mixed in [("confined", False), ("mixed", True)]
        }
        data["steady-confined"] = check(
            False, (4, 48, 64), Path(tmp) / "steady-confined", steady=True
        )
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
