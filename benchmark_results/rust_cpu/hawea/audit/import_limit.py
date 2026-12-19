# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reproduce the qualified CPU import stopping point without a sparse correction."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

from run_warp_v import DirectRejected, iterative_only

from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.warped_darcy_3d import WarpDarcySolver3D


def main(source, dest):
    attempts = []
    solve = WarpDarcySolver3D.solve

    def observed(solver, *args, **opts):
        (package,) = solver._session.sfr_packages
        call = {
            "driver": type(solver).__name__,
            "transient": opts.get("transient", False),
            "relative_target": opts.get("npf_final_relative_tolerance"),
            "reach_count": len(package.network.reaches),
        }
        attempts.append(call)
        result = solve(solver, *args, **opts)
        if isinstance(result, tuple):
            info = result[1]
            call.update(
                converged=bool(info["converged"]),
                relative=float(info["device_final_metrics"]["relative_cell_imbalance"]),
            )
        return result

    data = {"input": source.name, "attempts": attempts}
    try:
        with patch.object(WarpDarcySolver3D, "solve", observed), iterative_only():
            report = run_mf6_model(source, dest, device="cpu", verbose=True)
            data["accepted_steps"] = int(report["accepted_steps"])
    except DirectRejected as e:
        data.update(direct_recovery_blocked=True, error=str(e))
        tb = e.__traceback__
        while tb:
            local = tb.tb_frame.f_locals
            current = local.get("current")
            if isinstance(current, dict) and "relative_cell_imbalance" in current:
                data["at_recovery"] = {
                    k: float(current[k])
                    for k in [
                        "physical_rms",
                        "relative_cell_imbalance",
                        "acceptance_head_residual_rms",
                        "physical_max",
                    ]
                    if k in current
                }
            tb = tb.tb_next
    print(json.dumps(data, indent=2))
    dest.with_suffix(".json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
