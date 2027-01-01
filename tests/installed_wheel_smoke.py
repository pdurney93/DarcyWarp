# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check the installed native engine against four saved MODFLOW 6 head grids."""

from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from DARCY_WARP_PACKAGE.mf6_checkpoint import HeadRecords
from DARCY_WARP_PACKAGE.mf6_import import run_mf6_model
from DARCY_WARP_PACKAGE.solver_profiles import load_controls


def verify_installation(fixtures, output):
    assert find_spec("flopy") is None
    assert find_spec("working_tests") is None
    for profile in (
        "npf_confined_runtime_controls.json",
        "npf_runtime_controls.json",
        "npf_ghb_five_level_controls.json",
    ):
        assert load_controls(name=profile)["multigrid"]["levels"] > 0

    report = run_mf6_model(
        fixtures / "confined-four-steps.dw",
        output,
        device="cpu",
        threads=2,
        convergence_mode="strict",
        verbose=False,
    )
    assert report["convergence_mode"] == "strict"
    assert report["backend"] == "rust" and report["threads"] == 2
    assert report["accepted_steps"] == len(report["steps"]) == 4
    for row in report["steps"]:
        checks = row["physical_acceptance"]
        assert checks["production_accepted"]
        assert abs(checks["signed_imbalance"]) <= 1e-8
        assert checks["relative_cell_imbalance"] <= 1e-8

    with (
        (fixtures / "confined-four-steps.mf6-heads").open("rb") as saved,
        (output / "darcywarp.hds").open("rb") as computed,
    ):
        reference = HeadRecords(stream=saved, shape=report["shape"])
        actual = HeadRecords(stream=computed, shape=report["shape"])
        assert len(actual.times) == 4 and actual.times == reference.times
        errors = []
        for step in actual.times:
            head = actual.read(step=step)
            expected = reference.read(step=step)
            np.testing.assert_allclose(
                head, expected, atol=1e-7, rtol=0, equal_nan=False
            )
            errors.append(np.max(np.abs(head - expected)))
        print(f"Maximum native head difference {max(errors):.3g} m over four steps.")


if __name__ == "__main__":
    import DARCY_WARP_PACKAGE as original
    import darcywarp

    import sys

    assert darcywarp.__version__ == original.__version__ == version("DarcyWarp") == "0.6.0.dev0"
    for module in (darcywarp, original):
        assert Path(module.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
        assert "site-packages" in Path(module.__file__).parts
    for name in original.__all__:
        assert getattr(darcywarp, name) is getattr(original, name)

    with TemporaryDirectory() as temporary:
        verify_installation(Path(__file__).resolve().parent, Path(temporary))
