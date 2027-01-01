# SPDX-License-Identifier: AGPL-3.0-or-later
from pathlib import Path
import json

import pytest

from darcywarp.__main__ import _print_timings, main

MODEL = Path(__file__).parent / "fixtures" / "prepared" / "confined-four-steps.dw"


@pytest.mark.parametrize("options", [
    [], ["out", "--profile", "prescribed_stage"], ["first", "-o", "second"], ["out", "--overwrite", "--resume"],
    ["out", "--device", "vulkan:1"],
])
def test_invalid_run_arguments(options):
    with pytest.raises(SystemExit) as error:
        main(["run", str(MODEL), *options])
    assert error.value.code == 2


def test_run_prepared_protects_completed_output(tmp_path, capsys):
    pytest.importorskip("darcywarp_rust")
    args = ["run", str(MODEL), "-o", str(tmp_path), "--quiet"]
    assert main(args) == 0
    output = capsys.readouterr().out
    report = json.loads((tmp_path / "darcywarp_report.json").read_text())
    assert report["accepted_steps"] == 4
    assert report["convergence_mode"] == "jrel"
    assert "Forward profile jrel" in output
    seconds = sum(step["solve_seconds"] for step in report["steps"])
    assert f"solve {seconds:.3f} s" in output
    assert f"Model preparation {report['model_construction_seconds']:.3f} s" in output
    assert "Staged GPU transfers" not in output
    assert main(args) == 1
    assert main(args + ["--resume"]) == 1
    assert "Completed DarcyWarp head file" in capsys.readouterr().err


def test_cpu_check_without_a_runtime_compiler(tmp_path, monkeypatch):
    pytest.importorskip("darcywarp_rust")
    import numpy as np

    monkeypatch.setenv("PATH", "")
    assert main(["check", "--output-dir", str(tmp_path)]) == 0
    with np.load(tmp_path / "steady_recharge.npz") as result:
        assert result["head_m"].shape == (17, 41)
        assert result["solver_backend"].item() == "rust"
        assert result["head_m"].max() == pytest.approx(11.25, abs=1.e-5)

def test_timings_include_only_measured_phases_and_new_steps(capsys):
    steps = [
        dict(solve_seconds=2., numerical_setup_seconds=.1, bulk_upload_seconds=.01,
             bulk_download_seconds=.04, outer_iterations=2, krylov_iterations=5),
        dict(solve_seconds=1., numerical_setup_seconds=0., bulk_upload_seconds=0.,
             bulk_download_seconds=0., outer_iterations=1, krylov_iterations=2,
             compensated_retry=dict(elapsed_seconds=.02)),
    ]
    _print_timings(dict(model_construction_seconds=.25), steps)
    output = capsys.readouterr().out
    assert "Numerical setup 0.100 s, solve 3.000 s" in output
    assert "upload 0.010000 s, download 0.040000 s" in output
    assert "Outer iterations 3, Krylov iterations 7" in output
    assert "Compensated retries 1" in output
    assert "independent verification" not in output
