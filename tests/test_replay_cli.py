"""Portable arguments and source controls for saved 3D histories."""
import pytest

from working_tests import replay_saved_3d_transient_gpu as cli


def test_saved_history_paths_and_controls(tmp_path, monkeypatch):
    reference = tmp_path / "history.npz"
    reference.touch()
    (tmp_path / "mf6_transient").mkdir()
    monkeypatch.chdir(tmp_path)
    call = {}
    monkeypatch.setattr(cli, "replay", call.update)
    cli.main([str(reference), "--output", "runs/case", "--device", "cpu"])
    assert call["reference_path"] == reference
    assert call["output"].resolve() == tmp_path / "runs/case"
    assert call["output"].is_dir()
    assert call["device"] == "cpu"
    assert call["implementations"] == ("classic", "fast")
    assert call["repeats"] == 3 and call["tolerance"] == .01
    assert call["options"]["max_cycles"] > 0 and call["options"]["dh_rms_tol"] > 0
    for args in (["--repeats", "0"], ["--tolerance", "nan"]):
        with pytest.raises(SystemExit) as error:
            cli.main([str(reference), *args])
        assert error.value.code == 2
