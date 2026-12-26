# SPDX-License-Identifier: AGPL-3.0-or-later
"""Benchmark data paths and optional MODFLOW executable discovery."""

import os
from pathlib import Path
from shutil import which

proj_root = Path(__file__).resolve().parent
# Source checkouts include reference data. Wheels need a writable output location.
_default_data = proj_root / "data"
if not _default_data.is_dir():
    _default_data = Path.cwd() / "outputs" / "darcywarp"
data_store = Path(os.environ.get("DARCYWARP_DATA_DIR", _default_data)).expanduser()

MF6: Path | None = Path("/bin/modflow/mf6")
if not MF6.is_file():
    found = which("mf6")
    MF6 = Path(found) if found else None


def require_mf6() -> Path:
    """Locate the external executable used by MODFLOW comparisons."""
    if MF6 is None:
        raise RuntimeError(
            "Install mf6 on PATH or at /bin/modflow/mf6 to run MODFLOW comparisons."
        )
    return MF6
