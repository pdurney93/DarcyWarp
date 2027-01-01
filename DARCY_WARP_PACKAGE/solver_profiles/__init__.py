# SPDX-License-Identifier: AGPL-3.0-or-later
"""Qualified MF6 solver controls distributed with DarcyWarp."""

import json
from importlib.resources import files


def load_controls(*, name):
    """Load an independent copy of the qualified numerical controls.

    :param name: Packaged JSON resource selected for this grid and its stresses.
    :return: Solve, Newton and multigrid keyword dictionaries.
    """
    available = {
        "npf_ghb_five_level_controls.json",
        "npf_confined_runtime_controls.json",
        "npf_runtime_controls.json",
        "npf_forward.json",
    }
    if name not in available:
        raise ValueError(f"Unknown DarcyWarp solver profile: {name}")
    return json.loads(files(__package__).joinpath(name).read_text(encoding="utf-8"))


FORWARD_CONTROLS = load_controls(name="npf_forward.json")
DEFAULT_FLOW_PROFILE = FORWARD_CONTROLS["default"]
FLOW_PROFILES = tuple(FORWARD_CONTROLS["profiles"])
