# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the reference from the lazy API in this source tree."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from darcywarp import __version__

project = "DarcyWarp"
author = "Patrick Durney and Jaco Fourie"
copyright = f"2026, {author}"
release = __version__
version = ".".join(release.split(".")[:2])

extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.mathjax"]
autodoc_typehints = "none"
nitpicky = True
exclude_patterns = ["_build"]
html_theme = "furo"
html_title = f"{project} {release} · main"
html_static_path = ["_static"]
html_show_sourcelink = False
html_theme_options = {
    "light_css_variables": {"color-brand-primary": "#075960", "color-brand-content": "#00656a"},
    "dark_css_variables": {"color-brand-primary": "#87d7d4", "color-brand-content": "#87d7d4"},
}
