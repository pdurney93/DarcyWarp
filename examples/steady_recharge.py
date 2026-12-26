# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the installed recharge example and save its numerical results and figures."""

from darcywarp.steady_recharge import main, save_figure

__all__ = ["main", "save_figure"]


if __name__ == "__main__":
    main(make_plot=True)
