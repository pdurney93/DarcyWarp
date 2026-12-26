# SPDX-License-Identifier: AGPL-3.0-or-later
"""Public DarcyWarp API. Solver imports are deferred until first use."""

import DARCY_WARP_PACKAGE as _api

__version__ = _api.__version__
__all__ = _api.__all__


def __getattr__(name):
    if name in __all__:
        return getattr(_api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
