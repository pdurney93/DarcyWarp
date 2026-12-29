# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compatibility entry point for the packaged MF6 comparison."""

from DARCY_WARP_PACKAGE.validation.mf6_budgets import cache_rates, compare, listing_flows, main

__all__ = ['cache_rates', 'compare', 'listing_flows']

if __name__ == "__main__":
    main()
