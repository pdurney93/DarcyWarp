# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compatibility entry point for the packaged MF6 comparison."""

from DARCY_WARP_PACKAGE.validation.mf6_heads import append_completed, compare_record, dry_geometry, main

__all__ = ['append_completed', 'compare_record', 'dry_geometry']

if __name__ == "__main__":
    main()
