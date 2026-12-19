#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Check out Python sources only. The runtime checks their commit IDs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
out=$(realpath "$1")
mkdir "$out/sources"
checkout_solver() {
    local root="$out/sources/$1"
    git -C "$repo" worktree add --detach --no-checkout "$root" "$2"
    git -C "$root" sparse-checkout set --no-cone '/DARCY_WARP_PACKAGE/**/*.py'
    git -C "$root" checkout --detach "$2"
}
checkout_solver rust-before 54d38662f780a3d79e7cda6f218faba837f28e83
checkout_solver warp-before 0d361d03c482d3404c6bd0b87b60be45e07c95f1
checkout_solver current e0e1bd104983b64e9ba52a61ecca1e5c3b9a67c1
