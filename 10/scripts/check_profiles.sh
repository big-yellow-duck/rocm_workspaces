#!/usr/bin/env bash
# Check every portable profile without installing its environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

status=0
for manifest in gfx*/portable/py*/pixi.toml; do
    printf '%s\n' "$manifest"
    if ! result=$(pixi lock --check --color never --manifest-path "$manifest" 2>&1); then
        status=1
    elif [[ "$result" =~ (^|[[:space:]])WARN[[:space:]] ]]; then
        # Pixi returns success for deprecated manifest fields.
        status=1
    fi
    printf '%s\n' "$result"
done
exit "$status"
