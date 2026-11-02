#!/usr/bin/env bash
set -euo pipefail
ROOT=${1:?workspace root}
BUNDLE="$ROOT/attention-bundle-d712954489"
for mode in quality safety timing; do
    bash "$ROOT/inputs/attention-sliced-qualify.sh" "$ROOT" "$BUNDLE" \
        "/data/parity4-evidence-20261025/attention-$mode-d712954489" "$mode"
done
