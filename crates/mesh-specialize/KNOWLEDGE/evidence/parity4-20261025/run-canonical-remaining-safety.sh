#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-canonical-remaining-safety.sh ROOT}" && pwd)
HERE="$ROOT/inputs"
for pair in canonical-nvfp4-rows-check:nvfp4 canonical-gdn-conv-check:gdn; do
    command=${pair%%:*}
    label=${pair#*:}
    EVIDENCE_ROOT="/data/parity4-evidence-20261025/canonical-$label-safety" GPU_LOCK_WAIT=1800 \
        bash "$HERE/run-canonical-safety.sh" "$ROOT" canonical-operators-bundle "$command"
done
