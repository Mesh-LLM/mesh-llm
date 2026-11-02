#!/usr/bin/env bash
# Final matched parity matrix (criterion 2) on HEAD 42800f6278. Run on Carrack as a systemd user unit, e.g.
#   systemd-run --user --unit=parity-final --working-directory=$RT -p MemoryMax=48G \
#     /usr/bin/bash -c "bash inputs/final-parity-run.sh > tmp/final-parity.out 2>&1"
# Blocks on /tmp/mesh-specialize-gpu0.lock (GPU_LOCK_WAIT=86400) inside run-parity.sh; starts/stops no service.
# PRECHECK_ONLY=1 runs the CPU-only prechecks (no GPU lock, no CUDA) instead of the run.
set -euo pipefail
RT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025
B=$RT/final-bundle-42800f6278
ROOT=/data/parity4-evidence-20261025/final-parity-42800f6278
RUNP=$RT/final-tree-42800f6278/tree/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/run-parity.sh
export OURS_XTASK=$B/xtask PTX=$B/probes.ptx NINFER_XTASK=$B/xtask
export EXPECTED_NINFER_HEAD=2c94555b8a74c3feff25df8a50b767c22961e559
export NINFER_SOURCE_ROOT=/home/ndizazzo/dev/oss/ninfer-dev-2c94555b
export GPU_LOCK_WAIT=86400
(cd "$B" && sha256sum -c SHA256SUMS)
(cd "$RT/final-ninfer-adapter" && sha256sum -c SHA256SUMS)
(cd "$ROOT" && sha256sum -c INPUTS.sha256)
if [[ ${PRECHECK_ONLY:-0} == 1 ]]; then
    exec bash "$RT/inputs/final-parity-precheck.sh" "$ROOT" "$RUNP"
fi
echo "FINAL_PARITY_START $(date -Is)"
rc=0; bash "$RUNP" "$ROOT" || rc=$?
echo "FINAL_PARITY_END rc=$rc $(date -Is)"
jq -c '{complete,verdict,failures:(.failures|length),incomplete:(.incomplete|length)}' "$ROOT/parity.json" || true
exit $rc
