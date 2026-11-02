#!/usr/bin/env bash
# Parent-owned GPU run only. Helpers must not execute this script.
set -euo pipefail
if [[ ${1:-} != --locked ]]; then
  exec flock -w 7200 /tmp/mesh-specialize-gpu0.lock bash "$0" --locked
fi
ROOT=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/helper-kernel-gap
BIN=/home/ndizazzo/dev/mesh/worktrees/parity4-20261025/tmp/target-kernel-gap/debug/xtask
EVIDENCE=$(mktemp -d /data/parity4-evidence-20261025/kernel-gap-t5-20261029-XXXXXX)
export CUDA_VISIBLE_DEVICES=0
export PATH="/opt/cuda/bin:$PATH"
cd "$ROOT"
"$BIN" specialize kernel-gap-check --ptx "$ROOT/.omo/kernel-gap-build/probes.ptx" --device 0 --output "$EVIDENCE/operators.json" 2>&1 | tee "$EVIDENCE/operators.log"
jq -e '.all_passed == true' "$EVIDENCE/operators.json"
printf 'KERNEL_GAP_EVIDENCE=%s\n' "$EVIDENCE"
