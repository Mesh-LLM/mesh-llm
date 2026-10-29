#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: run-head-racecheck-small.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:-$ROOT/head-racecheck-small}
BUNDLE=${RUNTIME_BUNDLE:-$ROOT/gdn-window-bundle}
export TMPDIR="$ROOT/tmp" TMP="$ROOT/tmp" TEMP="$ROOT/tmp"
export CUDA_CACHE_PATH="$ROOT/tmp/cuda" XDG_CACHE_HOME="$ROOT/tmp/cache"
export NODE_COMPILE_CACHE="$ROOT/tmp/node" BUN_RUNTIME_TRANSPILER_CACHE_PATH="$ROOT/tmp/bun"
mkdir "$OUT"
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$0" > "$OUT/inputs.sha256"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -n 9 || { printf 'RACE_SMALL_BUSY_LOCK\n'; exit 2; }
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 30000 )); then
    nvidia-smi -i 0 --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader
    exit 2
fi
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream
export MESH_SPECIALIZE_KV_DTYPE=fp8 MESH_SPECIALIZE_DECODE_GRAPH=auto
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048
timeout --kill-after=15s "${ROW_TIMEOUT:-3600}" /usr/local/cuda/bin/compute-sanitizer --tool racecheck \
    --error-exitcode 3 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
    --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
    --cases "$ROOT/src/crates/mesh-specialize/KNOWLEDGE/evidence/parity4-20261025/head-racecheck-small-case.json" \
    --output "$OUT/head" > "$OUT/racecheck.log" 2>&1
jq -e '.all_passed == true' "$OUT/head/summary.json" >/dev/null
grep -Eq '(RACECHECK SUMMARY: 0 hazards|ERROR SUMMARY: 0 errors)' "$OUT/racecheck.log"
printf 'RACE_SMALL_COMPLETE\n'
