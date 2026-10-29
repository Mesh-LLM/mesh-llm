#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "${1:?usage: bash run-canonical-target.sh ROOT}" && pwd)
OUT=${EVIDENCE_ROOT:?set a new absolute EVIDENCE_ROOT}
[[ $OUT == /* ]]
mkdir "$OUT"
BUNDLE="$ROOT/canonical-target-bundle"
export TMPDIR="$ROOT/tmp/canonical-target" CUDA_CACHE_PATH="$ROOT/tmp/canonical-target/cuda"
export XDG_CACHE_HOME="$ROOT/tmp/canonical-target/cache"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
exec 9>/tmp/mesh-specialize-gpu0.lock
flock -w "${GPU_LOCK_WAIT:-0}" 9
[[ $(docker inspect --format '{{.State.Running}}' comfyui-mcp) == false ]]
free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
(( free >= 30000 ))
sha256sum "$BUNDLE/xtask" "$BUNDLE/probes.ptx" "$ROOT/inputs/pg19-8k.txt" "$0" > "$OUT/inputs.sha256"
for key in ${!MESH_SPECIALIZE_@}; do unset "$key"; done
export CUDA_VISIBLE_DEVICES=0 MESH_SPECIALIZE_EXECUTION=stream MESH_SPECIALIZE_KV_DTYPE=fp8
export MESH_SPECIALIZE_STREAM_MAX_ROWS=2048 MESH_SPECIALIZE_DECODE_GRAPH=off MESH_SPECIALIZE_VERIFY_GRAPH=off
export MESH_SPECIALIZE_CANONICAL_TARGET=on
jq -n '[{prompt_tokens:8192,chunk_rows:2048,capacity:40960,output_tokens:256,
    path:"retained_fused",depth:4,graph:"off",kv:"fp8",failure:"none",stop_tokens:[]}]' > "$OUT/cases.json"
printf 'CANONICAL_TARGET_ORIGINAL_BUDGET_START\n'
timeout --kill-after=15s 1800 "$BUNDLE/xtask" specialize qwen-prefill-boundary-check \
    --artifact /data/ai/ninfer/models/qwen3_8_27b_nvfp4.ninfer \
    --tokens "@$ROOT/inputs/pg19-8k.txt" --ptx "$BUNDLE/probes.ptx" --device 0 \
    --cases "$OUT/cases.json" --output "$OUT/head" > "$OUT/head.log" 2>&1
jq -e '.all_passed == true and .cases == 1' "$OUT/head/summary.json" >/dev/null
jq -e '.all_passed == true and all(.run.continuation,.skip.continuation;
    .ordinary_ids == .speculative_ids and (.ordinary_ids|length)==256)' "$OUT/head/case-0000.json" >/dev/null
printf 'CANONICAL_TARGET_ORIGINAL_BUDGET_PASS\n'
